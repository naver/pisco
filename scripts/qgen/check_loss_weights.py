"""Second, independent check of what stage-2 arm QV trains on (asked by the pisco chat that launched it, 2026-12-16):
how much each task WEIGHS in the loss, and how many answer tokens the distillation term really covers. CPU (SLURM), no
model weights; the run's own collator, data and order (rows [--start, --start + --n) after the seed-42 shuffle).

Loss of one micro-batch of 8 rows (pisco/model.py PISCO.forward): mean CE over its target tokens + 0.5 x mean KL over
the covered target tokens of its chat rows. The Trainer divides by the accumulation steps (forward has no **kwargs, so
no num_items_in_batch): the 8 micro-batches of a step count equally, whatever their number of target tokens.
KL window (PISCO.kd_loss): the last K = max over chat rows (number of target tokens) + 1 positions. That holds a whole
answer when a row has ONE answer at its end; a row with several answers has questions between them, so its first
answers can fall before the window and get no KL.
Tasks are recorded from the collator's own calls (not from the decoded text).
  cpu.sbatch scripts/qgen/check_loss_weights.py --out expQ/qgen/check_loss_weights.json
"""
import argparse, collections, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--start", type=int, default=20000)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    import datasets
    from scripts.qgen.replay_shares import KW, R, SETS, T
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_value_collator import MultimodalValuePretrainingCollator

    class Rec(MultimodalValuePretrainingCollator):
        """Records the task of every row, in row order; `kind` splits the `qa` draw into questions / values."""
        kind, log = None, []

        def _val_example(self, i, docid, images):
            out = super()._val_example(i, docid, images)
            if out is not None:
                self.kind = "value: " + self.values[docid][0]
            return out

        def _count_task(self, source, task):
            super()._count_task(source, task)
            if task in ("image_ae_over_cap", "qa_no_question"):
                return
            self.log.append((self.kind or "questions") if task == "qa" else task)
            self.kind = None

    parts = []
    for spec in SETS:
        name, _, cap = spec.partition(":")
        d = datasets.load_from_disk(f"{ROOT}/data/{name}"); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        parts.append(d.select(range(min(len(d), int(cap)))) if cap else d)
    cols = sorted(set(parts[0].column_names).intersection(*[set(p.column_names) for p in parts]))
    ds = datasets.concatenate_datasets([p.select_columns(cols) for p in parts]).shuffle(seed=42)
    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    coll = Rec(compressor_tokenizer=PISCO.create_compressor_tokenizer(None, cfg),
               decoder_tokenizer=PISCO.create_decoder_tokenizer(None, cfg), compr_rate=cfg.compr_rate,
               image_processor=load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=1003520),
               p_qa=.2, qa_path=f"{ROOT}/data/qgen/merged/qa.jsonl", p_val=.1,
               val_paths=[f"{T}/{x}.jsonl" for x in ("charts_table_verified", "pdfa_numbers", "pages_numbers")], **KW)
    np.random.seed(1)
    C = collections.defaultdict(float)
    rows = collections.Counter(); n_mb = n_mb_kd = 0; bad = 0
    full_cov = collections.Counter(); q_groups = collections.Counter()
    for s in range(a.start, a.start + a.n, 8):
        ex = [ds[i] for i in range(s, s + 8)]
        coll.log = []
        out = coll.torch_call(ex)
        lab = out["labels"]; tasks = list(coll.log)
        if len(tasks) != 8:
            bad += 1; continue
        sup = lab != -100
        n = sup[:, 1:].sum(1).float()
        n_mb += 1
        kd = out["teacher_kd_rows"].nonzero().flatten().tolist()
        cov = {}
        if kd:
            n_mb_kd += 1
            L, Lt = lab.shape[1], out["teacher_input_ids"].shape[1]
            K = min(int(sup[kd].sum(1).max()) + 1, L, Lt)              # PISCO.kd_loss
            cov = {r: int(sup[r, -K:][1:].sum()) for r in kd}
        for r, t in enumerate(tasks):
            rows[t] += 1; C["tok", t] += float(n[r]); C["ce", t] += float(n[r] / n.sum())
            if r in cov:
                C["kdtok", t] += cov[r]; C["kdall", t] += float(n[r])
                C["kl", t] += cov[r] / max(1, sum(cov.values()))
                full_cov[t] += cov[r] == int(n[r])
                if t == "questions":                                   # answers = runs of consecutive target tokens
                    x = sup[r].int(); starts = ((x[1:] == 1) & (x[:-1] == 0)).nonzero().flatten() + 1
                    for p in starts.tolist():
                        q_groups["answers"] += 1
                        q_groups["answers whose first token is in the window"] += p > sup.shape[1] - K
        if ((s - a.start) // 8) % 100 == 99:
            print(f"[check] {s - a.start + 8} rows", flush=True)
    N, TK = sum(rows.values()), sum(v for (k, _), v in C.items() if k == "tok")
    res = {"rows": N, "micro_batches": n_mb, "micro_batches_with_kl": n_mb_kd, "bad_batches": bad, "tasks": {}}
    print("| Task | Rows | Share of rows (%) | Share of target tokens (%) | CE weight (%, micro-batches equal) "
          "| KL weight (%, of the KL term) | Target tokens covered by KL (%) | Rows fully covered by KL (%) |")
    print("|---|---|---|---|---|---|---|---|")
    for t in sorted(rows):
        al = C["kdall", t]
        r = dict(rows=rows[t], row_share=rows[t] / N, token_share=C["tok", t] / TK, ce_weight=C["ce", t] / n_mb,
                 kl_weight=C["kl", t] / max(1, n_mb_kd), kl_cover=C["kdtok", t] / al if al else None,
                 kl_full_rows=full_cov[t] / rows[t] if al else None, tokens_per_row=C["tok", t] / rows[t])
        res["tasks"][t] = r
        f = lambda v: "-" if v is None else f"{100 * v:.1f}"
        print(f"| {t} | {r['rows']} | {f(r['row_share'])} | {f(r['token_share'])} | {f(r['ce_weight'])} | "
              f"{f(r['kl_weight'])} | {f(r['kl_cover'])} | {f(r['kl_full_rows'])} |")
    res["question_answers"] = dict(q_groups)
    print("[check] question answers:", dict(q_groups), "| micro-batches", n_mb, "with KL", n_mb_kd, "bad", bad)
    json.dump(res, open(a.out, "w"), indent=1)
    ok = bad == 0 and N == a.n
    print("HEALTH", "OK" if ok else "FAIL"); sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
