"""What the stage-2 arm QV really trains on: a replay of its collator (pisco.mm_value_collator, p_qa / p_val of the
run) over the FIRST --n rows of the run's own training order (the sets of scripts/qgen/pt_qv.sbatch, concatenated,
shuffled with seed 42 as pisco/train.py does), batches of 8. CPU (SLURM), no model weights.
Counts per task: rows, share of rows, trained tokens (labels != -100), share of trained tokens. Tasks are read from
each row's decoder text; the collator's own counters are printed beside them as a cross-check.
  cpu.sbatch scripts/qgen/replay_shares.py --out expQ/qgen/replay_shares.json [--p_qa 0.2 --p_val 0.1 --n 6000]
"""
import argparse, collections, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = f"{ROOT}/expQ/rebuild/P/model"
T = f"{ROOT}/data/qgen/targets"
SETS = ["firstshot_s2_pdfa", "firstshot_wiki_desc", "firstshot_s2_photos", "firstshot_s2_pages", "firstshot_s2_charts",
        "nav_pretrain_desc:5000", "firstshot_short_texts_desc"]
KW = dict(compressor_max_length=256, decoder_max_length=1024, ae_ratio=0.5, p_text=0.5, p_image_ae=0.2,
          p_image_cont=0.05, p_desc=0.15, p_find=0.1, ae_target_max_tokens=768, log_task_counts_every=0,
          teacher_inputs=True, teacher_max_length=6144)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--p_qa", type=float, default=0.2); ap.add_argument("--p_val", type=float, default=0.1)
    a = ap.parse_args()
    import datasets
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_value_collator import MultimodalValuePretrainingCollator
    parts = []
    for spec in SETS:
        name, _, cap = spec.partition(":")
        d = datasets.load_from_disk(f"{ROOT}/data/{name}"); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        if cap:
            d = d.select(range(min(len(d), int(cap))))
        parts.append(d)
    cols = set(parts[0].column_names).intersection(*[set(p.column_names) for p in parts])
    ds = datasets.concatenate_datasets([p.select_columns(sorted(cols)) for p in parts]).shuffle(seed=42)
    print(f"[replay] rows {len(ds)} (columns {sorted(cols)}); replaying the first {a.n}", flush=True)
    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=1003520)
    coll = MultimodalValuePretrainingCollator(
        compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate, image_processor=ip,
        p_qa=a.p_qa, qa_path=f"{ROOT}/data/qgen/merged/qa.jsonl", p_val=a.p_val,
        val_paths=[f"{T}/charts_table_verified.jsonl", f"{T}/pdfa_numbers.jsonl", f"{T}/pages_numbers.jsonl"], **KW)
    np.random.seed(0)
    rows, toks, by_src = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    n_img = 0
    for s in range(0, a.n, 8):
        ex = [ds[i] for i in range(s, min(s + 8, a.n))]
        out = coll.torch_call(ex)
        ids, am, lab = out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"]
        for r, x in enumerate(ex):
            text = dtok.decode(ids[r][am[r] == 1].tolist())
            if "<|im_start|>" not in text:
                k = "old tasks without chat (text, image rebuild, continuation)"
            elif "Markdown table" in text:
                k = "value: chart table"
            elif "that hold" in text:
                k = "value: number lines"
            elif "Describe Document" in text:
                k = "describe"
            elif "Which document contains" in text:
                k = "find"
            else:
                k = "detail questions"
            rows[k] += 1; toks[k] += int((lab[r] != -100).sum()); n_img += x.get("image") is not None
            by_src[str(x.get("source") or "?").split("/")[0]][k] += 1
        if (s // 8) % 100 == 99:
            print(f"[replay] {s + 8} rows", flush=True)
    N, TK = sum(rows.values()), sum(toks.values())
    own = collections.Counter()
    for fam in coll._task_counts.values():
        own.update(fam)
    res = {"p_qa": a.p_qa, "p_val": a.p_val, "rows": N, "image_rows": n_img, "task_mix": coll.task_probs,
           "tasks": {k: {"rows": rows[k], "row_share": round(rows[k] / N, 4), "trained_tokens": toks[k],
                         "token_share": round(toks[k] / TK, 4), "tokens_per_row": round(toks[k] / max(1, rows[k]), 1)}
                     for k in sorted(rows)},
           "collator_counters": dict(own), "collator_val_counts": dict(coll._val_counts), "qa_turns": coll._qa_turns,
           "by_source": {k: dict(v) for k, v in by_src.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("| Task | Rows | Share of rows (%) | Trained tokens | Share of trained tokens (%) | Trained tokens per row (mean) |\n|---|---|---|---|---|---|")
    for k, v in res["tasks"].items():
        print(f"| {k} | {v['rows']} | {100 * v['row_share']:.1f} | {v['trained_tokens']} | {100 * v['token_share']:.1f} | {v['tokens_per_row']} |")
    print("[replay] collator counters:", dict(own), "values:", dict(coll._val_counts), "question turns:", coll._qa_turns)
    ok = rows["value: chart table"] + rows["value: number lines"] == sum(coll._val_counts.values())
    print("HEALTH", "OK" if ok else "FAIL"); sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
