"""First-shot stage-2 set: dry run through the real training collator, before any training. CPU (SLURM), no model
weights (tokenizers + image processor of the control's stage-2 checkpoint).

For every source, --n rows spread evenly over the rows training will take (the first N of each set, as train.py's
`path:N`), batches of 8, through MultimodalPretrainingCollator with the control's task mix (expQ/rebuild/P overrides;
the KL teacher inputs are left off: they do not change the student batch). Counted per source:
  tasks drawn (and describe/find rows that fell back to transcription), transcription targets over the 768-token cap,
  rows whose decoder input fills decoder_max_length (cut by truncation=True), slots per row, target tokens per row,
  rows with no target token, rows of the set without a teacher description.
Then one mixed pass (--n_mixed rows drawn with the real proportions) for the task counts of real batches.
Health: no exception, no row without a target token. Exit 3 otherwise.
  python -u scripts/firstshot/dryrun.py --out expQ/firstshot/dryrun_<job>.json
"""
import argparse, collections, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = f"{ROOT}/expQ/rebuild/P/model"
PX = 1003520
SETS = [  # name, path, rows training takes (None = all)
    ("pdf_pages", "data/firstshot_pdfa_desc", None),          # first 50,000 PDF pages, every row described
    ("wiki_screenshots", "data/firstshot_wiki_desc", None),   # first 20,000 screenshots, every row described
    ("photos", "data/mm_pretrain_natural_desc", 40000),
    ("new_pages", "data/firstshot_pages_desc", None),
    ("charts", "data/mm_pretrain_charts_desc", 10000),
    ("nav_frames", "data/nav_pretrain_desc", 5000),
    ("short_texts", "data/firstshot_short_texts_desc", None),
]
KW = dict(compressor_max_length=256, decoder_max_length=1024, ae_ratio=0.5, p_text=0.5, p_image_ae=0.2,
          p_image_cont=0.05, p_desc=0.15, p_find=0.1, ae_target_max_tokens=768, log_task_counts_every=0)


def stats(v):
    v = sorted(v)
    return {"p10": int(v[len(v) // 10]), "p50": int(v[len(v) // 2]), "p90": int(v[9 * len(v) // 10]), "max": int(v[-1])}


def run(coll, ds, idx, mem_id, bs=8):
    coll._task_counts = {}
    slots, targets, full, no_target = [], [], 0, 0
    for s in range(0, len(idx), bs):
        out = coll.torch_call([ds[int(i)] for i in idx[s:s + bs]])
        ids, am, lab = out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"]
        slots += (ids == mem_id).sum(1).tolist()
        t = (lab != -100).sum(1).tolist(); targets += t; no_target += sum(x == 0 for x in t)
        full += int((am.sum(1) >= coll.decoder_max_length).sum())
    tasks = collections.Counter()
    for fam in coll._task_counts.values():
        tasks.update(fam)
    return {"rows": len(idx), "tasks": dict(tasks), "decoder_input_full": full, "rows_without_target": no_target,
            "slots_per_row": stats(slots), "target_tokens_per_row": stats(targets)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n_mixed", type=int, default=4000)
    ap.add_argument("--new_pages", default="data/firstshot_pages_desc", help="before the overlap drops: *_nodrop")
    a = ap.parse_args()
    import datasets
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_collator import MultimodalPretrainingCollator
    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
    coll = MultimodalPretrainingCollator(compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate,
                                         image_processor=ip, **KW)
    mem_id = dtok.mem_token_id
    res = {"collator_kwargs": KW, "checkpoint": R, "sets": {}}
    parts, health = [], True
    for name, path, cap in [(n, a.new_pages if n == "new_pages" else p, c) for n, p, c in SETS]:
        p = os.path.join(ROOT, path)
        if not os.path.isdir(p):
            res["sets"][name] = "MISSING"; health = False; print(f"[dry] {name}: {path} MISSING"); continue
        d = datasets.load_from_disk(p); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        n_take = min(len(d), cap or len(d)); d = d.select(range(n_take)); parts.append(d)
        tt = d["teacher_text"]; no_desc = sum(not (t or "").strip() for t in tt)
        idx = np.linspace(0, n_take - 1, min(a.n, n_take)).astype(int)
        np.random.seed(0)
        r = run(coll, d, idx, mem_id)
        tl = [len(x) for x in ctok([d[int(i)]["text"] for i in idx[:500]], add_special_tokens=False)["input_ids"]]
        r.update({"rows_used_in_training": n_take, "rows_without_description": no_desc,
                  "share_without_description": round(no_desc / n_take, 3), "text_tokens": stats(tl),
                  "share_text_over_768_tokens": round(sum(x > 768 for x in tl) / len(tl), 3)})
        res["sets"][name] = r; health &= r["rows_without_target"] == 0
        print(f"[dry] {name}: {json.dumps(r)}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    allds = datasets.concatenate_datasets(parts)
    rng = np.random.default_rng(0); idx = rng.choice(len(allds), size=min(a.n_mixed, len(allds)), replace=False)
    np.random.seed(0)
    coll._task_counts = {}
    r = run(coll, allds, idx, mem_id)
    res["mixed"] = dict(r, total_rows=len(allds), per_family=coll._task_counts)
    health &= r["rows_without_target"] == 0
    print(f"[dry] mixed: {json.dumps(res['mixed'])}", flush=True)
    res["health"] = "OK" if health else "FAIL"
    json.dump(res, open(a.out, "w"), indent=1)
    print("HEALTH", res["health"]); return 0 if health else 3


if __name__ == "__main__":
    sys.exit(main())
