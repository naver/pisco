"""Which task did the chart rows draw in the first-shot stage 2, and what was the target? CPU (SLURM), no model weights.

The training log counts tasks per source FAMILY ("cauldron"), which mixes charts with photos and page types, so the
chart rows are replayed here: --n rows of data/firstshot_s2_charts spread evenly, batches of 8, through the PARENT
collator (pisco.mm_collator.MultimodalPretrainingCollator) with the first-shot task mix on the real tokenizers and
image processor. Reported: the `source` values, what the two text fields hold (`text` = target of the AE / continuation
/ text tasks and of `find` snippets; `teacher_text` = target of `desc`): words, share of number words, share that looks
like a data table, empty share; tasks drawn (after fallbacks); printed examples.
  cpu.sbatch scripts/qgen/chart_rows.py --out expQ/qgen/chart_rows.json
"""
import argparse, collections, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = f"{ROOT}/expQ/rebuild/P/model"
PX = 1003520
KW = dict(compressor_max_length=256, decoder_max_length=1024, ae_ratio=0.5, p_text=0.5, p_image_ae=0.2,
          p_image_cont=0.05, p_desc=0.15, p_find=0.1, ae_target_max_tokens=768, log_task_counts_every=0)


def q(v):
    v = sorted(v)
    return {"p10": v[len(v) // 10], "p50": v[len(v) // 2], "p90": v[9 * len(v) // 10], "max": v[-1]} if v else {}


def field(vals):
    words = [re.findall(r"\S+", t) for t in vals]
    nz = [w for w in words if w]
    num = [sum(any(c.isdigit() for c in x) for x in w) / len(w) for w in nz]
    table = [t for t in vals if t.count("|") >= 6 or t.count("\t") >= 4 or "<table" in t.lower()]
    lines = [t.count("\n") + 1 for t in vals if t.strip()]
    return {"rows": len(vals), "empty_share": round(1 - len(nz) / len(vals), 4), "words": q([len(w) for w in nz]),
            "lines": q(lines), "number_word_share_mean": round(float(np.mean(num)), 4) if num else None,
            "table_like_share": round(len(table) / len(vals), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/firstshot_s2_charts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    import datasets
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_collator import MultimodalPretrainingCollator
    d = datasets.load_from_disk(os.path.join(ROOT, a.data)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    meta = d.remove_columns(["image"])
    src = collections.Counter(meta["source"])
    res = {"data": a.data, "rows": len(d), "sources": dict(src), "text": field(meta["text"]),
           "teacher_text": field([t or "" for t in meta["teacher_text"]])}
    print("[chart] rows", len(d), "sources", dict(src))
    print("[chart] text field:", json.dumps(res["text"]))
    print("[chart] teacher_text field:", json.dumps(res["teacher_text"]))
    for i in np.linspace(0, len(d) - 1, 4).astype(int):
        r = meta[int(i)]
        print(f"\n[chart] --- row {i} source {r['source']} title {r['title']!r}\n[text]\n{r['text'][:500]}"
              f"\n[teacher_text]\n{(r['teacher_text'] or '')[:500]}")

    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
    coll = MultimodalPretrainingCollator(compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate,
                                         image_processor=ip, **KW)
    np.random.seed(0)
    idx = np.linspace(0, len(d) - 1, min(a.n, len(d))).astype(int)
    targets, mems = [], []
    for s in range(0, len(idx), 8):
        out = coll.torch_call([d[int(i)] for i in idx[s:s + 8]])
        targets += (out["labels"] != -100).sum(1).tolist()
        mems += (out["decoder_input_ids"] == dtok.mem_token_id).sum(1).tolist()
    tasks = collections.Counter()
    for fam in coll._task_counts.values():
        tasks.update(fam)
    n = len(idx)
    res["replay"] = {"rows": n, "task_mix": coll.task_probs, "tasks": dict(tasks),
                     "task_share": {k: round(v / n, 4) for k, v in tasks.items()},
                     "target_tokens_per_row": q(targets), "mems_per_row": q(mems)}
    print("\n[chart] replay:", json.dumps(res["replay"]))
    json.dump(res, open(a.out, "w"), indent=1)
    ok = n > 0 and sum(v for k, v in tasks.items() if k != "image_ae_over_cap") == n
    print("HEALTH", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
