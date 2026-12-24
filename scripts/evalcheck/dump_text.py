"""Dump the passages of a text eval set to JSONL (query_id, docs, gold_positions), for the wrong-answer analysis.
   cpu.sbatch scripts/evalcheck/dump_text.py --data eval_data/text_mrqa_ood_1500 --out expQ/evalcheck/text_mrqa_ood_1500.jsonl"""
import argparse, json
import datasets
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); a = ap.parse_args()
ds = datasets.load_from_disk(a.data)
ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
cols = [c for c in ("query_id", "source", "query", "answers", "docs", "gold_positions") if c in ds.column_names]
print(ds.column_names, len(ds))
with open(a.out, "w") as f:
    for r in ds.select_columns(cols):
        f.write(json.dumps({c: r[c] for c in cols}, ensure_ascii=False) + "\n")
print("wrote", a.out)
