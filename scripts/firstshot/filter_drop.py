"""First-shot stage-2 set: take the first --n rows of a stage-2 set and leave out the rows whose `docid` has a
pixel-confirmed match with an evaluation page (scripts/dedup/page_hash.py v3 drop list). CPU (SLURM).
  python -u scripts/firstshot/filter_drop.py --data data/mm_pretrain_natural_desc --n 40000 \
      --drop expQ/dedup/run_196450/drop_pt_photos.json --out data/firstshot_s2_photos
"""
import argparse, json, os, sys
import datasets

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--drop", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
d = datasets.load_from_disk(a.data); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
if a.n:
    d = d.select(range(min(a.n, len(d))))
drop = set(json.load(open(a.drop)))
ids = d["docid"]
keep = [i for i, x in enumerate(ids) if x not in drop]
out = d.select(keep)
datasets.DatasetDict({"train": out}).save_to_disk(a.out)
rep = {"source": a.data, "rows_in": len(d), "dropped": len(d) - len(keep), "rows_out": len(out),
       "drop_list": a.drop, "drop_list_size": len(drop)}
json.dump(rep, open(os.path.join(a.out, "filter.json"), "w"), indent=1)
print("REPORT", json.dumps(rep)); sys.exit(0)
