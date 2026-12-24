"""Export the gold page (JPEG, as the eval stores it) of chosen questions, for a qualitative look at failures.
   cpu.sbatch scripts/evalcheck/dump_cases.py --data eval_data/mm_docqa_1500_1m --ids expQ/evalcheck/cases.json --out expQ/evalcheck/cases"""
import argparse, json, os, io
import datasets
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--ids"); ap.add_argument("--out")
a = ap.parse_args()
want = json.load(open(a.ids))                      # {query_id: short name}
ds = datasets.load_from_disk(a.data)
ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
ds = ds.cast_column("doc_images", datasets.Sequence(datasets.Image(decode=False)))
meta = {}
qids = ds["query_id"]
for i, q in enumerate(qids):
    if q not in want:
        continue
    r = ds[i]
    name = want[q]
    gp = list(r["gold_positions"])
    info = {"query": r["query"], "answers": r["answers"], "gold_positions": gp, "n_pages": len(r["doc_images"]), "pages": []}
    for j, im in enumerate(r["doc_images"]):
        img = Image.open(io.BytesIO(im["bytes"]))
        info["pages"].append({"page": j, "size": img.size, "gold": j in gp})
        if j in gp:
            fn = os.path.join(a.out, f"{name}_p{j}.jpg")
            with open(fn, "wb") as f:
                f.write(im["bytes"])
    meta[name] = info
    print(name, info["query"][:80], info["answers"][:2], info["pages"], flush=True)
json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
print("exported", len(meta), "of", len(want))
