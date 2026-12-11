#!/usr/bin/env python
"""Inventory for the first-shot stage-2 set: rows, sources, text lengths and teacher-text coverage of the stage-2 sets
on disk, and the train sizes of the the_cauldron configs that could supply infographics / scans / diagrams / screens.
CPU only (SLURM). python -u scripts/firstshot/inventory.py --out expQ/firstshot/inventory_<job>.json"""
import argparse, collections, json, os, statistics
import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETS = ["mm_pretrain_pdfa_1m_desc", "mm_pretrain_wiki_1m_desc", "mm_pretrain_natural_desc", "mm_pretrain_charts_desc",
        "mm_pretrain_charts", "nav_pretrain_desc", "mm_pretrain_v2"]
CAULDRON = ["docvqa", "infographic_vqa", "visualmrc", "ai2d", "screen2words", "iam", "rendered_text", "st_vqa",
            "ocrvqa", "chartqa", "figureqa", "dvqa", "plotqa", "chart2text", "diagram_image_to_text", "tqa",
            "hitab", "finqa", "tat_qa", "tabmwp", "robut_wtq", "robut_sqa", "robut_wikisql", "multihiertt",
            "infographic_vqa", "websight", "datikz", "textcaps", "localized_narratives"]

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
res = {"disk": {}, "cauldron": {}}
for s in SETS:
    p = os.path.join(ROOT, "data", s)
    if not os.path.isdir(p):
        res["disk"][s] = "missing"; continue
    d = datasets.load_from_disk(p)
    d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    cols = d.column_names
    info = {"rows": len(d), "columns": cols}
    if "source" in cols:
        info["sources"] = dict(collections.Counter(d["source"]).most_common(12))
    n = min(len(d), 2000); sub = d.select(range(0, len(d), max(1, len(d) // n))).select_columns(
        [c for c in ("text", "teacher_text") if c in cols])
    for c in sub.column_names:
        w = [len((t or "").split()) for t in sub[c]]
        info[c + "_words"] = {"p10": sorted(w)[len(w) // 10], "p50": statistics.median(w),
                              "p90": sorted(w)[9 * len(w) // 10], "empty_share": round(sum(x == 0 for x in w) / len(w), 3)}
    im = d.select([0, len(d) // 2, len(d) - 1])["image"]
    info["image_sizes"] = [list(i.size) for i in im]
    res["disk"][s] = info
    print(s, json.dumps(info), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
for c in dict.fromkeys(CAULDRON):
    try:
        b = datasets.load_dataset_builder("HuggingFaceM4/the_cauldron", c)
        res["cauldron"][c] = {k: v.num_examples for k, v in (b.info.splits or {}).items()}
    except Exception as e:                                   # offline node or unknown config: reported, not fatal
        res["cauldron"][c] = f"ERR {type(e).__name__}: {str(e)[:120]}"
    print("cauldron", c, res["cauldron"][c], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("DONE", a.out)
