"""Held-out check: does a new eval set share questions (by id or by normalised text) with any existing eval set?
CPU (SLURM).  python -u scripts/firstshot/check_ids.py eval_data/heldout_docs_1m"""
import collections, os, re, sys
import datasets
norm = lambda q: re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()
new = sys.argv[1]
d = datasets.load_from_disk(new); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
N = list(zip(d["source"], d["query_id"], d["query"]))
print("new set rows per source", collections.Counter(s for s, _, _ in N))
print("new set: unique ids per source", {s: len({i for t, i, _ in N if t == s}) for s in set(s for s, _, _ in N)},
      "unique questions", {s: len({norm(q) for t, _, q in N if t == s}) for s in set(s for s, _, _ in N)})
root = "eval_data"
for e in sorted(os.listdir(root)):
    p = os.path.join(root, e)
    if p.rstrip("/") == new.rstrip("/") or not os.path.exists(os.path.join(p, "dataset_dict.json")):
        continue
    try:
        x = datasets.load_from_disk(p); x = x["train"] if isinstance(x, datasets.DatasetDict) else x
        if not {"source", "query_id", "query"} <= set(x.column_names):
            continue
        E = list(zip(x["source"], x["query_id"], x["query"]))
    except Exception as ex:
        print("skip", e, type(ex).__name__); continue
    for s in sorted(set(t for t, _, _ in N)):
        ei = {str(i).split("__")[0] for t, i, _ in E if t == s}; eq = {norm(q) for t, _, q in E if t == s}
        if not ei:
            continue
        ni = [str(i) for t, i, _ in N if t == s]; nq = [norm(q) for t, _, q in N if t == s]
        print(f"{e:32s} {s:9s} eval rows {sum(t == s for t, _, _ in E):5d} ids {len(ei):5d} | new rows sharing an id "
              f"{sum(i in ei for i in ni):4d}, sharing the question text {sum(q in eq for q in nq):4d}"
              + (f"  e.g. ids {sorted(ei)[:2]}" if e == "mm_docqa_1500_1m" else ""))
