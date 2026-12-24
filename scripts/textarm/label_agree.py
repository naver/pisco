"""Campaign textarm, gate 0 (d), stdlib + datasets (CPU part of scripts/textarm/label_check.sbatch): of the rows the
uncompressed decoder answered from the RAW pages, the share whose answer CONTAINS the stored answer.

Input: a shard written by scripts/relabel_mm_teacher.py (mistral_label = the uncompressed decoder's answer,
gold_label = the stored answer). Text is compared lower-cased, punctuation and spaces normalised, thousands commas
removed. Prints the share per source and overall; exit 0 if overall >= --bar, else 4.
A set that is ALREADY relabelled (it carries both columns, e.g. data/<set>_teacher) is read the same way; --n takes
its first N rows.
  python scripts/textarm/label_agree.py <shard dir | relabelled set> [--bar 0.70] [--n N] [--out file.json]
"""
import argparse
import json
import re
import sys
from collections import defaultdict


def norm(s):
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", (s or "").lower())
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|%", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("--bar", type=float, default=0.70)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0, help="only the first N rows (0 = all)")
    a = ap.parse_args()
    import datasets
    d = datasets.load_from_disk(a.shard)
    if isinstance(d, datasets.DatasetDict):
        d = d["train"]
    if a.n:
        d = d.select(range(min(a.n, len(d))))
    d = d.select_columns(["mistral_label", "gold_label", "source", "query", "query_id"])
    per, examples = defaultdict(list), []
    for r in d:
        g, t = norm(r["gold_label"]), norm(r["mistral_label"])
        ok = bool(g) and (f" {g} " in f" {t} ")
        per[r["source"]].append(ok); per["ALL"].append(ok)
        if not ok and len(examples) < 12:
            examples.append(dict(query_id=r["query_id"], query=r["query"], stored=r["gold_label"], answer=r["mistral_label"]))
    res = {s: dict(n=len(v), contains=sum(v) / len(v)) for s, v in per.items()}
    for s, v in sorted(res.items(), key=lambda kv: -kv[1]["n"]):
        print(f"[labels] {s:40s} n {v['n']:5d}  answer contains the stored answer {100 * v['contains']:5.1f}%")
    for e in examples:
        print(f"   miss: {e['query'][:80]!r}  stored {e['stored'][:40]!r}  answer {e['answer'][:60]!r}")
    share = res["ALL"]["contains"]
    if a.out:
        json.dump(dict(per_source=res, bar=a.bar, misses=examples), open(a.out, "w"), indent=1)
    print(f"RESULT n={res['ALL']['n']} contains={share:.3f} bar={a.bar} verdict={'PASS' if share >= a.bar else 'FAIL'}")
    sys.exit(0 if share >= a.bar else 4)


if __name__ == "__main__":
    main()
