"""Campaign rebuild, gate 1 report (decides nothing): page word recall by fifth of the page. Stdlib only.

The reference transcription's words (scripts/analyze_mem_recall.norm) are cut into 5 consecutive fifths by position;
recall of a fifth = share of that fifth's words found in the model's whole rebuild (bag of words, each word counted at
most as often as the rebuild has it: analyze_mem_recall.recall on the fifth). Mean over pages, per model, plus the
model - K difference per fifth with a paired bootstrap 95% CI. A word of one fifth may match the same word written
for another fifth, so a fifth's recall is an upper bound on position-faithful recall.

  python3 -I scripts/rebuild/recall_fifths.py --ref expQ/rebuild/recall/ref_heldout.json \
      --models k=expQ/rebuild/recall/k_heldout.json s=expQ/rebuild/recall/s_heldout.json --base k
"""
import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from analyze_mem_recall import norm, recall  # noqa: E402


def load(p):
    return {r["query_id"]: r for r in json.load(open(p))["records"]}


def fifths(ref_text, hyp_text):
    w = norm(ref_text).split()
    hyp = norm(hyp_text)
    if len(w) < 5:
        return None
    cuts = [round(i * len(w) / 5) for i in range(6)]
    return [recall(" ".join(w[cuts[i]:cuts[i + 1]]), hyp) for i in range(5)]


def ci(d, reps=2000, seed=0):
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(.025 * reps)], ms[int(.975 * reps) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--base", default="k")
    a = ap.parse_args()
    ref = load(a.ref)
    models = dict(m.split("=", 1) for m in a.models)
    recs = {k: load(v) for k, v in models.items()}
    ids = [q for q in ref if all(q in r for r in recs.values())]
    per = {}
    for k, r in recs.items():
        per[k] = {}
        for q in ids:
            f = fifths(ref[q]["text"], r[q]["text"])
            if f is not None and None not in f:
                per[k][q] = f
    ids = [q for q in ids if all(q in per[k] for k in per)]
    print(f"pages {len(ids)} (reference words >= 5 on every model)")
    print("model   " + "  ".join(f"fifth{i + 1}" for i in range(5)) + "   top-bottom")
    for k in per:
        m = [sum(per[k][q][i] for q in ids) / len(ids) for i in range(5)]
        print(f"{k:7s} " + "  ".join(f"{x:6.3f}" for x in m) + f"   {m[0] - m[4]:+.3f}")
    if a.base in per:
        for k in per:
            if k == a.base:
                continue
            row = []
            for i in range(5):
                d = [per[k][q][i] - per[a.base][q][i] for q in ids]
                lo, hi = ci(d)
                row.append(f"{sum(d) / len(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"{k}-{a.base}: " + " | ".join(row))


if __name__ == "__main__":
    main()
