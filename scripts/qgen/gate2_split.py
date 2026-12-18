"""Gate-2 side reads on existing eval JSON (stdlib, seconds; safe on the login node).
For a pair of judge-scored files on the SAME questions: the digit/words split of scripts/qgen/free_probes.py
(`kind`), the share of answers at the generation cap, slots per page and tokens per slot.
  python3 -I scripts/qgen/gate2_split.py A.json B.json NAME_A NAME_B [CAP]
"""
import json, random, sys


def kind(r):
    a = " ".join(r["answers"]) if isinstance(r["answers"], list) else str(r["answers"])
    return "number in answer" if any(c.isdigit() for c in a) else "words only"


def boot(d, reps=2000):
    rng = random.Random(0); n = len(d)
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps) - 1]


a_path, b_path, na, nb = sys.argv[1:5]
cap = int(sys.argv[5]) if len(sys.argv) > 5 else 512
A = json.load(open(a_path)); B = json.load(open(b_path))
ra = {r["query_id"]: r for r in A["records"]}; rb = {r["query_id"]: r for r in B["records"]}
groups = {}
for q, r in ra.items():
    s = rb.get(q)
    if s is None or r.get("judge") is None or s.get("judge") is None:
        continue
    groups.setdefault(kind(r), []).append(r["judge"] - s["judge"])
print(f"| Answer type | n (questions) | {na} - {nb} (judge pt, 95% CI) |\n|---|---|---|")
for k in ("number in answer", "words only"):
    d = groups.get(k, [])
    if not d:
        continue
    lo, hi = boot(d)
    print(f"| {k} | {len(d)} | {100*sum(d)/len(d):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] |")
for nm, f in ((na, A), (nb, B)):
    rs = f["records"]
    # answers at the cap: a prediction is capped when it has no trailing sentence end and is long
    long_share = sum(1 for r in rs if len(r["prediction"]) > 1200) / len(rs)
    mems = [r["mems_used"] for r in rs if r.get("mems_used")]
    imgs = [r["n_images"] for r in rs if r.get("n_images")]
    print(f"[{nm}] n {len(rs)} | answers over 1200 chars (cap {cap} proxy): {100*long_share:.1f}% | "
          f"slots/question mean {sum(mems)/max(1,len(mems)):.0f} | pages/question mean {sum(imgs)/max(1,len(imgs)):.1f} | "
          f"image_compr_rate {f['summary'].get('image_compr_rate')}")
