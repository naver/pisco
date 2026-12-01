"""Campaign rebuild, gate 1 for arm W: pair the cued-readout passes of scripts/rebuild/cued_recall.py. Stdlib only.

Per page, word recall (scripts/analyze_mem_recall.recall, the plain-AE gate's metric) of the rebuilt window vs the
window's own text layer (ref_<window>.json). Content gain of a (model, prompt) = recall with the page's own slots -
recall with another page's slots. Reads, from --dir (file names fixed by CAMPAIGN.md "Gate 1 for W"):
  w_wae_last_{own,other}    W, W prompt, last window                 -> W's content gain
  k_wae_last_{own,other}    K, W prompt, last window                 -> K's content gain, prompt 1
  k_cont_last_{own,other}   K, continuation prompt, last window      -> K's content gain, prompt 2
  k_cont_top_{own,other}    K, continuation prompt, top window       -> known-positive control (>= +10 pt, CI > 0)
K's gain = the prompt with the LARGER mean gain. Gate: W gain - K gain >= +3 pt with the 95% CI above 0 (paired per
page, bootstrap 2,000 + sign test). The W guard (plain-AE recall vs K on the three gate-1 sets) is read apart.
  python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued      (plumbing pass: --dir …/cued_lim5)
"""
import argparse
import json
import math
import os
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from analyze_mem_recall import norm, recall  # noqa: E402


def load(p):
    return {r["query_id"]: r for r in json.load(open(p))["records"]}


def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)


def boot(d, reps=2000, seed=0):
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(.025 * reps)], ms[int(.975 * reps) - 1]


def stats(d):
    lo, hi = boot(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return {"n": len(d), "mean": sum(d) / len(d), "lo": lo, "hi": hi, "pos": pos, "neg": neg, "p": sign_p(pos, neg)}


def fmt(s):
    return (f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]  n {s['n']}  +{s['pos']}/-{s['neg']}  "
            f"sign p {s['p']:.2g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--suffix", default="", help="file-name suffix (default none)")
    ap.add_argument("--out", default=None, help="json summary (default <dir>/gate_w<suffix>.json)")
    a = ap.parse_args()
    P = lambda n: os.path.join(a.dir, n + a.suffix + ".json")  # noqa: E731
    refs = {w: load(P(f"ref_{w}")) for w in ("last", "top")}
    per = {}
    for name in ("w_wae_last", "k_wae_last", "k_cont_last", "k_cont_top"):
        w = name.rsplit("_", 1)[1]
        own, oth = load(P(name + "_own")), load(P(name + "_other"))
        r = refs[w]
        qs = [q for q in r if q in own and q in oth]
        rows = {}
        for q in qs:
            rn = norm(r[q]["text"])
            ro, rx = recall(rn, norm(own[q]["text"])), recall(rn, norm(oth[q]["text"]))
            if ro is not None and rx is not None:
                rows[q] = (ro, rx)
        if not rows:
            sys.exit(f"{name}: 0 pages paired (ref {len(r)}, own {len(own)}, other {len(oth)}) -- check --dir / --suffix")
        per[name] = rows
        g = stats([o - x for o, x in rows.values()])
        print(f"{name:12s} recall own {sum(o for o, _ in rows.values()) / len(rows):.3f} other "
              f"{sum(x for _, x in rows.values()) / len(rows):.3f}  content gain {fmt(g)}")
    gk = {k: sum(o - x for o, x in per[k].values()) / len(per[k]) for k in ("k_wae_last", "k_cont_last")}
    kname = max(gk, key=gk.get)
    qs = [q for q in per["w_wae_last"] if q in per[kname]]
    d = [(per["w_wae_last"][q][0] - per["w_wae_last"][q][1]) - (per[kname][q][0] - per[kname][q][1]) for q in qs]
    gate = stats(d)
    ctrl = stats([o - x for o, x in per["k_cont_top"].values()])
    ctrl_ok = ctrl["mean"] >= 0.10 and ctrl["lo"] > 0
    passed = ctrl_ok and gate["mean"] >= 0.03 and gate["lo"] > 0
    print(f"K's prompt = {kname} (larger mean gain: wae {gk['k_wae_last']:+.3f}, cont {gk['k_cont_last']:+.3f})")
    print(f"known-positive control (K, cont, top window) own - other {fmt(ctrl)} -> {'OK' if ctrl_ok else 'FAIL'}")
    print(f"GATE W content gain - K content gain {fmt(gate)}")
    verdict = ("readout registers no content: decides nothing" if not ctrl_ok
               else "PASS (guard read apart)" if passed else "no pass")
    print(f"RESULT gate_w_diff={gate['mean']:.4f} lo={gate['lo']:.4f} hi={gate['hi']:.4f} n={gate['n']} "
          f"control={ctrl['mean']:.4f} control_ok={int(ctrl_ok)} k_prompt={kname} -> {verdict}")
    out = a.out or os.path.join(a.dir, f"gate_w{a.suffix}.json")
    with open(out, "w") as f:
        json.dump({"gate": gate, "control": ctrl, "k_prompt": kname, "k_gains": gk, "verdict": verdict,
                   "per_page": {k: {q: list(v) for q, v in rows.items()} for k, rows in per.items()}}, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
