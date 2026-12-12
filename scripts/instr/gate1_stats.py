#!/usr/bin/env python3
"""Campaign instr: side numbers of a gate-1 read (CAMPAIGN.md "Gate 1 ... Report beside it"). Stdlib only, small JSON.

For each MODEL_EVAL_DIR and SET, reads the `none` file (eval_mm_4b.sh, no compressor prefix), the `query` file (QD=1)
and every `instr-I*` file, and prints per prefix: n, judge accuracy, unparseable, answers at the cap (I* files only:
eval_instr.py records `answer_tokens`; eval_mm_4b.sh files do not), total <MEM>s and growth vs `none`, the share of
the question's gain filled, and judge accuracy on numeric vs non-numeric gold answers with the paired difference to
`none` (bootstrap 95% CI, 2000 resamples, seed 0). Optional --base FILE: the uncompressed decoder on the same rows.
Numeric = the first gold answer is a number once currency signs, commas, spaces and one unit word are stripped
(a definition made here; it decides nothing, it is reported).
  python3 -I scripts/instr/gate1_stats.py --set mm_docqa_1500_1m --base <file> expQ/instr/qd_s42/eval …
"""
import argparse, glob, json, os, random, re

NUM = re.compile(r"^[-+]?(\d+([.,]\d+)*)(\s*(%|percent|million|billion|thousand|bn|m|k|years?|days?|kg|km|cm|mm))?$")


def is_numeric(ans):
    a = (ans or "").strip().lower().replace("$", "").replace("€", "").replace("£", "").replace("¥", "").strip()
    return bool(NUM.match(a))


def load(f):
    d = json.load(open(f))
    return d["summary"], {r["query_id"]: r for r in d["records"]}


def boot(diffs, n=2000):
    rnd = random.Random(0); m = len(diffs)
    if m == 0:
        return float("nan"), float("nan"), float("nan")
    xs = sorted(sum(diffs[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(diffs) / m, xs[int(.025 * n)], xs[int(.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--set", required=True, help="data set basename, e.g. mm_docqa_1500_1m")
    ap.add_argument("--base", default=None, help="uncompressed decoder result file on the same rows")
    ap.add_argument("--cap", type=int, default=512)
    a = ap.parse_args()
    base = load(a.base)[1] if a.base else None
    for d in a.dirs:
        fs = sorted(glob.glob(os.path.join(d, f"mm_docqa_*_mnt{a.cap}_{a.set}.json")))
        none = [f for f in fs if os.path.basename(f).startswith("mm_docqa_pisco_") and "_qd_" not in f]
        if len(none) != 1:
            print(f"{d}: expected one none file, got {none}"); continue
        sn, rn = load(none[0])
        q = [f for f in fs if os.path.basename(f).startswith("mm_docqa_pisco_") and "_qd_" in f]
        qacc = load(q[0])[0]["judge"] if q else None
        num = {k: is_numeric((r.get("answers") or [""])[0]) for k, r in rn.items()}
        nn = sum(num.values())
        print(f"== {d}  set {a.set}  numeric rows {nn}/{len(rn)}")
        if base:
            bn = [base[k]["judge"] for k in rn if k in base and num[k]]
            bo = [base[k]["judge"] for k in rn if k in base and not num[k]]
            print(f"   uncompressed decoder: all {sum(base[k]['judge'] for k in rn if k in base)/len(rn):.3f}"
                  f"  numeric {sum(bn)/max(1,len(bn)):.3f}  non-numeric {sum(bo)/max(1,len(bo)):.3f}")
        mn = sum(r["mems_used"] for r in rn.values())
        hdr = (f"   {'prefix':8} {'n':>5} {'judge':>6} {'unpars':>6} {'at_cap':>7} {'mems':>9} {'growth':>7}"
               f" {'gap_fill':>8} {'num':>6} {'d_num vs none [95% CI]':>24} {'non':>6} {'d_non vs none [95% CI]':>24}")
        print(hdr)
        if not any(os.path.basename(f).startswith("mm_docqa_instr-") for f in fs):
            print(f"   WARNING: no mm_docqa_instr-*_mnt{a.cap}_{a.set}.json file in {d}: no instruction row")
        for f in fs:
            b = os.path.basename(f)
            lab = "none" if f == none[0] else ("query" if f in q else re.sub(r"^mm_docqa_instr-([^_]+)_.*", r"\1", b))
            s, r = load(f)
            if set(r) != set(rn):
                print(f"   {lab:8} rows differ from none ({len(r)} vs {len(rn)})"); continue
            m = sum(x["mems_used"] for x in r.values())
            cap = [x.get("answer_tokens") for x in r.values()]
            atc = (f"{sum(1 for t in cap if t is not None and t >= a.cap - 2)}/{len(cap)}"
                   if all(t is not None for t in cap) else "n/a")
            fill = ""
            if qacc is not None and lab not in ("none", "query") and qacc != sn["judge"]:
                fill = f"{(s['judge'] - sn['judge']) / (qacc - sn['judge']):+.2f}"
            dn = [r[k]["judge"] - rn[k]["judge"] for k in rn if num[k]]
            do = [r[k]["judge"] - rn[k]["judge"] for k in rn if not num[k]]
            an = sum(r[k]["judge"] for k in rn if num[k]) / max(1, nn)
            ao = sum(r[k]["judge"] for k in rn if not num[k]) / max(1, len(rn) - nn)
            mdn, lon, hin = boot(dn); mdo, loo, hio = boot(do)
            print(f"   {lab:8} {len(r):5d} {s['judge']:6.3f} {s.get('judge_unparseable', '?'):>6} {atc:>7} {m:9d}"
                  f" {100 * (m - mn) / mn:+6.2f}% {fill:>8} {an:6.3f} {100*mdn:+6.1f} [{100*lon:+5.1f},{100*hin:+5.1f}]"
                  f" {ao:6.3f} {100*mdo:+6.1f} [{100*loo:+5.1f},{100*hio:+5.1f}]")


if __name__ == "__main__":
    main()
