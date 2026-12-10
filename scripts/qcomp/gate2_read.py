#!/usr/bin/env python3
"""Gate-2 readout of campaign qcomp (stdlib only; safe on the login node: small JSON).
Pairs arm Q (expQ/qcomp/ft_qd_s<seed>/eval, QD=1) with the control finetune at the same seed and with the
uncompressed decoder, per query_id, on documents / photos / text at both seeds, then applies CAMPAIGN.md "Gate 2":
  documents PASS = diff >= +3 pt, 95% CI above 0, diff above the seed floor, at BOTH seeds;
  a guard (photos, text) FAILS on diff <= -3 pt with the CI below 0; a guard gain on a set whose slot budget grew > 5%
  is not a result; the known positive (uncompressed - control on documents >= +10 pt at both seeds) must hold, else the
  gate decides nothing; PROMISING = documents McNemar p < .05 and positive at both seeds, no guard loss, under the bar.
Default = the law's read: control at cap 512 = campaign longread's arm C files (expQ/longread/ctl_P_s<seed>/eval).
  python3 scripts/qcomp/gate2_read.py [--json out.json]
  python3 scripts/qcomp/gate2_read.py --cap 32 --ctl_fmt expQ/rebuild/ft_P_s{seed}/eval   # smoke on cap-32 files
"""
import argparse
import json
import os
import sys

ROOT = "/beegfs/scratch/user/hdejean/pisco"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from paired_judge import bootstrap_ci, mcnemar, records, stats  # noqa: E402  (run, never edited)

SETS = [("documents", "mm_docqa_1500_1m", ""), ("photos", "mm_naturalqa_1500", ""), ("text", "text_mrqa_ood_1500", "_cml4096")]
SEEDS = (42, 43)


def pair(A, B, metric="judge"):
    ids = [i for i in A if i in B and metric in A[i] and metric in B[i]]
    return ids, [(float(A[i][metric]), float(B[i][metric])) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=512, help="answer cap of the control / uncompressed files")
    ap.add_argument("--ctl_fmt", default="expQ/longread/ctl_P_s{seed}/eval")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--json", default="")
    ap.add_argument("--unpaired", default="", help="guard sets (photos,text) whose two sides loaded different md5s of the "
                    "law's files: they do not pair (CAMPAIGN.md); printed, labelled, never used by the verdict")
    a = ap.parse_args()
    unp = {x for x in a.unpaired.split(",") if x}
    assert unp <= {"photos", "text"}, "only a guard set can be unpaired: documents decides the gate"
    cs = "" if a.cap == 32 else f"_mnt{a.cap}"
    out, missing, rows = {}, [], []
    ctl_mean = {}
    for name, dset, cml in SETS:
        for s in SEEDS:
            fq = f"{ROOT}/expQ/qcomp/ft_qd_s{s}/eval/mm_docqa_pisco_px1003520{cml}_qd_mnt512_{dset}.json"
            fc = f"{ROOT}/{a.ctl_fmt.format(seed=s)}/mm_docqa_pisco_px1003520{cml}{cs}_{dset}.json"
            fb = f"{ROOT}/expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520{cml}{cs}_{dset}.json"
            miss = [f for f in (fq, fc) if not os.path.exists(f)]
            if miss:
                missing += miss
                continue
            Q, C = records(fq), records(fc)
            ids, pr = pair(Q, C)
            if len(ids) < min(len(Q), len(C)):   # the eval writes the file, then the judge scores it in place
                missing.append(f"{fc} (judged pairs {len(ids)} of {min(len(Q), len(C))}: judge not done?)")
                continue
            mq, mc_, d, se, n = stats(pr)
            lo, hi = bootstrap_ci(pr, a.boot)
            mcn = mcnemar(pr)
            sq = sum(Q[i].get("mems_used", 0) for i in ids)
            sc = sum(C[i].get("mems_used", 0) for i in ids)
            r = dict(set=name, seed=s, n=n, n_q=len(Q), n_ctl=len(C), q=mq, ctl=mc_, diff=d, lo=lo, hi=hi,
                     q_only=mcn[0] if mcn else None, ctl_only=mcn[1] if mcn else None, p=mcn[2] if mcn else None,
                     slot_growth_pct=100 * (sq / sc - 1) if sc else None,
                     per_source={})
            for src in sorted({Q[i].get("source", "?") for i in ids}):
                sp = [(float(Q[i]["judge"]), float(C[i]["judge"])) for i in ids if Q[i].get("source", "?") == src]
                r["per_source"][src] = dict(n=len(sp), diff=stats(sp)[2])
            if os.path.exists(fb):
                bids, bp = pair(records(fb), C)
                _, _, bd, _, bn = stats(bp)
                blo, bhi = bootstrap_ci(bp, a.boot)
                r.update(base=sum(x for x, _ in bp) / bn, base_n=bn, base_minus_ctl=bd, base_lo=blo, base_hi=bhi)
            else:
                missing.append(fb)
            ctl_mean[(name, s)] = sum(float(c["judge"]) for c in C.values()) / len(C)
            rows.append(r)
    floor = {nm: abs(ctl_mean[(nm, 42)] - ctl_mean[(nm, 43)]) for nm, _, _ in SETS
             if (nm, 42) in ctl_mean and (nm, 43) in ctl_mean}
    print(f"control files: {a.ctl_fmt} at cap {a.cap}; arm Q at cap 512; judge accuracy (higher is better)")
    print("| set | seed | n pairs | arm Q | control | diff pt (95% CI) | Q-only / ctl-only, p | seed floor pt | "
          "uncompressed (- control, pt) | slots Q vs ctl |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fl = floor.get(r["set"])
        b = f"{r['base']:.3f} ({100 * r['base_minus_ctl']:+.1f} [{100 * r['base_lo']:+.1f}, {100 * r['base_hi']:+.1f}])" if "base" in r else "missing"
        mc = f"{r['q_only']} / {r['ctl_only']}, {r['p']:.2g}" if r["p"] is not None else "-"
        print(f"| {r['set']}{' (NOT PAIRED: md5 differs)' if r['set'] in unp else ''} | {r['seed']} | {r['n']} | {r['q']:.3f} | {r['ctl']:.3f} | {100 * r['diff']:+.1f} "
              f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | {mc} | {'-' if fl is None else f'{100 * fl:.1f}'} | {b} | "
              f"{r['slot_growth_pct']:+.1f}% |")
        print("|  | per source |  |  |  | " + ", ".join(f"{k} {100 * v['diff']:+.1f} (n {v['n']})" for k, v in r["per_source"].items()) + " |  |  |  |  |")
    R = {(r["set"], r["seed"]): r for r in rows}
    need = [(nm, s) for nm, _, _ in SETS for s in SEEDS if nm not in unp]
    if any(k not in R for k in need) or any("base" not in R[("documents", s)] for s in SEEDS if ("documents", s) in R):
        verdict = "INCOMPLETE"
    else:
        docs = [R[("documents", s)] for s in SEEDS]
        known = all(d["base_minus_ctl"] >= .10 for d in docs)
        dpass = all(d["diff"] >= .03 and d["lo"] > 0 and d["diff"] > floor["documents"] for d in docs)
        gloss = [f"{nm} s{s}" for nm in ("photos", "text") if nm not in unp for s in SEEDS
                 if R[(nm, s)]["diff"] <= -.03 and R[(nm, s)]["hi"] < 0]
        prom = all(d["diff"] > 0 and d["p"] is not None and d["p"] < .05 for d in docs) and not gloss
        verdict = ("NO-DECISION (known positive missed)" if not known else
                   "PASS" if dpass and not gloss else "PROMISING" if prom else "FAIL")
        if unp and verdict in ("PASS", "PROMISING"):
            verdict += f" on documents (guards unread: {', '.join(sorted(unp))} md5 differs)"
        for nm in ("photos", "text"):
            for s in SEEDS:
                if nm in unp or (nm, s) not in R:
                    continue
                g = R[(nm, s)]
                if g["diff"] > 0 and g["slot_growth_pct"] > 5:
                    print(f"note: {nm} s{s} gain {100 * g['diff']:+.1f} pt is not a result (slots {g['slot_growth_pct']:+.1f}% > 5%)")
        if gloss:
            print("guard loss: " + ", ".join(gloss))
    print(f"GATE2 {verdict}" + (f"  (missing {len(set(missing))} file(s))" if missing else ""))
    missing = sorted(set(missing))
    for f in missing:
        print("  missing:", f)
    if a.json:
        json.dump(dict(cap=a.cap, ctl_fmt=a.ctl_fmt, verdict=verdict, unpaired=sorted(unp), floor=floor, rows=rows, missing=missing),
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
