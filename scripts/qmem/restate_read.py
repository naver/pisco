#!/usr/bin/env python3
"""Arm QR read-out (restate-then-answer; campaign_qmem/CAMPAIGN.md gate 4 + "Health per arm"), stdlib only, small JSON.

Reads the files scripts/qmem/eval_qr.sbatch wrote (eval_mm_4b.sh names, predictions stripped of the restated question by
scripts/qmem/restate_strip.py BEFORE the judge). Per read, row for row:
  health: n judged, judge_unparseable 0, compress_query / query_compr_rate as launched, restate_strip present, raw
    generations >= 512 characters (an UPPER bound of answers at the 512-token cap; bar 5%), <MEM> rows: a QC=1 read has
    EXACTLY arm Q2's slots for the same question (same inputs, same question rate 2), a QC=0 read exactly the control's;
  restatement: share restated ("ok"), share word for word (normalised), mean content-word recall, "no_answer" share;
  pairs (scripts/paired_judge.py, run unchanged): QR - control (documents pair across the merge via 196494; photos /
    text / mixed pair with the FRESH control read of the same job, expQ/qmem/ctl_qr_P_s42/eval, owner REQUEST
    2026-12-15 20:10 "plus the control read", when that read passes health; else they fall back to the recorded
    pre-merge control, labelled "not paired", owner answer A); QR - Q2 (same code, same inputs: the ONE change of the
    arm); uncompressed - control on documents (known positive, bar >= +10 pt);
  fresh control health (photos / text / mixed): n judged, judge_unparseable 0, question plain, <MEM> count equal row
    for row to the recorded control (same inputs); beside, deciding nothing: identical predictions vs the recorded
    control, fresh - recorded (run noise), Q2 - fresh control (arm Q2's guards on today's code, another job);
  cuts (descriptive, documents QC=1): QR - control on the rows restated word for word vs the others.
Usage: python3 -I scripts/qmem/restate_read.py [--model_dir expQ/qmem/ft_qr_s42] [--json out.json]
Prints one line per read and a final RESULT line; exit 1 if any present read fails health, else 0.
"""
import argparse
import json
import os
import re
import subprocess
import sys

R = "/beegfs/scratch/user/hdejean/pisco"
CTL = f"{R}/expQ/longread/ctl_P_s42/eval"
MIXCTL = f"{R}/expQ/qcomp/ctl_P_s42/eval"
Q2 = f"{R}/expQ/qmem/ft_qc_s42_r2/eval"
BASE = f"{R}/expQ/base_qwen35_4b/eval"
DOCS, TEXT, MIX = "mm_docqa_pisco_px1003520", "mm_docqa_pisco_px1003520_cml4096", "mm_docqa_pisco_k8_px1003520_cml2048"
SETS = {   # set -> (prefix, data name, control dir, n, pairs with the control across the merge?)
    "docs": (DOCS, "mm_docqa_1500_1m", CTL, 1500, True),
    "photos": (DOCS, "mm_naturalqa_1500", CTL, 1500, False),
    "text": (TEXT, "text_mrqa_ood_1500", CTL, 1500, False),
    "mixed": (MIX, "slotcheck_docqa_imgtext_500", MIXCTL, 500, False),
}
UNCOMP = f"{BASE}/mm_docqa_base_px1003520_mnt512_mm_docqa_1500_1m.json"
FRESH = f"{R}/expQ/qmem/ctl_qr_P_s42/eval"   # eval_qr.sbatch reads 5-7 (the control, question plain, this job)
GUARDS = ("photos", "text", "mixed")


def load(path):
    d = json.load(open(path))
    return d["summary"], {r["query_id"]: r for r in d["records"]}


def pair(a, b):
    p = subprocess.run([sys.executable, "-I", f"{R}/scripts/paired_judge.py", a, b], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("ALL "):
            f = line.split()
            lo, hi = re.findall(r"-?\d+\.\d+", line.split("[", 1)[1].split("]", 1)[0])
            return {"n": int(f[1]), "a": float(f[2]), "b": float(f[3]), "diff": float(f[4]), "lo": float(lo),
                    "hi": float(hi), "a_only": int(f[-3]), "b_only": int(f[-2]), "p": float(f[-1])}
    raise SystemExit(f"paired_judge failed on {a} vs {b}: {p.stderr[-400:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=f"{R}/expQ/qmem/ft_qr_s42")
    ap.add_argument("--json")
    ap.add_argument("--fresh_ctl", default=FRESH, help="eval dir of the fresh control read (tests point it elsewhere)")
    a = ap.parse_args()
    md = a.model_dir if a.model_dir.startswith("/") else f"{R}/{a.model_dir}"
    fresh, fresh_ok = {}, {}   # set -> health row of the fresh control read; set -> its file when healthy
    for st in GUARDS:
        pre, data, cdir, want_n, _ = SETS[st]
        f, old = f"{a.fresh_ctl}/{pre}_mnt512_{data}.json", f"{cdir}/{pre}_mnt512_{data}.json"
        if not os.path.exists(f):
            fresh[st] = {"read": f"CTL fresh {st} QC=0", "status": "missing", "file": f}
            continue
        summ, recs = load(f)
        _, orec = load(old)
        n = len(recs)
        judged = sum(1 for r in recs.values() if r.get("judge") in (0, 1, 0.0, 1.0))
        mem_bad = sum(1 for q, r in recs.items() if q not in orec or int(r["mems_used"]) != int(orec[q]["mems_used"]))
        same = sum(1 for q, r in recs.items() if q in orec and r.get("prediction") == orec[q].get("prediction"))
        row = {"read": f"CTL fresh {st} QC=0", "n": n, "judged": judged, "unparseable": summ.get("judge_unparseable"),
               "flag_as_launched": not summ.get("compress_query"), "mem_rows_bad": mem_bad,
               "same_pred_vs_recorded": same, "judge": round(summ.get("judge", float("nan")), 4)}
        row["health"] = "PASS" if (n == judged == want_n and row["unparseable"] == 0 and row["flag_as_launched"]
                                   and mem_bad == 0) else "FAIL"
        row["fresh_minus_recorded"] = pair(f, old)   # run noise; deciding nothing
        q2f = f"{Q2}/{pre}_qc2_mnt512_{data}.json"
        if os.path.exists(q2f):
            row["q2_vs_fresh"] = pair(q2f, f)          # arm Q2's guard on today's code (another job); deciding nothing
        fresh[st] = row
        if row["health"] == "PASS":
            fresh_ok[st] = f
    reads = [(md, s, True, "") for s in ("docs", "photos", "text", "mixed")] + [(md, "docs", False, ""), (md, "text", False, "")]
    reads.append((f"{md}_step100", "docs", True, "_checkpoint-100"))   # preview, decides nothing
    out, bad, res = [], 0, {}
    for mdir, st, qc, ck in reads:
        pre, data, cdir, want_n, paired_ctl = SETS[st]
        qcs = "qc2_" if qc else ""
        f = f"{mdir}/eval/{pre}_{qcs}mnt512{ck}_{data}.json"
        twin = fresh_ok.get(st) or f"{cdir}/{pre}_mnt512_{data}.json"
        paired_ctl = paired_ctl or st in fresh_ok
        q2 = f"{Q2}/{pre}_{qcs}mnt512_{data}.json"
        label = f"QR{'_step100' if ck else ''} {st} QC={int(qc)}"
        if not os.path.exists(f):
            out.append({"read": label, "status": "missing", "file": f})
            continue
        summ, recs = load(f)
        _, ctl = load(twin)
        _, q2r = load(q2) if os.path.exists(q2) else ({}, {})
        n = len(recs)
        judged = sum(1 for r in recs.values() if r.get("judge") in (0, 1, 0.0, 1.0))
        long_ = sum(1 for r in recs.values() if len(str(r.get("prediction_restate_raw", r.get("prediction", "")))) >= 512)
        rs = summ.get("restate_strip") or {}
        mem_bad, tot, tot_ctl = 0, 0, 0
        for qid, r in recs.items():
            c = ctl.get(qid)
            if c is None:
                mem_bad += 1
                continue
            tot += int(r["mems_used"])
            tot_ctl += int(c["mems_used"])
            ref = (q2r.get(qid) if qc else c)
            mem_bad += ref is None or int(r["mems_used"]) != int(ref["mems_used"])
        flag_ok = bool(summ.get("compress_query")) == qc and (not qc or summ.get("query_compr_rate") == 2)
        row = {"read": label, "n": n, "judged": judged, "unparseable": summ.get("judge_unparseable"),
               "flag_as_launched": flag_ok, "stripped": bool(rs), "raw_ge512_share": round(long_ / n, 4),
               "mem_rows_bad": mem_bad, "slot_growth_pct": round(100 * (tot / tot_ctl - 1), 3) if tot_ctl else None,
               "restated_share": round(rs.get("ok", 0) / n, 4) if rs else None,
               "exact_share": rs.get("exact_share"), "word_recall": rs.get("word_recall_mean"),
               "no_answer_share": round(rs.get("no_answer", 0) / n, 4) if rs else None,
               "judge": round(summ.get("judge", float("nan")), 4)}
        row["health"] = "PASS" if (n == judged == want_n and row["unparseable"] == 0 and flag_ok and rs
                                   and long_ / n <= 0.05 and mem_bad == 0) else "FAIL"
        bad += row["health"] == "FAIL"
        v = pair(f, twin)
        v["paired_across_merge"] = paired_ctl
        v["control_file"] = twin
        row["vs_control"] = v
        if os.path.exists(q2) and not ck:
            row["vs_q2"] = pair(f, q2)
        if st == "docs" and qc and not ck:
            row["known_positive_uncomp_vs_control"] = pair(UNCOMP, twin)
            for cut, keep in (("exact", True), ("altered", False)):   # descriptive cuts, no CI
                ids = [q for q, r in recs.items() if bool(r.get("restate_exact")) == keep and q in ctl]
                if ids:
                    qa = sum(float(recs[q]["judge"]) for q in ids) / len(ids)
                    ca = sum(float(ctl[q]["judge"]) for q in ids) / len(ids)
                    row[f"cut_{cut}"] = {"n": len(ids), "qr": round(qa, 4), "ctl": round(ca, 4), "diff": round(qa - ca, 4)}
        res[label] = row
        out.append(row)
    for st in GUARDS:   # the fresh control's health counts like any read of the job
        row = fresh[st]
        out.append(row)
        bad += row.get("health") == "FAIL"
    for row in out:
        print(" ".join(f"{k}={v}" for k, v in row.items()))
    d = res.get("QR docs QC=1")
    kv = {}
    if d:
        vc = d["vs_control"]
        kv.update(docs_qr=d["judge"], docs_ctl=vc["b"], docs_diff=vc["diff"], docs_lo=vc["lo"], docs_hi=vc["hi"],
                  docs_mcn_qr_only=vc["a_only"], docs_mcn_ctl_only=vc["b_only"], restated_docs=d["restated_share"],
                  exact_docs=d["exact_share"], no_answer_docs=d["no_answer_share"])
        if "vs_q2" in d:
            kv.update(docs_vs_q2=d["vs_q2"]["diff"], docs_vs_q2_lo=d["vs_q2"]["lo"], docs_vs_q2_hi=d["vs_q2"]["hi"])
        kp = d.get("known_positive_uncomp_vs_control")
        if kp:
            kv["uncomp_docs_diff"] = kp["diff"]
        restated_ok = (d["restated_share"] or 0) >= 0.90
        kv["format_learned"] = int(restated_ok)
        if not restated_ok:   # the model did not learn to restate: the read says nothing about restate-then-answer
            kv["gate4"] = "NOT_TESTED"
        elif d["health"] == "PASS" and kp and kp["diff"] >= 0.10:
            kv["gate4"] = "PASS" if vc["lo"] > -0.03 else ("PROMISING" if vc["lo"] >= -0.04 else "FAIL")
        else:
            kv["gate4"] = "UNDECIDED"
    guard_break = []
    for st in GUARDS:
        r = res.get(f"QR {st} QC=1")
        if r:
            sfx = "" if st in fresh_ok else "_notpaired"
            kv[f"{st}_diff{sfx}"] = r["vs_control"]["diff"]
            kv[f"{st}_lo{sfx}"] = r["vs_control"]["lo"]
            kv[f"{st}_hi{sfx}"] = r["vs_control"]["hi"]
            if st in fresh_ok and r["vs_control"]["lo"] < -0.03:   # gate 2's guard bar, paired guards only
                guard_break.append(st)
            if "vs_q2" in r:
                kv[f"{st}_vs_q2"] = r["vs_q2"]["diff"]
                kv[f"{st}_vs_q2_lo"] = r["vs_q2"]["lo"]
    for lab, key in (("QR docs QC=0", "docs_qc0"), ("QR text QC=0", "text_qc0")):
        r = res.get(lab)
        if r:
            kv[f"{key}_diff"] = r["vs_control"]["diff"]
            kv[f"{key}_lo"] = r["vs_control"]["lo"]
    for st in GUARDS:
        fr = fresh[st]
        if "fresh_minus_recorded" in fr:
            kv[f"ctl_{st}_health"] = fr["health"]
            kv[f"ctl_{st}_same_pred"] = fr["same_pred_vs_recorded"]
            kv[f"ctl_{st}_fresh_minus_rec"] = fr["fresh_minus_recorded"]["diff"]
            if "q2_vs_fresh" in fr:
                kv[f"q2_{st}_vs_freshctl"] = fr["q2_vs_fresh"]["diff"]
                kv[f"q2_{st}_vs_freshctl_lo"] = fr["q2_vs_fresh"]["lo"]
    kv["guards_paired"] = len(fresh_ok)
    if kv.get("gate4") in ("PASS", "PROMISING") and guard_break:   # documents clear, a paired guard does not
        kv["gate4"] = "GUARD_FAIL"
        kv["guard_break"] = ",".join(guard_break)
    r = res.get("QR_step100 docs QC=1")
    if r:
        kv.update(step100_docs=r["judge"], step100_docs_diff=r["vs_control"]["diff"], step100_docs_lo=r["vs_control"]["lo"])
    miss = len(reads) - len(res) + sum(1 for st in GUARDS if fresh[st].get("status") == "missing")
    kv["health"] = "PASS" if not bad and not miss else f"FAIL({bad} bad, {miss} missing)"
    print("RESULT " + " ".join(f"{k}={v}" for k, v in kv.items()))
    if a.json:
        json.dump({"reads": out, "result": kv}, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
