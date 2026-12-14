#!/usr/bin/env python3
"""Arm A2 / arm Q2 read-out (campaign_qmem/CAMPAIGN.md gate 3 + "Health per arm"), stdlib only, small JSON.

For each set of one rate-2 read (files `..._qc2_...`), against its control twin (question plain), row for row:
  health: n judged / judge_unparseable / compress_query + query_compr_rate as launched / answers possibly at the
    512-token cap (predictions >= 512 characters, an UPPER bound; bar 5%) / <MEM> rows: a QC=1 read has the
    control's document slots + >= 1 question slot on every row, and MORE question slots than the rate-8 read of the
    same question (rate 2 vs 8); a QC=0 read has exactly the control's slots;
  pairs (scripts/paired_judge.py, run unchanged): rate 2 - control; rate 2 - rate 8 (arm A / arm Q file);
    uncompressed - control on documents (gate 2's known positive, bar >= +10 pt).
Usage: python3 -I scripts/qmem/q2_read.py A2|Q2 [--model_dir expQ/qmem/ft_qc_s42_r2] [--json out.json]
Exit 1 if any present read fails health, else 0. Missing files are listed, not failed.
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
BASE = f"{R}/expQ/base_qwen35_4b/eval"
DOCS, TEXT, MIX = "mm_docqa_pisco_px1003520", "mm_docqa_pisco_px1003520_cml4096", "mm_docqa_pisco_k8_px1003520_cml2048"
# set -> (prefix, data name, control dir)
SETS = {
    "docs": (DOCS, "mm_docqa_1500_1m", CTL),
    "photos": (DOCS, "mm_naturalqa_1500", CTL),
    "text": (TEXT, "text_mrqa_ood_1500", CTL),
    "mixed": (MIX, "slotcheck_docqa_imgtext_500", MIXCTL),
}
UNCOMP = {"docs": f"{BASE}/mm_docqa_base_px1003520_mnt512_mm_docqa_1500_1m.json"}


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
    ap.add_argument("arm", choices=["A2", "Q2"])
    ap.add_argument("--model_dir", default=f"{R}/expQ/qmem/ft_qc_s42_r2")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.arm == "A2":
        ev, r8dir, sets = f"{R}/expQ/qmem/zs_P_s42/eval", f"{R}/expQ/qmem/zs_P_s42/eval", ["docs", "photos", "text"]
        reads = [(s, True) for s in sets]
    else:
        md = a.model_dir if a.model_dir.startswith("/") else f"{R}/{a.model_dir}"
        ev, r8dir = f"{md}/eval", f"{R}/expQ/qmem/ft_qc_s42/eval"
        reads = [(s, True) for s in ("docs", "photos", "text", "mixed")] + [("docs", False), ("text", False)]
    out, bad = [], 0
    for st, qc in reads:
        pre, data, cdir = SETS[st]
        f = f"{ev}/{pre}_{'qc2_' if qc else ''}mnt512_{data}.json"
        twin = f"{cdir}/{pre}_mnt512_{data}.json"
        r8 = f"{r8dir}/{pre}_qc_mnt512_{data}.json" if qc else None
        label = f"{a.arm} {st} QC={int(qc)}"
        if not os.path.exists(f):
            out.append({"read": label, "status": "missing", "file": f})
            continue
        summ, recs = load(f)
        _, ctl = load(twin)
        rate8 = load(r8)[1] if r8 and os.path.exists(r8) else {}
        n = len(recs)
        judged = sum(1 for r in recs.values() if r.get("judge") in (0, 1, 0.0, 1.0))
        long_ = sum(1 for r in recs.values() if len(str(r.get("prediction", ""))) >= 512)
        mem_bad, more_than_r8, qs, qs8, tot, tot_ctl = 0, 0, [], [], 0, 0
        for qid, r in recs.items():
            c = ctl.get(qid)
            if c is None:
                mem_bad += 1
                continue
            extra = int(r["mems_used"]) - int(c["mems_used"])
            tot += int(r["mems_used"])
            tot_ctl += int(c["mems_used"])
            if not qc:
                mem_bad += extra != 0
                continue
            mem_bad += extra < 1
            qs.append(extra)
            if qid in rate8:
                e8 = int(rate8[qid]["mems_used"]) - int(c["mems_used"])
                qs8.append(e8)
                more_than_r8 += extra > e8
        qs.sort()
        qs8.sort()
        flag_ok = bool(summ.get("compress_query")) == qc and (not qc or summ.get("query_compr_rate") == 2)
        row = {"read": label, "n": n, "judged": judged, "unparseable": summ.get("judge_unparseable"),
               "compress_query": summ.get("compress_query"), "query_compr_rate": summ.get("query_compr_rate"),
               "flag_as_launched": flag_ok, "pred_ge512_share": round(long_ / n, 4), "mem_rows_bad": mem_bad,
               "q_slots_median": qs[len(qs) // 2] if qs else 0, "q_slots_mean": round(sum(qs) / len(qs), 2) if qs else 0,
               "q_slots_r8_median": qs8[len(qs8) // 2] if qs8 else None,
               "rows_more_slots_than_r8": f"{more_than_r8}/{len(qs8)}" if qs8 else None,
               "slot_growth_pct": round(100 * (tot / tot_ctl - 1), 3) if tot_ctl else None,
               "judge": round(summ.get("judge", float("nan")), 4)}
        want_n = 500 if st == "mixed" else 1500
        row["health"] = "PASS" if (n == judged == want_n and row["unparseable"] == 0 and flag_ok
                                   and long_ / n <= 0.05 and mem_bad == 0
                                   and (not qs8 or more_than_r8 == len(qs8))) else "FAIL"
        bad += row["health"] == "FAIL"
        row["vs_control"] = pair(f, twin)
        if r8 and os.path.exists(r8):
            row["vs_rate8"] = pair(f, r8)
        if st in UNCOMP and qc:
            row["known_positive_uncomp_vs_control"] = pair(UNCOMP[st], twin)
        out.append(row)
    for row in out:
        print(" ".join(f"{k}={v}" for k, v in row.items()))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
