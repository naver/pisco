#!/usr/bin/env python3
"""Round 2 per-read health (CAMPAIGN.md "Health per arm", eval half), stdlib only, small JSON.

For every Round 2 read file that exists, checks against its reference twin, row for row by query_id:
  n judged / judge_unparseable / compress_query flag as launched;
  answers possibly at the 512-token cap: predictions of >= 512 characters (a token is >= 1 character, so a
    shorter prediction cannot be 512 tokens; an UPPER bound on the at-cap share; bar 5%);
  <MEM> totals: a QC=0 read has exactly the control's document slots on every row (same documents);
    a QC=1 read has the control's document slots + its question's slots, and those question slots equal the
    ones arm Q's own QC=1 file gives the same question (the donor row's question for a swapped set).
Usage: python3 -I scripts/qmem/round2_health.py [--json out.json]
"""
import argparse
import json
import os
import sys

R = "/beegfs/scratch/user/hdejean/pisco"
CTL = f"{R}/expQ/longread/ctl_P_s42/eval"
AQ = f"{R}/expQ/qmem/ft_qc_s42/eval"
ZS = f"{R}/expQ/qmem/zs_P_s42/eval"
DOCS, TEXT = "mm_docqa_pisco_px1003520", "mm_docqa_pisco_px1003520_cml4096"
REF = {  # set -> (control plain file, arm Q QC=1 file) on the original questions
    "docs": (f"{CTL}/{DOCS}_mnt512_mm_docqa_1500_1m.json", f"{AQ}/{DOCS}_qc_mnt512_mm_docqa_1500_1m.json"),
    "text": (f"{CTL}/{TEXT}_mnt512_text_mrqa_ood_1500.json", f"{AQ}/{TEXT}_qc_mnt512_text_mrqa_ood_1500.json"),
}
# (label, file, set, qc, question source: own | swap | None)
READS = [
    ("D1 arm Q swapped docs", f"{AQ}/{DOCS}_qc_mnt512_qmem_swapq_docs.json", "docs", True, "swap"),
    ("D1 control swapped docs", f"{ZS}/{DOCS}_mnt512_qmem_swapq_docs.json", "docs", False, None),
    ("D2 control rebuilt r8 docs", f"{ZS}/{DOCS}_mnt512_qmem_reconq8_docs.json", "docs", False, None),
    ("D2 control rebuilt r32 docs", f"{ZS}/{DOCS}_mnt512_qmem_reconq32_docs.json", "docs", False, None),
    ("curve arm Q step 400 docs", f"{AQ}/{DOCS}_qc_mnt512_checkpoint-400_mm_docqa_1500_1m.json", "docs", True, "own"),
    ("D1 arm Q swapped text", f"{AQ}/{TEXT}_qc_mnt512_qmem_swapq_text.json", "text", True, "swap"),
    ("D1 control swapped text", f"{ZS}/{TEXT}_mnt512_qmem_swapq_text.json", "text", False, None),
    ("D2 control rebuilt r8 text", f"{ZS}/{TEXT}_mnt512_qmem_reconq8_text.json", "text", False, None),
    ("D2 control rebuilt r32 text", f"{ZS}/{TEXT}_mnt512_qmem_reconq32_text.json", "text", False, None),
]


def load(path):
    d = json.load(open(path))
    return d["summary"], {r["query_id"]: r for r in d["records"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    perm = json.load(open(f"{R}/expQ/qmem/round2/swap_perm.json"))
    refs = {s: (load(c)[1], load(q)[1]) for s, (c, q) in REF.items()}
    out, bad = [], 0
    for label, path, st, qc, qsrc in READS:
        if not os.path.exists(path):
            out.append({"read": label, "status": "missing"})
            continue
        summ, recs = load(path)
        ctl, armq = refs[st]
        n = len(recs)
        judged = sum(1 for r in recs.values() if r.get("judge") in (0, 1, 0.0, 1.0))
        long_ = sum(1 for r in recs.values() if len(str(r.get("prediction", ""))) >= 512)
        maxc = max(len(str(r.get("prediction", ""))) for r in recs.values())
        mem_ok, mem_bad, qslots = 0, 0, []
        for qid, r in recs.items():
            c = ctl.get(qid)
            if c is None:
                mem_bad += 1
                continue
            extra = int(r["mems_used"]) - int(c["mems_used"])
            if not qc:
                ok = extra == 0
            else:
                donor = perm[st][qid] if qsrc == "swap" else qid
                want = int(armq[donor]["mems_used"]) - int(ctl[donor]["mems_used"])
                ok = extra == want and extra >= 1
                qslots.append(extra)
            mem_ok += ok
            mem_bad += not ok
        qslots.sort()
        row = {
            "read": label, "n": n, "judged": judged, "unparseable": summ.get("judge_unparseable"),
            "compress_query": summ.get("compress_query"), "flag_as_launched": bool(summ.get("compress_query")) == qc,
            "pred_ge512_chars": long_, "pred_ge512_share": round(long_ / n, 4), "max_pred_chars": maxc,
            "mem_rows_ok": mem_ok, "mem_rows_bad": mem_bad,
            "q_slots_median": qslots[len(qslots) // 2] if qslots else 0,
            "judge": round(summ.get("judge", float("nan")), 4),
        }
        row["health"] = "PASS" if (n == judged == 1500 and row["unparseable"] == 0 and row["flag_as_launched"]
                                   and long_ / n <= 0.05 and mem_bad == 0) else "FAIL"
        bad += row["health"] == "FAIL"
        out.append(row)
    for row in out:
        print(" ".join(f"{k}={v}" for k, v in row.items()))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
