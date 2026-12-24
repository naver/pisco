"""Campaign textarm, hand-off a1438e: does the larger text set CONTAIN the rows of the smaller one? CPU (SLURM).

Arm W must differ from its baseline (arm T-full) in ONE way: 4,000 text rows -> 12,000. Both sets are one draw of
scripts/firstshot/build_text_ft.py at --seed 0, so every query_id of the 4,000 should be in the 12,000. If not, the
row identity is a second difference (campaign_textarm/CAMPAIGN.md, line 31).

Prints, for --old against each --new:
  - the share of the old query_ids present in the new set, in all and per source (the hand-off's number);
  - for the shared ids, the share whose question and whose documents are the same text (same id, other content would
    also be a second difference), and the share whose label is the same (reported only: a teacher set has other labels);
  - rows per source in both sets, and duplicate ids.
Exit 0 when every old id is present with the same question and documents; 4 below 100% of the ids; 5 when the ids are
all there but a question or a document list differs. Writes --out (JSON) when given.

  expmon launch --exp textarm --stage G0c scripts/textarm/cpu.sbatch scripts/textarm/contain_check.py \
      --old data/firstshot_text_ft_4k_teacher --new data/textarm_text_ft_12k,data/textarm_text_ft_12k_teacher \
      --out expQ/textarm/gate0/contain.json
"""
import argparse, collections, json, re, sys

NORM = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t or "").lower()).strip()


def load(path):
    import datasets
    d = datasets.load_from_disk(path)
    d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    cols = [c for c in ("query_id", "source", "query", "docs", "mistral_label") if c in d.column_names]
    rows = d.select_columns(cols).to_list()
    print(f"[contain] {path}: {len(rows)} rows, columns kept {cols} of {d.column_names}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True, help="comma-separated")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    old = load(a.old)
    assert old and "query_id" in old[0], "the old set has no query_id column"
    o = {str(r["query_id"]): r for r in old}
    dup_old = len(old) - len(o)
    src_old = collections.Counter(r.get("source") for r in old)
    res, rc = {"old": a.old, "old_rows": len(old), "old_duplicate_ids": dup_old, "old_by_source": dict(src_old), "new": {}}, 0
    for path in [p for p in a.new.split(",") if p]:
        new = load(path)
        n = {str(r["query_id"]): r for r in new}
        present = [q for q in o if q in n]
        miss_src = collections.Counter(o[q].get("source") for q in o if q not in n)
        per = {s: {"old": src_old[s], "present": sum(1 for q in present if o[q].get("source") == s),
                   "new_rows": sum(1 for r in new if r.get("source") == s)} for s in sorted(src_old, key=str)}
        same_q = sum(o[q].get("query") == n[q].get("query") for q in present)
        same_d = sum(list(o[q].get("docs") or []) == list(n[q].get("docs") or []) for q in present)
        same_l = sum(o[q].get("mistral_label") == n[q].get("mistral_label") for q in present)
        diff_l = [q for q in present if o[q].get("mistral_label") != n[q].get("mistral_label")]
        same_ln = len(present) - sum(NORM(o[q].get("mistral_label")) != NORM(n[q].get("mistral_label")) for q in diff_l)
        k = max(len(present), 1)
        r = {"new_rows": len(new), "new_duplicate_ids": len(new) - len(n), "new_by_source": dict(collections.Counter(x.get("source") for x in new)),
             "old_ids_present": len(present), "share_present": round(len(present) / len(o), 5), "missing_by_source": dict(miss_src),
             "per_source": per, "same_question": same_q, "same_documents": same_d, "same_label": same_l,
             "share_same_question": round(same_q / k, 5), "share_same_documents": round(same_d / k, 5),
             "share_same_label": round(same_l / k, 5), "same_label_ignoring_case_and_punctuation": same_ln,
             "other_label_by_source": dict(collections.Counter(o[q].get("source") for q in diff_l)),
             "other_label_examples": [{"query_id": q, "query": o[q].get("query"), "old": o[q].get("mistral_label"),
                                       "new": n[q].get("mistral_label")} for q in diff_l[:25]],
             "missing_examples": [q for q in o if q not in n][:10],
             "other_documents_examples": [q for q in present if list(o[q].get("docs") or []) != list(n[q].get("docs") or [])][:10]}
        res["new"][path] = r
        print(f"[contain] {a.old} in {path}: {len(present)} of {len(o)} ids present = {100 * r['share_present']:.2f}%; "
              f"missing by source {dict(miss_src)}", flush=True)
        for s, v in per.items():
            print(f"[contain]   {str(s):28s} old {v['old']:5d}  present {v['present']:5d}  rows of this source in the new set {v['new_rows']:6d}", flush=True)
        print(f"[contain]   shared ids: same question {same_q}/{len(present)}, same documents {same_d}/{len(present)}, "
              f"same label {same_l}/{len(present)}, {same_ln} ignoring case and punctuation (label: reported only); "
              f"duplicate ids old {dup_old}, new {r['new_duplicate_ids']}", flush=True)
        for e in r["other_label_examples"][:6]:
            print(f"[contain]   other label {e['query_id']}: old {str(e['old'])[:90]!r} | new {str(e['new'])[:90]!r}", flush=True)
        code = 4 if len(present) < len(o) else (5 if (same_q < len(present) or same_d < len(present)) else 0)
        r["verdict"] = {0: "CONTAINED", 4: "IDS MISSING", 5: "SAME IDS, OTHER CONTENT"}[code]
        print(f"RESULT new={path.rstrip('/').split('/')[-1]} old_rows={len(o)} present={len(present)} share_present={r['share_present']} "
              f"same_question={r['share_same_question']} same_documents={r['share_same_documents']} same_label={r['share_same_label']} "
              f"verdict={r['verdict'].replace(' ', '_')}", flush=True)
        rc = max(rc, code)
    if a.out:
        import os
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"[contain] wrote {a.out}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
