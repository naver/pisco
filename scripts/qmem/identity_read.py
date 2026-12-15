"""Campaign qmem, the identity cell of the law's md5 rule (campaign_qmem/CAMPAIGN.md, "One exception, earned by a
check"): the seed-42 control read on the NEW code (after commit 251acd8, question plain) must give the same predictions
as longread's control file read on the old code, on the same query_ids. PASS = every row of the new file identical
(100/100) in prediction, <MEM> count and decoder prompt token count; then cells on either side of 251acd8 pair. Stdlib only (small JSON): fine on the login node.

  python3 scripts/qmem/identity_read.py <new _lim100 file> <control file> [--out <json>]
Exit 0 = PASS, 3 = FAIL (a prediction differs), 2 = bad input.
"""
import argparse, json, sys


def load(p):
    d = json.load(open(p))
    return {r["query_id"]: r for r in d["records"]}, d.get("summary", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("control")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    new, sn = load(a.new)
    ctl, sc = load(a.control)
    missing = [q for q in new if q not in ctl]
    if not new or missing:
        print(f"identity: {len(new)} new rows, {len(missing)} not in the control file")
        sys.exit(2)
    diff = [q for q in new if new[q]["prediction"] != ctl[q]["prediction"]]
    mems = [q for q in new if new[q].get("mems_used") != ctl[q].get("mems_used")]
    toks = [q for q in new if new[q].get("decoder_prompt_tokens") != ctl[q].get("decoder_prompt_tokens")]
    for k in ("query_dependent", "image_max_pixels", "topk_docs", "max_new_tokens"):
        if str(sn.get(k)) != str(sc.get(k)):
            print(f"identity: summary field {k} differs: new {sn.get(k)} control {sc.get(k)}")
    ok = not diff and not mems and not toks   # code review 2026-12-15: the inputs must match too
    res = {"new": a.new, "control": a.control, "rows": len(new), "same_prediction": len(new) - len(diff),
           "same_mems_used": len(new) - len(mems), "same_prompt_tokens": len(new) - len(toks),
           "differ": [{"query_id": q, "new": new[q]["prediction"], "control": ctl[q]["prediction"]} for q in diff[:20]],
           "verdict": "PASS" if ok else "FAIL"}
    print(f"RESULT identity verdict={res['verdict']} same_pred={res['same_prediction']}/{len(new)} "
          f"same_mems={res['same_mems_used']}/{len(new)} same_prompt_tokens={res['same_prompt_tokens']}/{len(new)}")
    for d in res["differ"][:5]:
        print(f"  differs {d['query_id']}: new {d['new']!r} | control {d['control']!r}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
