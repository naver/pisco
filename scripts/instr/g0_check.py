"""Campaign instr, feasibility gate G0 (campaign_instr/CAMPAIGN.md "Decision gates"). Stdlib only (small JSON).

  python3 -I scripts/instr/g0_check.py --qd <eval_mm_4b.sh QD=1 file> --rowq <eval_instr rowq file> \
      --none <count none> --instr <count I1> --x20 <count I1x20> [--recorded <pre-merge QD=1 file>] [--out <json>]
(a) the wrapper is the eval: rowq predictions == QD=1 predictions on every row (also <MEM>s used, prompt tokens).
(b) only the compressor side moves: the decoder prompt with I1 equals the none prompt once each <MEM> run is
    collapsed, on every row; the <MEM> consistency check passes on every row of every file.
(c) the instruction reaches the compressor: <MEM>s per image page, I1 vs none and I1x20 vs none; I1x20 >= +10%.
(d) reported: how many QD=1 answers match the recorded pre-merge file on the same query_ids.
Exit 0 = PASS, 3 = (a) or (b) FAIL (the campaign stops), 5 = (c) FAIL (a bug: fix, re-run), 2 = bad input.
"""
import argparse
import json
import sys


def load(p):
    d = json.load(open(p))
    return {r["query_id"]: r for r in d["records"]}, d.get("summary", {})


def img_mems(recs):
    return [n for r in recs.values() for n, im in zip(r["mems_per_doc"], r["is_image"]) if im]


def txt_mems(recs):
    return [n for r in recs.values() for n, im in zip(r["mems_per_doc"], r["is_image"]) if not im]


def growth(a, b):
    return (sum(a) / sum(b) - 1.0) if b and sum(b) else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("qd", "rowq", "none", "instr", "x20"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--recorded", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min_x20_growth", type=float, default=0.10)
    a = ap.parse_args()
    qd, _ = load(a.qd)
    rq, srq = load(a.rowq)
    no, sno = load(a.none)
    i1, si1 = load(a.instr)
    x20, sx = load(a.x20)
    ids = list(qd)
    if not ids or any(set(f) != set(ids) for f in (rq, no, i1, x20)):
        print(f"G0: row sets differ: qd {len(qd)} rowq {len(rq)} none {len(no)} instr {len(i1)} x20 {len(x20)}")
        sys.exit(2)
    n = len(ids)
    # (a)
    same_pred = sum(qd[q]["prediction"] == rq[q]["prediction"] for q in ids)
    same_mems = sum(qd[q].get("mems_used") == rq[q].get("mems_used") for q in ids)
    same_tok = sum(qd[q].get("decoder_prompt_tokens") == rq[q].get("decoder_prompt_tokens") for q in ids)
    a_ok = same_pred == n and same_mems == n and same_tok == n
    # (b)
    same_prompt = sum(no[q]["prompt_nomem_md5"] == i1[q]["prompt_nomem_md5"] for q in ids)
    same_prompt_x20 = sum(no[q]["prompt_nomem_md5"] == x20[q]["prompt_nomem_md5"] for q in ids)
    consistent = {k: sum(bool(f[q]["n_mems_consistent"]) for q in ids) for k, f in
                  (("rowq", rq), ("none", no), ("instr", i1), ("x20", x20))}
    b_ok = same_prompt == n and same_prompt_x20 == n and all(v == n for v in consistent.values())
    # (c) on image pages (documents are page images); text chunks reported when present
    g_i1, g_x20, g_rq = (growth(img_mems(f), img_mems(no)) for f in (i1, x20, rq))
    n_pages = len(img_mems(no))
    # every page must grow under x20, and I1's growth must equal its own prefix tokens' slots (no other change)
    pages_grown_x20 = sum(1 for q in ids for m0, m1, im in zip(no[q]["mems_per_doc"], x20[q]["mems_per_doc"], no[q]["is_image"])
                          if im and m1 > m0)
    c_ok = g_x20 is not None and g_x20 >= a.min_x20_growth
    # (d)
    d = None
    if a.recorded:
        rec, _ = load(a.recorded)
        common = [q for q in ids if q in rec]
        d = {"rows": len(common), "same_prediction": sum(qd[q]["prediction"] == rec[q]["prediction"] for q in common),
             "same_mems_used": sum(qd[q].get("mems_used") == rec[q].get("mems_used") for q in common)}
    res = {
        "rows": n,
        "a": {"same_prediction": same_pred, "same_mems_used": same_mems, "same_prompt_tokens": same_tok,
              "verdict": "PASS" if a_ok else "FAIL",
              "differ": [{"query_id": q, "qd": qd[q]["prediction"], "rowq": rq[q]["prediction"]}
                         for q in ids if qd[q]["prediction"] != rq[q]["prediction"]][:20]},
        "b": {"same_prompt_without_mem_runs_I1": same_prompt, "same_prompt_without_mem_runs_x20": same_prompt_x20,
              "n_mems_consistent": consistent, "verdict": "PASS" if b_ok else "FAIL"},
        "c": {"image_pages": n_pages, "mems_per_image_page_none": sum(img_mems(no)) / max(1, n_pages),
              "growth_instr": g_i1, "growth_x20": g_x20, "growth_rowq": g_rq,
              "pages_grown_x20": pages_grown_x20, "text_chunks": len(txt_mems(no)),
              "growth_text_instr": growth(txt_mems(i1), txt_mems(no)), "growth_text_x20": growth(txt_mems(x20), txt_mems(no)),
              "instruction": si1.get("instruction"), "instruction_md5": si1.get("instruction_md5"),
              "instruction_tokens": si1.get("instruction_tokens"), "x20_tokens": sx.get("instruction_tokens"),
              "bar_x20": a.min_x20_growth, "verdict": "PASS" if c_ok else "FAIL"},
        "d": d,
        "files": {"qd": a.qd, "rowq": a.rowq, "none": a.none, "instr": a.instr, "x20": a.x20, "recorded": a.recorded},
        "code_md5": srq.get("code_md5"),
    }
    verdict = "PASS" if (a_ok and b_ok and c_ok) else "FAIL"
    res["verdict"] = verdict

    def pct(x):
        return "n/a" if x is None else f"{100 * x:+.2f}%"
    print(f"RESULT g0 verdict={verdict} rows={n} a_same_pred={same_pred}/{n} a_same_mems={same_mems}/{n} "
          f"a_same_tok={same_tok}/{n} b_same_prompt={same_prompt}/{n} b_same_prompt_x20={same_prompt_x20}/{n} "
          f"b_consistent={min(consistent.values())}/{n} c_pages={n_pages} c_mems_page_none={res['c']['mems_per_image_page_none']:.1f} "
          f"c_growth_I1={pct(g_i1)} c_growth_x20={pct(g_x20)} c_growth_rowq={pct(g_rq)} c_pages_grown_x20={pages_grown_x20}/{n_pages}"
          + (f" d_same_pred_recorded={d['same_prediction']}/{d['rows']}" if d else ""))
    for x in res["a"]["differ"][:5]:
        print(f"  (a) differs {x['query_id']}: qd {x['qd']!r} | rowq {x['rowq']!r}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if verdict == "PASS" else (3 if not (a_ok and b_ok) else 5))


if __name__ == "__main__":
    main()
