"""Campaign qmem, round 2 readout (campaign_qmem/CAMPAIGN.md "Round 2"): every probe's number from the result files,
paired per query_id, judge accuracy (Qwen3-8B rubric, cap 512). Stdlib only (small JSON: safe on the login node).
Missing files are reported as missing, never guessed.
  D1  swapped question: drop = swapped - true, per model; arm Q drop - control drop (difference of differences).
  D2  control reading the question rebuilt from rate-8 / rate-32 slots (start model) - control on the true question;
      graded known positive: the rate-32 text must drop (CI below 0); rows split by exact copy vs altered.
  D3  readback at rate 8 by start / arm Q / control (from round2_build.json).
  D4  attention summary (from d4/d4.json).
  D5  arm Q (question as slots) - control by source, answer type, question slots, gold-page position (descriptive).
  curve  arm Q documents at step 100 / 400 / 437 (final) - control (does more of the same training still help?).
  python3 scripts/qmem/round2_report.py --build expQ/qmem/round2_<build job> [--d4 expQ/qmem/round2_<read job>/d4]
         [--json out.json]
"""
import argparse, json, math, os, random, re
from collections import defaultdict

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CTL = f"{R}/expQ/longread/ctl_P_s42/eval"          # control, true question (read, never launched here)
QE = f"{R}/expQ/qmem/ft_qc_s42/eval"               # arm Q
ZE = f"{R}/expQ/qmem/zs_P_s42/eval"                # control model (symlink) read by this campaign
F = {
    ("ctrl", "true", "docs"): f"{CTL}/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json",
    ("ctrl", "true", "text"): f"{CTL}/mm_docqa_pisco_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json",
    ("armq", "true", "docs"): f"{QE}/mm_docqa_pisco_px1003520_qc_mnt512_mm_docqa_1500_1m.json",
    ("armq", "true", "text"): f"{QE}/mm_docqa_pisco_px1003520_cml4096_qc_mnt512_text_mrqa_ood_1500.json",
    ("armq_plain", "true", "docs"): f"{QE}/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json",
    ("armq", "swap", "docs"): f"{QE}/mm_docqa_pisco_px1003520_qc_mnt512_qmem_swapq_docs.json",
    ("armq", "swap", "text"): f"{QE}/mm_docqa_pisco_px1003520_cml4096_qc_mnt512_qmem_swapq_text.json",
    ("ctrl", "swap", "docs"): f"{ZE}/mm_docqa_pisco_px1003520_mnt512_qmem_swapq_docs.json",
    ("ctrl", "swap", "text"): f"{ZE}/mm_docqa_pisco_px1003520_cml4096_mnt512_qmem_swapq_text.json",
    ("ctrl", "recon8", "docs"): f"{ZE}/mm_docqa_pisco_px1003520_mnt512_qmem_reconq8_docs.json",
    ("ctrl", "recon8", "text"): f"{ZE}/mm_docqa_pisco_px1003520_cml4096_mnt512_qmem_reconq8_text.json",
    ("ctrl", "recon32", "docs"): f"{ZE}/mm_docqa_pisco_px1003520_mnt512_qmem_reconq32_docs.json",
    ("ctrl", "recon32", "text"): f"{ZE}/mm_docqa_pisco_px1003520_cml4096_mnt512_qmem_reconq32_text.json",
    ("armq", "step100", "docs"): f"{R}/expQ/qmem/ft_qc_s42_step100/eval/"
                                 "mm_docqa_pisco_px1003520_qc_mnt512_checkpoint-100_mm_docqa_1500_1m.json",
    ("armq", "step400", "docs"): f"{QE}/mm_docqa_pisco_px1003520_qc_mnt512_checkpoint-400_mm_docqa_1500_1m.json",
}


def load(key):
    p = F[key]
    if not os.path.exists(p):
        return None
    return {r["query_id"]: r for r in json.load(open(p))["records"]}


def ci(d, boot=2000, seed=0):
    rng, n = random.Random(seed), len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return ms[int(0.025 * boot)], ms[int(0.975 * boot) - 1]


def mcn(a, b):
    x = sum(1 for u, v in zip(a, b) if u == 1 and v == 0); y = sum(1 for u, v in zip(a, b) if v == 1 and u == 0)
    n, k = x + y, min(x, y)
    return x, y, (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0)


def paired(a, b, keys=None):
    """A - B on the shared query_ids (judge 0/1). Returns dict or None."""
    if a is None or b is None:
        return None
    ks = [k for k in (keys if keys is not None else a) if k in a and k in b
          and a[k].get("judge") is not None and b[k].get("judge") is not None]
    if not ks:
        return None
    x, y = [float(a[k]["judge"]) for k in ks], [float(b[k]["judge"]) for k in ks]
    d = [u - v for u, v in zip(x, y)]
    lo, hi = ci(d)
    o1, o2, p = mcn(x, y)
    return {"n": len(ks), "a": round(sum(x) / len(ks), 3), "b": round(sum(y) / len(ks), 3),
            "diff": round(sum(d) / len(ks), 3), "lo": round(lo, 3), "hi": round(hi, 3), "a_only": o1, "b_only": o2,
            "p": round(p, 4)}


def did(a1, a0, b1, b0):
    """(a1 - a0) - (b1 - b0) per question: does A's drop differ from B's?"""
    if None in (a1, a0, b1, b0):
        return None
    ks = [k for k in a1 if all(k in m and m[k].get("judge") is not None for m in (a1, a0, b1, b0))]
    d = [(a1[k]["judge"] - a0[k]["judge"]) - (b1[k]["judge"] - b0[k]["judge"]) for k in ks]
    lo, hi = ci(d)
    return {"n": len(ks), "diff": round(sum(d) / len(ks), 3), "lo": round(lo, 3), "hi": round(hi, 3)}


def fmt(r):
    if r is None:
        return "missing"
    s = f"{r['diff'] * 100:+.1f} pt [{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}] n {r['n']}"
    if "a" in r:
        s = f"{r['a']:.3f} vs {r['b']:.3f} = " + s + f" ({r['a_only']}/{r['b_only']}, p {r['p']})"
    return s


def ans_type(r):
    a = [str(x).strip().lower() for x in r.get("answers") or []]
    if any(x in ("yes", "no") for x in a):
        return "yes/no"
    if any(re.search(r"\d", x) for x in a):
        return "number"
    return "words"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None, help="expQ/qmem/round2_<job> of the build cell")
    ap.add_argument("--d4", default=None, help="dir holding d4.json")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    M = {k: load(k) for k in F}
    out, lines = {}, []
    for k, p in F.items():
        if M[k] is None:
            lines.append(f"missing: {'/'.join(k)} ({os.path.relpath(p, R)})")

    lines.append("## D1 - swapped question (another row's question, same source, answers unchanged)")
    for s in ("docs", "text"):
        for m in ("ctrl", "armq"):
            out[f"d1_{m}_{s}"] = r = paired(M[(m, "swap", s)], M[(m, "true", s)])
            lines.append(f"  {s} {m}: swapped - true = {fmt(r)}")
        out[f"d1_did_{s}"] = r = did(M[("armq", "swap", s)], M[("armq", "true", s)], M[("ctrl", "swap", s)],
                                     M[("ctrl", "true", s)])
        lines.append(f"  {s} arm Q drop - control drop = {fmt(r)}")
    kp = out.get("d1_ctrl_docs")
    lines.append(f"  known positive (control drops >= 20 pt on documents): "
                 f"{'missing' if kp is None else ('PASS' if kp['diff'] <= -0.20 else 'FAIL')}")

    lines.append("## D2 - control reading the question rebuilt from slots (start model, AE readback)")
    exact = defaultdict(dict)
    if a.build and os.path.exists(f"{a.build}/round2_build.json"):
        for rec in json.load(open(f"{a.build}/round2_build.json"))["records"]:
            if rec.get("phase") == "recon":
                for rr in ("r8", "r32"):
                    if rr in rec:
                        exact[(rec["set"], rr)][rec["query_id"]] = rec[rr]["exact"]
    for s in ("docs", "text"):
        for rr in ("recon8", "recon32"):
            out[f"d2_{rr}_{s}"] = r = paired(M[("ctrl", rr, s)], M[("ctrl", "true", s)])
            lines.append(f"  {s} {rr}: control(rebuilt) - control(true) = {fmt(r)}")
            ex = exact.get((s, rr.replace("recon", "r")), {})
            if ex and M[("ctrl", rr, s)] is not None:
                for flag, name in ((1.0, "exact copy"), (0.0, "altered")):
                    ks = [k for k, v in ex.items() if v == flag]
                    r2 = paired(M[("ctrl", rr, s)], M[("ctrl", "true", s)], ks)
                    out[f"d2_{rr}_{s}_{name.replace(' ', '_')}"] = r2
                    lines.append(f"      {name} ({len(ks)} rows, {len(ks) / max(1, len(ex)):.1%}): {fmt(r2)}")
        out[f"d2_armq_{s}"] = r = paired(M[("armq", "true", s)], M[("ctrl", "true", s)])
        lines.append(f"  {s} reference: arm Q (question as slots) - control = {fmt(r)}")
    g = out.get("d2_recon32_docs")
    lines.append(f"  graded known positive (rate-32 rebuilt question drops, CI below 0, documents): "
                 f"{'missing' if g is None else ('PASS' if g['hi'] < 0 else 'FAIL')}")

    lines.append("## D3 - readback of the question from rate-8 slots (word recall / exact; plain repeat = health)")
    if a.build and os.path.exists(f"{a.build}/round2_build.json"):
        d3 = json.load(open(f"{a.build}/round2_build.json")).get("d3", {})
        out["d3"] = d3
        for m, sets in d3.items():
            for s, v in sets.items():
                lines.append(f"  {m} {s}: n {v['n']} word recall {v['word_recall']} exact {v['exact']} "
                             f"plain repeat {v['plain_exact']}{'' if (v['plain_exact'] or 0) >= .95 else '  (health MISSED)'}")
    else:
        lines.append("  missing (round2_build.json)")

    lines.append("## D4 - attention of the answer-start position on the gold page")
    if a.d4 and os.path.exists(f"{a.d4}/d4.json"):
        d4 = json.load(open(f"{a.d4}/d4.json"))["summary"]
        out["d4"] = d4
        lines.append("  " + " ".join(f"{k}={v}" for k, v in d4.items()))
    else:
        lines.append("  missing (d4.json)")

    lines.append("## Learning curve - arm Q documents (question as slots) - control")
    for st in ("step100", "step400"):
        out[f"curve_{st}"] = r = paired(M[("armq", st, "docs")], M[("ctrl", "true", "docs")])
        lines.append(f"  {st}: {fmt(r)}")
    out["curve_final"] = r = paired(M[("armq", "true", "docs")], M[("ctrl", "true", "docs")])
    lines.append(f"  final (step 437): {fmt(r)}")
    r = paired(M[("armq", "true", "docs")], M[("armq", "step400", "docs")])
    out["curve_final_vs_400"] = r
    lines.append(f"  final - step 400 (arm Q vs itself): {fmt(r)}")

    lines.append("## D5 - where the loss sits (arm Q question-as-slots - control; descriptive, decides nothing)")
    gold = {}
    if a.build and os.path.exists(f"{a.build}/gold_positions.json"):
        gold = json.load(open(f"{a.build}/gold_positions.json"))
    for s, gs in (("docs", "docs"), ("text", "text")):
        A, B = M[("armq", "true", s)], M[("ctrl", "true", s)]
        if A is None or B is None:
            lines.append(f"  {s}: missing"); continue
        cuts = defaultdict(lambda: defaultdict(list))
        for k in A:
            if k not in B:
                continue
            cuts["source"][A[k].get("source")].append(k)
            cuts["answer type"][ans_type(B[k])].append(k)
            qs = (A[k].get("mems_used") or 0) - (B[k].get("mems_used") or 0)
            cuts["question slots"][str(qs) if qs < 4 else "4+"].append(k)
            gp = gold.get(gs, {}).get(str(k))
            if gp:
                cuts["first gold page"][str(min(gp))].append(k)
        for cut, buckets in cuts.items():
            for b, ks in sorted(buckets.items()):
                r = paired(A, B, ks)
                out[f"d5_{s}_{cut}_{b}"] = r
                lines.append(f"  {s} | {cut} = {b}: {fmt(r)}")
    print("\n".join(lines))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
