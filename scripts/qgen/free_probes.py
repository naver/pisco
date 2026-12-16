"""Three probes on existing files (stdlib, seconds).
1. Difficulty probe (generated questions): judge accuracy by answer type (has a digit / words only), compressed vs
   uncompressed, paired on the question.
2. Page rebuilds: number recall by how many numbers the page holds (is it a capacity effect?).
3. Page rebuilds: a reference number missing from the rebuild -- is there a near miss (a rebuilt number of the same
   length that differs by one digit and is not itself in the reference) or is it absent?
  python3 -I scripts/qgen/free_probes.py
"""
import collections, json, random, re
E = "mm_docqa_{}_k1_px1003520_mnt512_qgen_probe_2400.json"
P = {r["query_id"]: r for r in json.load(open("expQ/qgen/ctl_P_s42/eval/" + E.format("pisco")))["records"]}
B = {r["query_id"]: r for r in json.load(open("expQ/base_qwen35_4b/eval/" + E.format("base")))["records"]}


def boot(d, reps=2000):
    rng = random.Random(0); n = len(d)
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps) - 1]


def kind(r):
    a = " ".join(r["answers"]) if isinstance(r["answers"], list) else str(r["answers"])
    return "number in answer" if any(c.isdigit() for c in a) else "words only"


print("== 1. generated questions, by answer type")
print("| Page group | Answer type | n (questions) | Compressed (judge accuracy) | Uncompressed (judge accuracy) | Gap (pt, 95% CI) |\n|---|---|---|---|---|---|")
g = collections.defaultdict(list)
for q, r in P.items():
    if q in B and r.get("judge") is not None and B[q].get("judge") is not None:
        text = "text pages" if r["source"].split("/")[1] in ("pdf_pages", "wiki_screenshots", "new_pages") else r["source"].split("/")[1]
        for k in ((text, kind(r)), ("ALL", kind(r))):
            g[k].append((float(r["judge"]), float(B[q]["judge"])))
for k in sorted(g):
    v = g[k]; d = [a - b for a, b in v]; lo, hi = boot(d)
    print(f"| {k[0]} | {k[1]} | {len(v)} | {sum(a for a, _ in v) / len(v):.3f} | {sum(b for _, b in v) / len(v):.3f} "
          f"| {100 * sum(d) / len(d):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

NUM = re.compile(r"\d+")
F = "expQ/firstshot/recall/"
SETS = [("evaluation gold pages", "expQ/rebuild/recall/ref_docqa.json", F + "p2_docqa.json"),
        ("held-out dense PDF", "expQ/rebuild/recall/ref_heldout.json", F + "p2_heldout.json"),
        ("new page types", F + "ref_newtypes.json", F + "p_newtypes.json")]
rows = []
for name, rf, af in SETS:
    ref = {r["query_id"]: r for r in json.load(open(rf))["records"]}
    ae = {r["query_id"]: r for r in json.load(open(af))["records"]}
    for q, r in ref.items():
        if q not in ae:
            continue
        rn, hn = collections.Counter(NUM.findall(r["text"])), collections.Counter(NUM.findall(ae[q]["text"]))
        tot = sum(rn.values())
        if not tot:
            continue
        hit = sum(min(c, hn[w]) for w, c in rn.items())
        extra = [w for w in hn if w not in rn]                 # rebuilt numbers that the reference does not hold
        miss = near = 0
        for w, c in rn.items():
            if hn[w] >= c or len(w) < 2:
                continue
            miss += 1
            near += any(len(x) == len(w) and sum(a != b for a, b in zip(x, w)) == 1 for x in extra)
        rows.append(dict(set=name, tot=tot, rec=hit / tot, miss=miss, near=near, mems=int(ae[q].get("mems") or 0)))
print("\n== 2. number recall by numbers on the page (control stage 2, all three page sets)")
print("| Numbers on the page | n (pages) | Slots per page (mean) | Number recall (mean per page) |\n|---|---|---|---|")
for lo, hi in ((1, 10), (11, 25), (26, 50), (51, 100), (101, 10 ** 6)):
    v = [x for x in rows if lo <= x["tot"] <= hi]
    if v:
        print(f"| {lo}-{hi if hi < 10 ** 6 else '...'} | {len(v)} | {sum(x['mems'] for x in v) / len(v):.0f} | {sum(x['rec'] for x in v) / len(v):.3f} |")
print("\n== 3. missed numbers of 2+ digits: near miss or absent (control stage 2)")
print("| Page set | Missed numbers | Near miss: a wrong rebuilt number one digit away (%) | Absent (%) |\n|---|---|---|---|")
for name, _, _ in SETS:
    v = [x for x in rows if x["set"] == name]; m, n = sum(x["miss"] for x in v), sum(x["near"] for x in v)
    print(f"| {name} | {m} | {100 * n / m:.1f} | {100 - 100 * n / m:.1f} |")
