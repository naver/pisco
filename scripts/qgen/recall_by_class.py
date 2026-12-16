"""Page rebuild recall split by word class: numbers, name-like words, other words. Stdlib only, reads existing files.

Input: transcription-probe files (scripts/longdoc/mem_recall.py): a reference (the uncompressed model transcribes the
pixels) and rebuilds from the <MEM>s of one or more models, same pages. A word = a run of letters / digits (the
tokenisation of scripts/analyze_mem_recall.py). Class of a word FORM on a page, read on the reference:
  number : holds a digit
  name   : most of its occurrences are capitalised and not first on their line (heuristic: catches proper nouns,
           acronyms and Title Case headings)
  other  : the rest
Recall of a class on a page = share of the reference occurrences of its forms found in the rebuilt text (multiset,
case-insensitive). Printed per source: mean per-page recall per class, and the paired per-page difference
number - other with a bootstrap 95% CI.
  python3 -I scripts/qgen/recall_by_class.py --ref REF.json --ae NAME=FILE.json [NAME=FILE.json ...]
  ... --pair NAME_A,NAME_B   also pairs the two per page: B - A per class, bootstrap 95% CI, sign test.
"""
import argparse, collections, json, math, random, re

TOK = re.compile(r"[0-9A-Za-z]+")


def classes(text):
    cap, tot = collections.Counter(), collections.Counter()
    for line in text.split("\n"):
        for k, w in enumerate(TOK.findall(line)):
            f = w.lower()
            tot[f] += 1
            if k > 0 and w[0].isupper():
                cap[f] += 1
    out = {}
    for f, n in tot.items():
        out[f] = "number" if any(c.isdigit() for c in f) else ("name" if cap[f] * 2 > n else "other")
    return tot, out


def boot(d, reps=2000, seed=0):
    rng = random.Random(seed); n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(.025 * reps)], ms[int(.975 * reps) - 1]


def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--ae", nargs="+", required=True)
    ap.add_argument("--pair", default=None, help="NAME_A,NAME_B: also print the paired per-page difference B - A per class")
    a = ap.parse_args()
    ref = {r["query_id"]: r for r in json.load(open(a.ref))["records"]}
    per, srcof = {}, {}
    print("| Model | Source | n (pages) | Number words per page (mean) | Number recall | Name recall | Other-word recall "
          "| Number - other (pt, 95% CI) |\n|---|---|---|---|---|---|---|---|")
    for spec in a.ae:
        name, path = spec.split("=", 1)
        ae = {r["query_id"]: r for r in json.load(open(path))["records"]}
        per[name] = {}
        rows = collections.defaultdict(list)
        for qid, r in ref.items():
            if qid not in ae:
                continue
            tot, cls = classes(r["text"])
            hyp = collections.Counter(w.lower() for w in TOK.findall(ae[qid]["text"]))
            hit, n = collections.Counter(), collections.Counter()
            for f, c in tot.items():
                n[cls[f]] += c; hit[cls[f]] += min(c, hyp[f])
            rec = {k: (hit[k] / n[k] if n[k] else None) for k in ("number", "name", "other")}
            rec["n_num"] = n["number"]
            per[name][qid] = rec; srcof[qid] = r.get("source")
            for g in (r.get("source"), "ALL"):
                rows[g].append(rec)
        for g in sorted(rows, key=lambda s: (s == "ALL", s)):
            R = rows[g]
            m = lambda k: (lambda v: sum(v) / len(v) if v else float("nan"))([x[k] for x in R if x[k] is not None])  # noqa: E731
            d = [x["number"] - x["other"] for x in R if x["number"] is not None and x["other"] is not None]
            lo, hi = boot(d) if d else (float("nan"),) * 2
            print(f"| {name} | {g} | {len(R)} | {sum(x['n_num'] for x in R) / len(R):.0f} | {m('number'):.3f} | {m('name'):.3f} "
                  f"| {m('other'):.3f} | {100 * sum(d) / max(1, len(d)):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (n {len(d)}) |")

    if a.pair:
        na, nb = a.pair.split(",")
        A, B = per[na], per[nb]
        groups = collections.defaultdict(list)
        for q in sorted(set(A) & set(B)):
            for g in (srcof.get(q), "ALL"):
                groups[g].append(q)
        print(f"\n| Word class | Source | n (pages) | {na} recall | {nb} recall | {nb} - {na} (pt, 95% CI) "
              "| pages up/down | sign test p |\n|---|---|---|---|---|---|---|---|")
        for cls in ("number", "name", "other"):
            for g in sorted(groups, key=lambda s: (s == "ALL", s)):
                d = [(A[q][cls], B[q][cls]) for q in groups[g] if A[q][cls] is not None and B[q][cls] is not None]
                if not d:
                    continue
                diffs = [y - x for x, y in d]
                lo, hi = boot(diffs)
                up = sum(1 for v in diffs if v > 0); dn = sum(1 for v in diffs if v < 0)
                print(f"| {cls} | {g} | {len(d)} | {sum(x for x, _ in d) / len(d):.3f} | {sum(y for _, y in d) / len(d):.3f} "
                      f"| {100 * sum(diffs) / len(diffs):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {up}/{dn} "
                      f"| {sign_p(up, dn):.3g} |")


if __name__ == "__main__":
    main()
