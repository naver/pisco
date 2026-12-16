"""Chart tables: agreement between two writers on the same charts (stdlib). A = the training targets (Qwen3.5-4B),
B = a second, larger model (Qwen3.5-9B) with the same prompt. A value both models write is very likely right; a
disagreement means at least one is wrong, so 1 - agreement bounds A's error rate from above.
Rows are matched by their first cell (lower-cased, alphanumerics); numbers are compared as digit strings without
thousands separators, signs of unit or spaces.
  python3 -I scripts/qgen/compare_tables.py --a data/qgen/targets/charts_table.jsonl --b data/qgen/table_check/charts_table_9b.jsonl
"""
import argparse, collections, json, re

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def table(text):
    rows = collections.OrderedDict()
    lines = [x for x in text.splitlines() if x.strip().startswith("|") and not re.match(r"^\s*\|[\s:|-]+\|\s*$", x)]
    for x in lines[1:]:
        cells = [c.strip() for c in x.strip().strip("|").split("|")]
        key = re.sub(r"[^0-9a-z]+", "", cells[0].lower())
        vals = [NUM.findall(re.sub(r"(?<=\d)[,  ](?=\d{3}(?!\d))", "", c.replace("\\%", "%"))) for c in cells[1:]]
        rows.setdefault(key, [v for c in vals for v in c])
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    A = {json.loads(l)["idx"]: json.loads(l) for l in open(a.a)}
    B = {json.loads(l)["idx"]: json.loads(l) for l in open(a.b)}
    per, n_rows_same, label_share, shown = [], 0, [], 0
    tot = hit = 0
    for i in sorted(B):
        if A[i]["finish"] != "stop" or B[i]["finish"] != "stop":
            continue
        ta, tb = table(A[i]["text"]), table(B[i]["text"])
        if not ta or not tb:
            continue
        n_rows_same += len(ta) == len(tb)
        common = [k for k in ta if k in tb]
        label_share.append(len(common) / len(ta))
        n = h = 0
        for k in ta:                                   # every value of A; a row B does not have counts as disagreement
            va, vb = ta[k], collections.Counter(tb.get(k, []))
            n += len(va); h += sum(1 for v in va if vb[v] > 0)
        if n:
            per.append(h / n); tot += n; hit += h
            if h / n < 0.5 and shown < a.show:
                shown += 1
                print(f"--- row {i}: agreement {h}/{n}\n[A]\n{A[i]['text'][:400]}\n[B]\n{B[i]['text'][:400]}")
    m = len(per); s = sorted(per)
    print(f"\ncharts compared {m} (both tables complete) of {len(B)}")
    print(f"same number of data rows: {n_rows_same / m:.3f}; A's row labels found in B: {sum(label_share) / m:.3f}")
    print(f"values of A confirmed by B: {hit}/{tot} = {hit / tot:.3f} of all values; mean per chart {sum(per) / m:.3f}; median {s[m // 2]:.3f}")
    for name, f in (("all values confirmed", lambda x: x == 1), ("90%+ confirmed", lambda x: x >= .9),
                    ("under 50% confirmed", lambda x: x < .5), ("none confirmed", lambda x: x == 0)):
        print(f"charts with {name}: {sum(map(f, per))} ({sum(map(f, per)) / m:.3f})")


if __name__ == "__main__":
    main()
