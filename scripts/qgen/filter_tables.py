"""Keep a chart table as a training target only when a second model confirms its values (stdlib).
A = scripts/qgen/gen_targets_vllm.py with Qwen3.5-4B (the targets), B = the same prompt with Qwen3.5-9B. On 300
charts (expQ/qgen/table_check.txt) the two agree on every value for 81% of charts and on under half for 11%: charts
with no printed values, where both read the axis and guess. A table is kept when both outputs are complete and at
least --min of A's values are confirmed by B, by matched row label or over the whole table (B sometimes splits a
label into two columns).
  python3 -I scripts/qgen/filter_tables.py --a data/qgen/targets/charts_table.jsonl \
      --b data/qgen/table_check/charts_table_9b_all.jsonl --out data/qgen/targets/charts_table_verified.jsonl
"""
import argparse, collections, json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compare_tables import table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min", type=float, default=0.9)
    a = ap.parse_args()
    B = {json.loads(l)["idx"]: json.loads(l) for l in open(a.b)}
    why = collections.Counter(); n_vals = []
    with open(a.out, "w") as f:
        for line in open(a.a):
            r = json.loads(line)
            b = B.get(r["idx"])
            if b is None:
                why["no second table"] += 1; continue
            if r["finish"] != "stop" or b["finish"] != "stop":
                why["cut by the length cap"] += 1; continue
            assert str(b["docid"]) == str(r["docid"])
            ta, tb = table(r["text"]), table(b["text"])
            va = [v for k in ta for v in ta[k]]
            if not va or not tb:
                why["no values"] += 1; continue
            by_row = sum(1 for k in ta for v in ta[k] if v in tb.get(k, []))
            allb = collections.Counter(v for k in tb for v in tb[k])
            whole = sum(min(c, allb[v]) for v, c in collections.Counter(va).items())
            if max(by_row, whole) / len(va) < a.min:
                why["values not confirmed"] += 1; continue
            why["kept"] += 1; n_vals.append(len(va))
            f.write(json.dumps({**r, "confirmed_share": round(max(by_row, whole) / len(va), 3)}) + "\n")
    tot = sum(why.values())
    print(json.dumps({"tables": tot, **{k: [v, round(v / tot, 3)] for k, v in why.most_common()},
                      "values_per_kept_table_median": sorted(n_vals)[len(n_vals) // 2] if n_vals else None}))


if __name__ == "__main__":
    main()
