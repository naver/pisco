#!/usr/bin/env python
"""Campaign rebuild, arm L (cleaned finetune labels): the helpers around the run-only tools.

The pipeline (scripts/rebuild/l_labels.sbatch) is: mmrl_teacher_split.py dump -> judge_mm_docqa.py (rubric) ->
`check` (planted controls, rows judged = rows dumped) -> `final` (refusals count as wrong, owner 2026-11-25) ->
mmrl_teacher_split.py build --out_pd. This file never edits those tools; it only prepares and checks their files.

  nrows  --data D                     print the row count of a dataset (needs `datasets`)
  subset --data D --n N --out O       first N rows of D saved as a DatasetDict (needs `datasets`)
  plant  --dump X --out P [--n 100]   planted controls from a dump: n/2 exact copies of gold (must be judged right),
                                      n/2 golds swapped with another row's different gold (must be judged wrong)
  check  --dump X --planted P         every dump row judged, planted exact >= --min_ok right, swapped >= --min_ok wrong
  final  --judged X --out F           copy of the judged dump with judge = 0 on every refusal label; per-source table

plant / check / final are stdlib only (small JSON), so they can be tested anywhere.
"""

import argparse
import collections
import importlib.util
import json
import pathlib
import random
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def _reward():
    spec = importlib.util.spec_from_file_location("pisco_reward", REPO / "pisco" / "reward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def _load_ds(path):
    import datasets
    d = datasets.load_from_disk(path)
    return d["train"] if isinstance(d, datasets.DatasetDict) else d


def nrows(a):
    print(len(_load_ds(a.data)))


def subset(a):
    import datasets
    d = _load_ds(a.data)
    assert len(d) >= a.n, f"{a.data} has {len(d)} rows < {a.n}"
    datasets.DatasetDict({"train": d.select(range(a.n))}).save_to_disk(a.out)
    print(f"[subset] first {a.n} of {len(d)} rows of {a.data} -> {a.out}")


def plant(a):
    recs = [r for r in json.load(open(a.dump))["records"] if r.get("answers")]
    rng = random.Random(a.seed)
    base = rng.sample(recs, min(a.n, len(recs)))
    half = len(base) // 2
    out = []
    for k, r in enumerate(base):
        p = {key: r[key] for key in ("query_id", "source", "query", "answers")}
        p["idx"] = -1 - k
        if k < half:
            p.update(planted="exact", prediction=r["answers"][0])
        else:
            own = {_norm(g) for g in r["answers"]}
            for _ in range(1000):
                o = rng.choice(recs)
                g = o["answers"][0]
                ng = _norm(g)
                if o["query_id"] != r["query_id"] and ng and all(ng not in x and x not in ng for x in own):
                    break
            else:
                raise SystemExit(f"no swap partner for {r['query_id']}")
            p.update(planted="swap", prediction=g, swapped_from=o["query_id"])
        out.append(p)
    with open(a.out, "w") as f:
        json.dump({"summary": {"n": len(out), "planted_from": a.dump, "seed": a.seed}, "records": out}, f,
                  indent=1, ensure_ascii=False)
    print(f"[plant] {half} exact + {len(out) - half} swapped -> {a.out}")


def check(a):
    d = json.load(open(a.dump))
    recs = d["records"]
    judged = sum("judge" in r for r in recs)
    unp = d["summary"].get("judge_unparseable")
    pl = json.load(open(a.planted))
    by = collections.Counter()
    for r in pl["records"]:
        by[r["planted"], r.get("judge")] += 1
    ex_n = by["exact", 1] + by["exact", 0]
    sw_n = by["swap", 1] + by["swap", 0]
    ex_ok = by["exact", 1] / max(ex_n, 1)
    sw_ok = by["swap", 0] / max(sw_n, 1)
    unp_share = (unp or 0) / max(len(recs), 1)  # judge_mm_docqa turns an unparseable verdict into 0 = dropped
    ok = (judged == len(recs) and ex_n > 0 and sw_n > 0 and ex_ok >= a.min_ok and sw_ok >= a.min_ok
          and unp_share <= a.max_unparseable)
    print(f"[check] {a.dump}: judged {judged}/{len(recs)} unparseable {unp} = {unp_share:.4f} (bar "
          f"{a.max_unparseable}); planted exact judged right "
          f"{by['exact', 1]}/{ex_n} = {ex_ok:.3f}, swapped judged wrong {by['swap', 0]}/{sw_n} = {sw_ok:.3f} "
          f"(bar {a.min_ok}) -> {'OK' if ok else 'FAIL'}")
    if pl["summary"].get("judge_unparseable"):
        print(f"[check] planted unparseable {pl['summary']['judge_unparseable']}")
    sys.exit(0 if ok else 4)


def final(a):
    is_refusal = _reward().is_refusal
    d = json.load(open(a.judged))
    by = collections.defaultdict(collections.Counter)
    for r in d["records"]:
        c = by[r.get("source", "?")]
        c["n"] += 1
        c["judged_right"] += int(r["judge"] == 1)
        gold_refusal = any(is_refusal(g) for g in (r.get("answers") or []))
        c["gold_refusal"] += int(gold_refusal)
        if is_refusal(r["prediction"]):
            c["refusal"] += 1
            c["refusal_gold_refusal"] += int(gold_refusal)  # reported; dropped too unless --keep_gold_refusal
            if r["judge"] == 1 and not (a.keep_gold_refusal and gold_refusal):
                c["refusal_judged_right"] += 1
                r["judge_before_refusal_rule"] = 1
                r["judge"] = 0
        c["kept"] += int(r["judge"] == 1)
    tot = collections.Counter()
    print(f"{'source':18s}{'rows':>7}{'judged right':>14}{'refusals':>10}{'refusal->wrong':>16}{'kept':>7}"
          f"{'gold refusal':>14}{'both refusal':>14}")
    for s, c in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
        tot.update(c)
        print(f"{s:18s}{c['n']:>7}{c['judged_right']:>14}{c['refusal']:>10}{c['refusal_judged_right']:>16}{c['kept']:>7}"
              f"{c['gold_refusal']:>14}{c['refusal_gold_refusal']:>14}")
    print(f"{'all':18s}{tot['n']:>7}{tot['judged_right']:>14}{tot['refusal']:>10}{tot['refusal_judged_right']:>16}{tot['kept']:>7}"
          f"{tot['gold_refusal']:>14}{tot['refusal_gold_refusal']:>14}")
    d["summary"]["refusal_rule"] = {s: dict(c) for s, c in by.items()}
    with open(a.out, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    print(f"[final] keep_gold_refusal={int(a.keep_gold_refusal)}")
    print(f"[final] -> {a.out}  RESULT n={tot['n']} kept={tot['kept']} refusal_overridden={tot['refusal_judged_right']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("nrows"); p.add_argument("--data", required=True)
    p = sub.add_parser("subset"); p.add_argument("--data", required=True); p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("plant"); p.add_argument("--dump", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("check"); p.add_argument("--dump", required=True); p.add_argument("--planted", required=True)
    p.add_argument("--min_ok", type=float, default=0.95)
    p.add_argument("--max_unparseable", type=float, default=0.01)
    p = sub.add_parser("final"); p.add_argument("--judged", required=True); p.add_argument("--out", required=True)
    p.add_argument("--keep_gold_refusal", action="store_true",
                   help="keep a refusal label the judge accepted when the gold is itself a refusal (default: the "
                        "owner's rule of 2026-11-25, every refusal label counts as wrong)")
    a = ap.parse_args()
    {"nrows": nrows, "subset": subset, "plant": plant, "check": check, "final": final}[a.cmd](a)


if __name__ == "__main__":
    main()
