"""Campaign textonly, gate 0 (b): how many questions of the text finetune set are questions of the text test sets?

The finetune trains on the FIRST N rows of `maxoul/pisco_finetuning_data` as published (pisco/train.py:203 takes
`select(range(samples))`), so the count is given for each arm's N: 28,000, 100,000 and the whole set (453,023 rows:
the "500,000-row" arm trains on all of them). A question matches when its normalised text (lower case, every run of
other characters -> one space: scripts/firstshot/build_text_ft.py:20) equals a test question's.

  scripts/textonly/cpu.sbatch scripts/textonly/overlap_check.py --out expQ/textonly/gate0/overlap.json
Prints, per test set and per N: test questions matched, share of the set; writes the matched query_ids (to drop from
a pairing). Reading (campaign_textonly/CAMPAIGN.md gate 0b): <= 1% of a set = a stated limit; above = drop the listed
questions from that set's pairing; above 10% on a deciding set (MRQA, HotpotQA) = exit 4, the campaign stops.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NORM = lambda q: re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()
DECIDING = ("text_mrqa_ood_1500", "text_hotpotqa_1500")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="maxoul/pisco_finetuning_data")
    ap.add_argument("--sets", nargs="*", default=["text_mrqa_ood_1500", "text_hotpotqa_1500", "longdoc_text_1500"])
    ap.add_argument("--sizes", nargs="*", type=int, default=[28000, 100000, 500000])
    ap.add_argument("--stop", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import datasets
    tr = datasets.load_dataset(a.train, split="train").select_columns(["query"])
    qs = [NORM(q) for q in tr["query"]]
    print(f"[overlap] {a.train}: {len(qs)} rows, {len(set(qs))} distinct questions", flush=True)
    first = {}                                             # normalised question -> first row that holds it
    for i, q in enumerate(qs):
        first.setdefault(q, i)
    res, stop = {}, False
    for name in a.sets:
        d = datasets.load_from_disk(os.path.join(ROOT, "eval_data", name))
        d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        d = d.select_columns(["query", "query_id"])
        hit = [(qid, first[NORM(q)]) for q, qid in zip(d["query"], d["query_id"]) if NORM(q) in first]
        res[name] = dict(n=len(d), sizes={})
        for n in a.sizes:
            ids = sorted(qid for qid, row in hit if row < n)
            share = len(ids) / len(d)
            res[name]["sizes"][str(min(n, len(qs)))] = dict(matched=len(ids), share=share, query_ids=ids)
            verdict = "limit only" if share <= 0.01 else ("DROP from pairing" if share <= a.stop else "STOP")
            stop |= share > a.stop and name in DECIDING
            print(f"[overlap] {name:22s} n {len(d):5d}  first {min(n, len(qs)):7d} training rows: "
                  f"{len(ids):4d} test questions matched ({100 * share:.2f}%)  -> {verdict}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(train=a.train, train_rows=len(qs), sets=res), open(a.out, "w"), indent=1)
    worst = max(v["sizes"][k]["share"] for n, v in res.items() if n in DECIDING for k in v["sizes"])
    print(f"RESULT train_rows={len(qs)} worst_deciding_share={worst:.4f} verdict={'STOP' if stop else 'PASS'}")
    sys.exit(4 if stop else 0)


if __name__ == "__main__":
    main()
