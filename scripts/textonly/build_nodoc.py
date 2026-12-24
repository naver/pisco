"""Campaign textonly: the floor of a text test set = what a model answers WITHOUT the right document.

A copy of a text test set (questions, ids, answers unchanged) whose documents are:
  --mode shuffle (default)  those of ANOTHER question of the same source (row i takes the documents of row
                            i + n/2 inside its source), so the prompt has the same shape and length but the
                            answer is not in it;
  --mode filler             one line "No document is available for this question."

  scripts/textonly/cpu.sbatch scripts/textonly/build_nodoc.py --src eval_data/text_mrqa_ood_1500 \
      --out expQ/textonly/nodoc/text_mrqa_ood_1500_shuf
Read the copy like the real set (`scripts/longdoc/eval_seq.sbatch <model> pisco|base CML=4096 <out>`): that score is
the floor of every table on that set. A compressed model at or near it has shown nothing about its slots.

Why shuffle is the default (2026-12-24): with the filler line the uncompressed decoder REFUSES on 1,192 of 1,500 MRQA
questions ("no document is available"), so its 15.7% is not what it knows; and a model trained for 10 steps from a
random connector scored 76% on the first 50 MRQA rows (all BioASQ, job 204855) by answering from its own knowledge.
"""
import argparse
import collections
import os
import sys

FILLER = "No document is available for this question."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["shuffle", "filler"], default="shuffle")
    a = ap.parse_args()
    import datasets
    if os.path.exists(a.out):
        print(f"refusing to overwrite {a.out}"); sys.exit(3)
    d = datasets.load_from_disk(a.src)
    d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    n_docs = sum(len(x) for x in d["docs"]) / len(d)
    doc_cols = [c for c in ("docs", "doc_images", "gold_positions") if c in d.column_names]

    donor = list(range(len(d)))
    if a.mode == "shuffle":
        groups = collections.defaultdict(list)
        for i, s in enumerate(d["source"] if "source" in d.column_names else [""] * len(d)):
            groups[s].append(i)
        for rows in groups.values():
            assert len(rows) >= 4, "a source with fewer than 4 rows cannot be shuffled"
            h = len(rows) // 2
            for k, i in enumerate(rows):
                donor[i] = rows[(k + h) % len(rows)]
        same_q = sum(d[i]["query"].strip().lower() == d[j]["query"].strip().lower() for i, j in enumerate(donor))
        assert all(i != j for i, j in enumerate(donor))
    cols = {c: d[c] for c in doc_cols}

    def swap(r, i):
        if a.mode == "filler":
            r["docs"] = [FILLER]
            if "doc_images" in r:
                r["doc_images"] = [None]
            if "gold_positions" in r:
                r["gold_positions"] = [0]
        else:
            for c in doc_cols:
                r[c] = cols[c][donor[i]]
        return r

    out = d.map(swap, with_indices=True, features=d.features)
    assert out["query_id"] == d["query_id"] and out["query"] == d["query"]
    datasets.DatasetDict({"train": out}).save_to_disk(a.out)
    extra = f" donor_has_same_question={same_q}" if a.mode == "shuffle" else ""
    print(f"RESULT mode={a.mode} rows={len(out)} docs_per_row_before={n_docs:.2f} "
          f"docs_per_row_after={sum(len(x) for x in out['docs']) / len(out):.2f}{extra} out={os.path.basename(a.out)}")


if __name__ == "__main__":
    main()
