"""Campaign textonly: the closed-book floor. A copy of a text test set whose documents are replaced by one filler
line, so a read of it measures what the decoder answers from its own knowledge (questions, ids, answers unchanged).

  scripts/textonly/cpu.sbatch scripts/textonly/build_nodoc.py --src eval_data/text_mrqa_ood_1500 \
      --out expQ/textonly/nodoc/text_mrqa_ood_1500_nodoc
Read it with the UNCOMPRESSED decoder (`scripts/longdoc/eval_seq.sbatch <any model> base CML=4096 <out>`): that
number is the floor of every table on that set. A compressed model at or near it has shown nothing about its slots
(smoke 204855, 2026-12-24: a 10-step model with a random connector scored 76% on 50 biomedical MRQA questions).
"""
import argparse
import os
import sys

FILLER = "No document is available for this question."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import datasets
    if os.path.exists(a.out):
        print(f"refusing to overwrite {a.out}"); sys.exit(3)
    d = datasets.load_from_disk(a.src)
    d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    n_docs = sum(len(x) for x in d["docs"]) / len(d)

    def strip(r):
        r["docs"] = [FILLER]
        if "doc_images" in r:
            r["doc_images"] = [None]
        if "gold_positions" in r:
            r["gold_positions"] = [0]
        return r

    out = d.map(strip, features=d.features)
    assert out["query_id"] == d["query_id"] and out["query"] == d["query"]
    datasets.DatasetDict({"train": out}).save_to_disk(a.out)
    print(f"RESULT rows={len(out)} docs_per_row_before={n_docs:.2f} docs_per_row_after=1 out={os.path.basename(a.out)}")


if __name__ == "__main__":
    main()
