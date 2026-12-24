"""Campaign textarm, gate 0 (b), CPU: is the text chunk limit live at all?

The finetune collator keeps the first `compressor_max_length` tokens of each text document
(`pisco/mm_collator.py` `_text_chunker`; the eval does the same unless --chunk_docs). For each text finetune set,
per source: rows, documents, rows with at least one document longer than each limit, and the share of document
tokens that the limit drops. Tokens = the compressor tokenizer on `clean_text(doc)`, no special tokens, exactly what
the chunker receives.

  scripts/textarm/cpu.sbatch scripts/textarm/cut_count.py --out expQ/textarm/gate0/cut_count.json \
      [--set text4k=data/firstshot_text_ft_4k_teacher:4000 …] [--limits 256 1024]
RESULT line: per limit, the number of rows cut. Exit 0 always (the law reads the counts).
"""
import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import audit_prompt_lengths as A  # noqa: E402  (its _collator = the reference finetune's tokenizers, never edited)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="*", default=[f"text4k={A.MAIN}/data/firstshot_text_ft_4k_teacher:4000"])
    ap.add_argument("--limits", nargs="*", type=int, default=[256, 1024])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import datasets
    coll = A._collator(False, 1024)
    tok = coll.compressor_tokenizer
    res = {}
    for spec in a.set:
        name, path = spec.split("=", 1)
        path, _, n = path.partition(":")
        d = datasets.load_from_disk(path)
        if isinstance(d, datasets.DatasetDict):
            d = d["train"]
        if n:
            d = d.select(range(min(int(n), len(d))))
        d = d.select_columns([c for c in ("docs", "source") if c in d.column_names])
        per = defaultdict(lambda: dict(rows=0, docs=0, tokens=0, max_doc=0,
                                       **{f"rows_cut_{L}": 0 for L in a.limits},
                                       **{f"tokens_lost_{L}": 0 for L in a.limits}))
        for r in d:
            lens = [len(tok(coll.clean_text(x or ""), add_special_tokens=False)["input_ids"]) for x in (r["docs"] or [])]
            lens = [x for x in lens if x > 0]            # an empty string is a page row's placeholder
            for key in (r.get("source") or "?", "ALL"):
                p = per[key]
                p["rows"] += 1; p["docs"] += len(lens); p["tokens"] += sum(lens); p["max_doc"] = max([p["max_doc"]] + lens)
                for L in a.limits:
                    p[f"rows_cut_{L}"] += int(any(x > L for x in lens))
                    p[f"tokens_lost_{L}"] += sum(max(x - L, 0) for x in lens)
        res[name] = dict(per)
        for s, p in sorted(per.items(), key=lambda kv: -kv[1]["rows"]):
            cut = "  ".join(f"cut at {L}: {p[f'rows_cut_{L}']} rows ({100 * p[f'rows_cut_{L}'] / max(p['rows'], 1):.1f}%), "
                            f"{100 * p[f'tokens_lost_{L}'] / max(p['tokens'], 1):.1f}% of tokens lost" for L in a.limits)
            print(f"[cut] {name:8s} {s:34s} rows {p['rows']:6d} docs/row {p['docs'] / max(p['rows'], 1):.2f} "
                  f"tokens/doc {p['tokens'] / max(p['docs'], 1):6.0f} longest {p['max_doc']:5d}  {cut}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT " + " ".join(f"{n}_rows_cut_{L}={res[n]['ALL'][f'rows_cut_{L}']}" for n in res for L in a.limits))


if __name__ == "__main__":
    main()
