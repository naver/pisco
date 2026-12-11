"""Longest decoder prompt of the multimodal finetune sets under the TRAINING collator, so a training run never meets
the collator's error on a prompt over `decoder_max_length` (code review 2026-12-11, finding 4: that prompt used to be
right-trimmed, clipping the answer with no error). CPU only, no model weights (tokenizers + image processor).

For every row: `example_chunks` (+ `query_chunks` with --compress_query) -> `compute_prompt_and_prefix_length` ->
token count, exactly the strings `MultimodalFineTuningCollator.torch_call` tokenizes. Then `torch_call` on the first
--n_calls rows of each set, one row per call (bs 1, as the finetune), as a functional test of the new check.

  python scripts/audit_prompt_lengths.py [--max_len 1024] [--compress_query] [--workers 16]
Prints per set: rows, max, p99, rows over --max_len; then a RESULT line. Exit 3 if any row is over --max_len.
"""
import argparse
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MAIN = "/beegfs/scratch/user/hdejean/pisco"          # data and checkpoints live in the main tree
REF = f"{MAIN}/expQ/ft_mm_4b_184778/model"           # the reference finetune: its tokenizers and image processor
PX = 1003520
# the reference finetune's data spec (expQ/ft_mm_4b_184778/training_config.yaml): "path:N" = first N rows
SETS = {"docpages_20k_1m_teacher": (f"{MAIN}/data/mm_ft_docpages_20k_1m_teacher", 20000),
        "natural_8k_teacher": (f"{MAIN}/data/mm_ft_natural_8k_teacher", 8000)}

_C = {}


def _collator(compress_query, max_len):
    from pisco.mm_collator import MultimodalFineTuningCollator
    from pisco.mm_utils import load_image_processor
    from pisco.model import PISCO, PISCOConfig
    cfg = PISCOConfig.from_pretrained(REF)
    ctok = PISCO.create_compressor_tokenizer(None, cfg)
    dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{REF}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
    return MultimodalFineTuningCollator(compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate,
                                        image_processor=ip, compressor_max_length=256, decoder_max_length=max_len,
                                        topk_docs=4, pad_to_multiple_of=64, compress_query=compress_query)


def _init(compress_query, max_len, path, n):
    import datasets
    _C["coll"] = _collator(compress_query, max_len)
    d = datasets.load_from_disk(path)
    if isinstance(d, datasets.DatasetDict):   # as pisco/train.py `_load_one`: the "train" split, first n rows
        d = d["train"]
    _C["ds"] = d.select(range(min(len(d), n)))


def _length(i):
    from pisco.mm_collator import _as_pil
    coll, row = _C["coll"], _C["ds"][i]
    imgs = [_as_pil(x) for x in (row.get("doc_images") or [])]
    q = coll.clean_text(row["query"])
    batch, doc_text, _ = coll.example_chunks(list(row["docs"]), imgs, q)
    question = coll.query_chunks(q)[1] if coll.compress_query else q
    prompt, _ = coll.compute_prompt_and_prefix_length(doc_text, question, coll.clean_text(row["mistral_label"]),
                                                      system_prompt=row.get("system_prompt"))
    return len(coll.decoder_tokenizer(prompt, add_special_tokens=False)["input_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--compress_query", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n_calls", type=int, default=50)
    args = ap.parse_args()
    worst, over_total, rows_total = 0, 0, 0
    for name, (path, n) in SETS.items():
        # load once in this process first: a broken load then fails here, at once, instead of making the Pool
        # restart failing workers forever (what job 196365 did)
        _init(args.compress_query, args.max_len, path, n)
        print(f"{name}: {len(_C['ds'])} rows loaded, first row prompt {_length(0)} tokens", flush=True)
        with Pool(args.workers, initializer=_init, initargs=(args.compress_query, args.max_len, path, n)) as pool:
            lens = pool.map(_length, range(n), chunksize=64)
        s = sorted(lens)
        over = sum(1 for x in lens if x > args.max_len)
        print(f"{name}: rows {len(lens)}  max {s[-1]}  p99 {s[int(0.99 * len(s)) - 1]}  median {s[len(s) // 2]}  "
              f"over {args.max_len}: {over}", flush=True)
        worst, over_total, rows_total = max(worst, s[-1]), over_total + over, rows_total + len(lens)
        # functional test of the new check: torch_call at bs 1 on the first rows must not raise
        _init(args.compress_query, args.max_len, path, min(n, args.n_calls))
        for i in range(len(_C["ds"])):
            _C["coll"].torch_call([_C["ds"][i]])
        print(f"{name}: torch_call ran on {len(_C['ds'])} rows without error", flush=True)
    print(f"RESULT rows={rows_total} max_prompt={worst} over_{args.max_len}={over_total} "
          f"compress_query={int(args.compress_query)}")
    sys.exit(3 if over_total else 0)


if __name__ == "__main__":
    main()
