"""Campaign instr: the document-QA eval with a FIXED instruction on the compressor side (campaign_instr/CAMPAIGN.md).

A thin wrapper of scripts/eval_mm_docqa.py (imported, never edited): same model load, same gen_pisco, same score,
same record and summary keys, so scripts/judge_mm_docqa.py and scripts/paired_judge.py read its files unchanged.
The only change is the collator: scripts/instr/instr_collator.InstrFineTuningCollator puts
"Query: <instruction>\\n Document: " before each page (text and image) on the compressor side; the decoder prompt
keeps the row's real question.

  --prefix I0|I1|I2|<id>x<k>   a fixed instruction (scripts/instr/instructions.py)
  --prefix none                no compressor-side prefix (the plain eval_mm_4b.sh QD=0 path)
  --prefix rowq                G0 (a) only: the row's OWN question through the instruction path, which must give the
                               answers of eval_mm_4b.sh QD=1 (never an arm: hard rule 9)
  --count_only                 no model forward: per row the <MEM>s per page, the decoder prompt with each <MEM> run
                               collapsed (md5) and the <MEM> consistency check (G0 (b), (c)); --prefix may be a comma
                               list, --output_path then holds "{prefix}"
Records add: instr_prefix, mems_per_doc, prompt_nomem_md5, n_mems_consistent, answer_tokens (the prediction
re-tokenized; an answer at the cap has >= max_new_tokens - 8). Summary adds the instruction, its md5, its token count,
max_new_tokens, the share of answers at the cap and the md5s of this campaign's three files.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (REPO, REPO / "scripts", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_mm_docqa as E  # noqa: E402
import instructions as INS  # noqa: E402
from instr_collator import InstrFineTuningCollator  # noqa: E402
from pisco.mm_utils import collate_compressor  # noqa: E402
from pisco.model import PISCO  # noqa: E402

AT_CAP_SLACK = 8


def file_md5(p) -> str:
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def make_coll(model, args, prefix):
    """E.make_collator's arguments, with the instruction subclass."""
    if prefix == "none":
        kw = {}
    elif prefix == "rowq":
        kw = {"instruction": "<set per row>"}
    else:
        kw = {"instruction_id": prefix}
    return InstrFineTuningCollator(
        compressor_tokenizer=model.compressor_tokenizer, decoder_tokenizer=model.decoder_tokenizer,
        compr_rate=model.compr_rate, compressor_max_length=args.compressor_max_length,
        image_processor=model.image_processor, image_compr_rate=None,
        topk_docs=args.topk_docs, pad_to_multiple_of=None, chunk_docs=args.chunk_docs, **kw)


def facts(model, coll, batch, background, query, decoder_max_length):
    """<MEM>s per page, the decoder prompt's md5 with each <MEM> run collapsed (G0 (b): only the compressor side may
    move), and the <MEM> consistency check (the compressor chunks' <MEM> ids vs the tokenized decoder prompt's)."""
    dtok = model.decoder_tokenizer
    prompt = E._build_chat_prompt(dtok, background=background, question=query)
    dec = dtok(prompt, return_tensors="pt", add_special_tokens=False, padding=False)
    comp_ids = torch.tensor([t for ids in batch.input_ids for t in ids], dtype=torch.long)
    try:
        coll.assert_consistent_n_mems({"input_ids": comp_ids}, dec)
        ok = True
    except AssertionError:
        ok = False
    nomem = re.sub(f"(?:{re.escape(dtok.mem_token)})+", dtok.mem_token, prompt)
    n = int(dec["input_ids"].shape[1])
    return {"mems_per_doc": [int(x) for x in batch.n_mems], "is_image": [bool(x) for x in batch.is_image],
            "prompt_nomem_md5": hashlib.md5(nomem.encode()).hexdigest(), "n_mems_consistent": ok,
            "mems_total": int(batch.total_mems), "decoder_prompt_tokens": n, "exceeds": n > decoder_max_length}


def capture_chunks(coll):
    """Keep the last (batch, background) example_chunks returned, so a generated row's facts come from the very
    chunks gen_pisco compressed (no second image pass)."""
    orig = coll.example_chunks

    def cap(*a, **k):
        out = orig(*a, **k)
        coll._last_chunks = out
        return out
    coll.example_chunks = cap


def run_prefix(model, args, ds, prefix, out_path, device):
    coll = make_coll(model, args, prefix)
    capture_chunks(coll)
    text = None if prefix in ("none", "rowq") else coll.instruction
    n_tok = None if text is None else len(model.compressor_tokenizer(text, add_special_tokens=False)["input_ids"])
    if n_tok is not None and re.fullmatch(r"I\d+", prefix) and n_tok > INS.MAX_TOKENS:
        raise SystemExit(f"instruction {prefix} has {n_tok} compressor tokens > {INS.MAX_TOKENS} (CAMPAIGN.md Arms)")
    print(f"[instr] prefix={prefix} tokens={n_tok} md5={None if text is None else INS.md5(text)[:8]} "
          f"count_only={args.count_only} -> {out_path}", flush=True)
    records, agg, t0 = [], defaultdict(list), time.time()
    for i, row in enumerate(ds):
        if prefix == "rowq":
            coll.instruction = row["query"]   # cleaned inside example_chunks, exactly as gen_pisco cleans the query
        rec = {"query_id": row.get("query_id"), "source": row.get("source"), "query": row["query"], "instr_prefix": prefix}
        query = coll.clean_text(row["query"])
        if args.count_only:
            docs = [d if d else " " for d in row["docs"]]
            batch, background, _ = coll.example_chunks(docs, list(row.get("doc_images") or []), query)
            rec.update(facts(model, coll, batch, background, query, args.decoder_max_length))
        else:
            coll._last_chunks = None
            pred, stats = E.gen_pisco(model, coll, row, device=device, decoder_max_length=args.decoder_max_length,
                                      max_new_tokens=args.max_new_tokens)
            batch, background, _ = coll._last_chunks
            fx = facts(model, coll, batch, background, query, args.decoder_max_length)
            answers = list(row.get("answers") or [row.get("mistral_label", "")])
            sc = E.score(pred, answers)
            n_ans = len(model.decoder_tokenizer(pred, add_special_tokens=False)["input_ids"])
            assert stats["mems_used"] == fx["mems_total"], (stats["mems_used"], fx["mems_total"])
            for k, v in sc.items():
                agg[k].append(v); agg[f"{k}/{row.get('source', '?')}"].append(v)
            agg["at_cap"].append(float(n_ans >= args.max_new_tokens - AT_CAP_SLACK))
            rec.update({"answers": answers, "prediction": pred, **sc, **stats, "answer_tokens": n_ans,
                        **{k: fx[k] for k in ("mems_per_doc", "is_image", "prompt_nomem_md5", "n_mems_consistent")}})
        records.append(rec)
        if (i + 1) % 10 == 0:
            msg = (f"em={np.mean(agg['em']):.3f} anls={np.mean(agg['anls']):.3f} match={np.mean(agg['match']):.3f}"
                   if agg else f"mems={np.mean([r['mems_total'] for r in records]):.1f}")
            print(f"[{i + 1}/{len(ds)}] {prefix} {msg}  {time.time() - t0:.0f}s", flush=True)
    summary = {k: float(np.mean(v)) for k, v in agg.items()}
    img = [n for r in records for n, im in zip(r["mems_per_doc"], r["is_image"]) if im]
    txt = [n for r in records for n, im in zip(r["mems_per_doc"], r["is_image"]) if not im]
    summary.update({
        "n": len(records), "mode": "pisco", "checkpoint": args.checkpoint_path, "topk_docs": args.topk_docs,
        "image_compr_rate": None, "image_max_pixels": args.image_max_pixels, "image_min_pixels": None,
        "query_dependent": prefix == "rowq", "raw_policy": "none", "answer_style": "brief", "gold_only": False, "mem_quant": None,
        "mem_keep_frac": None, "extra_distractors": 0, "max_new_tokens": args.max_new_tokens,
        "compressor_max_length": args.compressor_max_length, "data_path": args.data_path, "limit": args.limit,
        "instr_prefix": prefix, "instruction": text, "instruction_md5": None if text is None else INS.md5(text),
        "instruction_tokens": n_tok, "count_only": args.count_only,
        "mems_total": int(sum(sum(r["mems_per_doc"]) for r in records)),
        "mems_per_image_page_mean": float(np.mean(img)) if img else None,
        "mems_per_text_chunk_mean": float(np.mean(txt)) if txt else None,
        "n_mems_consistent_all": all(r["n_mems_consistent"] for r in records),
        "code_md5": {f: file_md5(HERE / f)[:8] for f in ("eval_instr.py", "instr_collator.py", "instructions.py")},
        **{f"time_{k}_mean_s": float(np.mean(v)) for k, v in E.TIMINGS.items()},
    })
    if args.count_only:
        summary["exceeds_rows"] = int(sum(r["exceeds"] for r in records))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=1, ensure_ascii=False)
    os.replace(tmp, out_path)
    print(f"=== INSTR SUMMARY {prefix} ===")
    for k in sorted(summary):
        if isinstance(summary[k], float) and "/" not in k:
            print(f"  {k:28s} {summary[k]:.4f}")
    print(f"wrote {out_path}", flush=True)
    E.TIMINGS.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--prefix", required=True, help="none | rowq | I0 | I1 | I2 | <id>x<k>; a comma list with --count_only")
    ap.add_argument("--count_only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--topk_docs", type=int, default=4)
    ap.add_argument("--compressor_max_length", type=int, default=256)
    ap.add_argument("--decoder_max_length", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--image_max_pixels", type=int, default=None)
    ap.add_argument("--chunk_docs", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    prefixes = args.prefix.split(",")
    for p in prefixes:
        if p not in ("none", "rowq"):
            INS.resolve(p)
    if len(prefixes) > 1 and not (args.count_only and "{prefix}" in args.output_path):
        ap.error("several prefixes: --count_only and an --output_path holding {prefix}")
    import datasets
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.count_only else "cpu")
    try:
        ds = datasets.load_from_disk(args.data_path)["train"]
    except KeyError:
        ds = datasets.load_from_disk(args.data_path)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"[eval_instr] {len(ds)} rows from {args.data_path}; prefixes={prefixes}", flush=True)
    overrides = {"image_max_pixels": args.image_max_pixels} if args.image_max_pixels else {}
    model = PISCO.from_pretrained(args.checkpoint_path, **overrides)
    if not args.count_only:
        model.to(device)
    model.eval()
    assert model.image_processor is not None, "checkpoint has no image processor"
    args.image_max_pixels = int(model.config.image_max_pixels)
    print(f"[eval_instr] image_max_pixels={args.image_max_pixels} (checkpoint: {not overrides})", flush=True)
    for p in prefixes:
        run_prefix(model, args, ds, p, args.output_path.replace("{prefix}", p), device)


if __name__ == "__main__":
    main()
