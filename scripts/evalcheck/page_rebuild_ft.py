"""Rebuild the gold pages from the slots of a FINETUNED model: its compressor + connector write the slots, the
stage-2 model's decoder (the one trained to autoencode) reads them back. Same pages, prompt, position ids and output
format as scripts/longdoc/mem_recall.py --arm ae, so the files pair with the recorded stage-2 rebuilds.
Caveat: the stage-2 decoder never saw the finetuned compressor's slots, so the absolute level mixes slot content with
that mismatch; the paired difference between two finetunes read the same way does not.

  gpu.sbatch scripts/evalcheck/page_rebuild_ft.py --checkpoint_path <stage-2 model> --compressor_from <finetuned model> \
      --data_path eval_data/mm_docqa_1500_1m --per_source 120 --out expQ/evalcheck/rebuild/<name>.json
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "longdoc"))

from pisco.model import PISCO, merge_lora_inplace  # noqa: E402
from pisco.mm_utils import collate_compressor  # noqa: E402
from eval_mm_docqa import _reset_rope_deltas, make_collator  # noqa: E402
from probe_mem_recall import pick_rows  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True, help="stage-2 model: its decoder reads the slots back")
    ap.add_argument("--compressor_from", default=None, help="finetuned model: its compressor + connector write the slots")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--per_source", type=int, default=120)
    ap.add_argument("--image_max_pixels", type=int, default=1003520)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import datasets
    device = torch.device("cuda")
    ds = datasets.load_from_disk(args.data_path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    rows = pick_rows(ds, args.per_source)
    if args.limit:
        rows = rows[:args.limit]
    over = {"image_max_pixels": args.image_max_pixels}
    model = PISCO.from_pretrained(args.checkpoint_path, **over)
    if args.compressor_from:
        other = PISCO.from_pretrained(args.compressor_from, **over)
        assert int(getattr(other.config, "mem_position_stride", 1) or 1) == int(getattr(model.config, "mem_position_stride", 1) or 1)
        model.compressor, model.connector = other.compressor, other.connector
        del other
    model.to(device).eval()
    model.decoder = merge_lora_inplace(model.decoder)
    model.compressor = merge_lora_inplace(model.compressor)
    stride = int(getattr(model.config, "mem_position_stride", 1) or 1)
    coll = make_collator(model, topk=1, compressor_max_length=256, image_compr_rate=None, query_dependent=False)
    dtok, eos = model.decoder_tokenizer, model.decoder_eos_ids()
    print(f"[rebuild] {len(rows)} pages, compressor_from={args.compressor_from}, stride={stride}", flush=True)
    records, t0 = [], time.time()
    for i, (row, g) in enumerate(rows):
        batch, _, _ = coll.example_chunks([" "], [row["doc_images"][g]], None)
        comp = {k: v.to(device) for k, v in collate_compressor([batch], coll, coll.vision_ids).items()}
        emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"],
                             pixel_values=comp["pixel_values"], image_grid_thw=comp["image_grid_thw"],
                             mm_token_type_ids=comp["mm_token_type_ids"])
        prompt = dtok.ae_token + dtok.mem_token * batch.total_mems + dtok.bos_token
        ids = dtok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        attn = torch.ones_like(ids)
        embeds = model.replace_embeddings(emb, ids)
        extra = {}
        pos = model.decoder_position_ids(ids, attn)
        if pos is not None:
            _reset_rope_deltas(model.decoder)
            extra["position_ids"] = pos
        out = model.decoder.generate(inputs_embeds=embeds, attention_mask=attn, do_sample=False, top_p=None,
                                     max_new_tokens=args.max_new_tokens, eos_token_id=eos, **extra)
        text = dtok.batch_decode(out, skip_special_tokens=True)[0].strip()
        records.append({"query_id": row.get("query_id"), "source": row.get("source"), "query": row["query"],
                        "answers": list(row.get("answers") or []), "gold_page": g, "text": text,
                        "mems": batch.total_mems, "stride": stride})
        if (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(rows)}] {time.time() - t0:.0f}s, mean {np.mean([len(r['text'].split()) for r in records]):.0f} words", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "records": records}, f, indent=1, ensure_ascii=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
