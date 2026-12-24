"""Rebuild the gold passages of a TEXT eval set from their <MEM> slots alone (stage-2 autoencoding read), the text
counterpart of scripts/longdoc/mem_recall.py (pages). One passage per call, compressed as the eval compresses it
(MultimodalFineTuningCollator.example_chunks, --cml = the eval's CML), then <AE> <MEM>*n <bos> -> text.
Output {"args", "records": [{query_id, source, gold, text (rebuilt), ref (the passage), mems, ref_tokens}]}; a question
with two gold passages (HotpotQA) gives one record per passage, query_id suffixed "#<position>".

  cpu-less: scripts/evalcheck/gpu.sbatch scripts/evalcheck/text_rebuild.py --checkpoint_path <stage-2 model> \
      --data_path eval_data/text_mrqa_ood_1500 --per_source 100 --cml 4096 --out expQ/evalcheck/rebuild/<name>.json
"""
import argparse
import json
import os
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from pisco.model import PISCO, merge_lora_inplace  # noqa: E402
from pisco.mm_utils import collate_compressor  # noqa: E402
from eval_mm_docqa import _reset_rope_deltas, make_collator  # noqa: E402


def pick(ds, per_source, max_words):
    seen, rows = {}, []
    for i, src in enumerate(ds["source"]):
        if seen.get(src, 0) >= per_source:
            continue
        row = ds[i]
        gold = [int(g) for g in (row.get("gold_positions") or [])]
        docs = row["docs"]
        gold = [g for g in gold if g < len(docs) and docs[g] and len(docs[g].split()) <= max_words]
        if not gold:
            continue
        seen[src] = seen.get(src, 0) + 1
        rows.append((row, gold))
    return rows


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--per_source", type=int, default=100)
    ap.add_argument("--cml", type=int, default=4096, help="compressor_max_length: 4096 = one chunk per passage (the eval)")
    ap.add_argument("--max_words", type=int, default=800)
    ap.add_argument("--max_new_tokens", type=int, default=1280)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import datasets
    device = torch.device("cuda")
    ds = datasets.load_from_disk(args.data_path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    rows = pick(ds, args.per_source, args.max_words)
    if args.limit:
        rows = rows[:args.limit]
    model = PISCO.from_pretrained(args.checkpoint_path)
    model.to(device).eval()
    model.decoder = merge_lora_inplace(model.decoder)
    model.compressor = merge_lora_inplace(model.compressor)
    stride = int(getattr(model.config, "mem_position_stride", 1) or 1)
    coll = make_collator(model, topk=1, compressor_max_length=args.cml, image_compr_rate=None, query_dependent=False)
    dtok, ctok = model.decoder_tokenizer, model.compressor_tokenizer
    eos = model.decoder_eos_ids()
    print(f"[rebuild] {len(rows)} questions, cml={args.cml}, stride={stride}", flush=True)
    records, t0 = [], time.time()
    for n, (row, gold) in enumerate(rows):
        for g in gold:
            doc = row["docs"][g]
            batch, _, _ = coll.example_chunks([doc], [None], None)
            comp = {k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in collate_compressor([batch], coll, coll.vision_ids).items()}
            kw = {k: comp[k] for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids") if comp.get(k) is not None}
            emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"], **kw)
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
            qid = row["query_id"] if len(gold) == 1 else f"{row['query_id']}#{g}"
            records.append({"query_id": qid, "source": row["source"], "gold": g, "text": text, "ref": doc,
                            "mems": batch.total_mems, "chunks": int(comp["compressor_input_ids"].shape[0]),
                            "ref_tokens": len(ctok(doc, add_special_tokens=False)["input_ids"]), "stride": stride})
        if (n + 1) % 25 == 0:
            print(f"[{n + 1}/{len(rows)}] {time.time() - t0:.0f}s, {len(records)} passages", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "records": records}, f, indent=1, ensure_ascii=False)
    w = [len(r["text"].split()) for r in records]
    print(f"wrote {args.out}: {len(records)} passages, rebuilt words min {min(w)} mean {sum(w) / len(w):.0f}")


if __name__ == "__main__":
    main()
