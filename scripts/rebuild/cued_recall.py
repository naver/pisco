"""Campaign rebuild, gate 1 for arm W (CAMPAIGN.md "Gate 1 for W"): cued readout of one 768-token window of a long
page from its <MEM> slots. Same metric as the plain-AE gate (word recall of scripts/analyze_mem_recall.recall, paired by
scripts/rebuild/cued_pair.py); same model path as scripts/longdoc/mem_recall.py (merged LoRA, the checkpoint's own
<MEM> position ids, greedy).

Window (token ids of the page's cleaned text layer, compressor tokenizer = the stage-2 collator's `pre`):
  last  ids[len-768 : len]   the bottom window; gate rows (W prompt on W and K, continuation prompt on K)
  top   ids[0 : 768]         known-positive control (continuation prompt on K)
cue = window[:16] in clear, target = window[16:] (752 tokens, max_new_tokens = 752).
Prompt formats (strings built exactly as pisco/mm_collator.py builds the training rows, then decoder-tokenized):
  wae   <AE> cue <MEM>*n <bos>          (MultimodalPretrainingCollator.prepare_for_image_autoencoding, window branch)
  cont  <bos> cue <MEM>*n               (prepare_for_image_continuation with s = 16)
Slots: own = the page's own image; other = the image of page (i + 1) mod N (fixed derangement; known-negative).

One job reads several passes on one node: NAME:MODEL:FORMAT:WINDOW:SLOTS ... (MODEL = absolute model dir). Every
pass writes expQ/rebuild/recall/cued/NAME.json (mem_recall record schema: `text` = rebuild); the reference file of a
window (`text` = decoded target) is ref_<window>.json beside it. A pass whose file exists is skipped (requeue resume).
  python scripts/rebuild/cued_recall.py --data_path eval_data/rebuild_long100 --out_dir expQ/rebuild/recall/cued \
      w_wae_last_own:/abs/W/model:wae:last:own  k_cont_top_own:/abs/K/model:cont:top:own  [--limit 5]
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

CAP, CUE = 768, 16


def window_ids(ids, which):
    assert len(ids) > CAP, f"page has {len(ids)} tokens <= {CAP}"
    return ids[len(ids) - CAP:] if which == "last" else ids[:CAP]


def load_model(path, px):
    model = PISCO.from_pretrained(path, image_max_pixels=px)
    model.to("cuda").eval()
    model.decoder = merge_lora_inplace(model.decoder)
    model.compressor = merge_lora_inplace(model.compressor)
    return model


@torch.inference_mode()
def run_pass(model, coll, rows, fmt, which, slots, max_new):
    dtok, ctok = model.decoder_tokenizer, model.compressor_tokenizer
    eos = model.decoder_eos_ids()
    stride = int(getattr(model.config, "mem_position_stride", 1) or 1)
    n = len(rows)
    for i, row in enumerate(rows):
        src = rows[(i + 1) % n] if slots == "other" else row
        batch, _, _ = coll.example_chunks([" "], [src["doc_images"][0]], None)
        comp = {k: v.to("cuda") for k, v in collate_compressor([batch], coll, coll.vision_ids).items()}
        emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"],
                             pixel_values=comp["pixel_values"], image_grid_thw=comp["image_grid_thw"],
                             mm_token_type_ids=comp["mm_token_type_ids"])
        win = window_ids(row["_ids"], which)
        cue = ctok.decode(win[:CUE])
        mems = dtok.mem_token * batch.total_mems
        prompt = (dtok.ae_token + cue + mems + dtok.bos_token) if fmt == "wae" else (dtok.bos_token + cue + mems)
        ids = dtok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        n_mem = int((ids == dtok.mem_token_id).sum())
        assert n_mem == batch.total_mems, f"prompt holds {n_mem} <MEM>, slots {batch.total_mems}"
        attn = torch.ones_like(ids)
        embeds = model.replace_embeddings(emb, ids)
        extra = {}
        pos = model.decoder_position_ids(ids, attn)
        if pos is not None:
            _reset_rope_deltas(model.decoder)
            extra["position_ids"] = pos
        out = model.decoder.generate(inputs_embeds=embeds, attention_mask=attn, do_sample=False, top_p=None,
                                     max_new_tokens=max_new, eos_token_id=eos, **extra)
        text = dtok.batch_decode(out, skip_special_tokens=True)[0].strip()
        yield {"query_id": row["query_id"], "source": row["source"], "query": row["query"], "answers": [],
               "gold_page": 0, "text": text, "mems": batch.total_mems, "stride": stride, "format": fmt,
               "window": which, "slots": slots, "slot_page": src["query_id"], "cue": cue}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("passes", nargs="+", help="NAME:MODEL:FORMAT(wae|cont):WINDOW(last|top):SLOTS(own|other)")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--image_max_pixels", type=int, default=1003520)
    ap.add_argument("--limit", type=int, default=0, help="plumbing: first N pages only")
    a = ap.parse_args()
    specs = []
    for s in a.passes:
        p = s.split(":")
        assert len(p) == 5 and p[2] in ("wae", "cont") and p[3] in ("last", "top") and p[4] in ("own", "other"), s
        assert os.path.isfile(os.path.join(p[1], "config.json")), f"missing model {p[1]}"
        specs.append(p)
    import datasets
    ds = datasets.load_from_disk(a.data_path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    rows = [ds[i] for i in range(len(ds) if not a.limit else min(a.limit, len(ds)))]
    os.makedirs(a.out_dir, exist_ok=True)
    model, model_path, coll = None, None, None
    for name, path, fmt, which, slots in specs:
        out = os.path.join(a.out_dir, f"{name}.json")
        if os.path.exists(out):
            print(f"exists, skipped: {out}", flush=True)
            continue
        if path != model_path:
            del model
            torch.cuda.empty_cache()
            model, model_path = load_model(path, a.image_max_pixels), path
            coll = make_collator(model, topk=1, compressor_max_length=256, image_compr_rate=None, query_dependent=False)
            print(f"[cued] model {path}: mem_position_stride={getattr(model.config, 'mem_position_stride', 1)}",
                  flush=True)
            for r in rows:   # the stage-2 collator's `pre`: cleaned text, compressor tokenizer, no truncation
                r["_ids"] = model.compressor_tokenizer(coll.clean_text(r["text"]), truncation=False)["input_ids"]
        ref = os.path.join(a.out_dir, f"ref_{which}.json")   # a --limit run uses its own --out_dir
        if not os.path.exists(ref):
            recs = [{"query_id": r["query_id"], "source": r["source"], "query": r["query"], "answers": [],
                     "gold_page": 0, "text": model.compressor_tokenizer.decode(window_ids(r["_ids"], which)[CUE:]),
                     "n_tokens": len(r["_ids"])} for r in rows]
            with open(ref, "w") as f:
                json.dump({"args": {"arm": "textlayer_window", "window": which, "cap": CAP, "cue": CUE,
                                    "data_path": a.data_path}, "records": recs}, f, indent=1, ensure_ascii=False)
            print(f"wrote {ref}", flush=True)
        print(f"=== pass {name}: model={path} format={fmt} window={which} slots={slots} pages={len(rows)} ===",
              flush=True)
        records, t0 = [], time.time()
        for i, rec in enumerate(run_pass(model, coll, rows, fmt, which, slots, CAP - CUE)):
            records.append(rec)
            if (i + 1) % 20 == 0 or i + 1 == len(rows):
                print(f"[{i + 1}/{len(rows)}] {time.time() - t0:.0f}s", flush=True)
        with open(out + ".tmp", "w") as f:
            json.dump({"args": {**vars(a), "pass": [name, path, fmt, which, slots]}, "records": records}, f,
                      indent=1, ensure_ascii=False)
        os.replace(out + ".tmp", out)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
