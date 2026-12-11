"""Teacher transcriptions for page images that have no text layer (first-shot stage-2 set): the UNCOMPRESSED
Qwen3.5-4B transcribes each image (vLLM env). The transcription becomes the row's `text` (the image-autoencoding
target). Prompt = TRANSCRIBE of scripts/probe_mem_recall.py (copied: that file imports torch), the prompt behind the
project's page word recall metric. Greedy. Rows [start, end) of a datasets dir; output JSONL
{"idx", "text", "n_tokens", "finish"}; resumable (indices already in --out are skipped).
  python scripts/firstshot/teacher_transcribe_vllm.py --data data/firstshot_pages --out data/teacher_desc/fs_pages_tr_00.jsonl
"""
import argparse, json, pathlib, sys, time

TRANSCRIBE = ("Transcribe all the text of this image in reading order, including every number, label and table cell. "
              "Output plain text only.")
VISION_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"   # one pad per image: vLLM expands it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    args = ap.parse_args()
    import datasets
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ds = datasets.load_from_disk(args.data)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    end = min(args.end if args.end is not None else len(ds), len(ds))
    done = set()
    out_path = pathlib.Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["idx"])
            except Exception:
                pass
    todo = [i for i in range(args.start, end) if i not in done]
    print(f"[transcribe] {args.data} rows [{args.start},{end}): {len(todo)} to do ({len(done)} done)", flush=True)
    if not todo:
        return 0
    tok = AutoTokenizer.from_pretrained(args.model)
    msgs = [{"role": "user", "content": VISION_SPAN + "\n" + TRANSCRIBE}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("[transcribe] prompt:", repr(prompt), flush=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, repetition_penalty=1.0)
    t0, n_done, n_len = time.time(), 0, 0
    with open(out_path, "a") as f:
        for b in range(0, len(todo), args.block):
            idx = todo[b: b + args.block]
            reqs = [{"prompt": prompt, "multi_modal_data": {"image": ds[i]["image"].convert("RGB")}} for i in idx]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for i, o in zip(idx, outs):
                c = o.outputs[0]
                text = c.text.replace("<think>", "").replace("</think>", "").strip()
                n_len += c.finish_reason == "length"
                f.write(json.dumps({"idx": i, "text": text, "n_tokens": len(c.token_ids), "finish": c.finish_reason}) + "\n")
            f.flush(); n_done += len(idx); dt = time.time() - t0
            print(f"[transcribe] {n_done}/{len(todo)} in {dt:.0f}s ({n_done / dt:.1f} img/s), at the token cap {n_len}; "
                  f"e.g. {outs[0].outputs[0].text[:100]!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
