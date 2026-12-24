"""Campaign textslots: the uncompressed Qwen3.5-4B transcribes the pages of `doc_images` rows (vLLM env, one GPU).

Port of scripts/firstshot/teacher_transcribe_vllm.py (one `image` per row) to rows that hold several pages
(`doc_images`: the question finetune set, the document eval sets). Same prompt (TRANSCRIBE of
scripts/probe_mem_recall.py, copied: that file imports torch), greedy, 1,024 new tokens at most (the cap of the
recorded HF transcriptions, scripts/slotcheck/transcribe_pages.py). A page is keyed like there: `page_key` = md5 of
its RGB bytes + size, so the same page under two rows is transcribed once and a builder finds it again.

Rows [start, end) of a datasets dir; --topk N keeps the first N pages of a row (0 = all); --only_keys F.json = only
the pages whose key is in that list (the 100-page transcriber check). Output JSONL, resumable (keys already in --out
are skipped): {"key", "row", "pos", "text", "n_tokens", "prompt_tokens", "finish"}.
  python scripts/textslots/transcribe_ft_vllm.py --data data/mm_ft_docpages_20k_1m_teacher --start 0 --end 5000 \
      --out expQ/textslots/tx_ft/part_00000.jsonl
"""
import argparse, hashlib, json, pathlib, sys, time

TRANSCRIBE = ("Transcribe all the text of this image in reading order, including every number, label and table cell. "
              "Output plain text only.")
VISION_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"   # one pad per image: vLLM expands it


def page_key(img):   # = scripts/slotcheck/transcribe_pages.py page_key (that file's parent imports are not in this env)
    img = img.convert("RGB")
    return hashlib.md5(img.tobytes()).hexdigest()[:16] + f"_{img.size[0]}x{img.size[1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--only_keys", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--block", type=int, default=96, help="rows per vLLM call")
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    args = ap.parse_args()
    import datasets
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ds = datasets.load_from_disk(args.data)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    end = min(args.end if args.end is not None else len(ds), len(ds))
    only = set(json.load(open(args.only_keys))) if args.only_keys else None
    done = set()
    out_path = pathlib.Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    print(f"[tx] {args.data} rows [{args.start},{end}), topk {args.topk or 'all'}, {len(done)} pages already written, "
          f"only_keys {len(only) if only else 'off'}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    msgs = [{"role": "user", "content": VISION_SPAN + "\n" + TRANSCRIBE}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("[tx] prompt:", repr(prompt), flush=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, repetition_penalty=1.0)
    t0 = time.time(); n_pages = n_len = n_empty = 0; t_gen = 0.0
    with open(out_path, "a") as f:
        for b in range(args.start, end, args.block):
            reqs, info = [], []
            for i in range(b, min(b + args.block, end)):
                imgs = [x for x in (ds[i].get("doc_images") or [])]
                for j, im in enumerate(imgs[: args.topk] if args.topk else imgs):
                    if im is None:
                        continue
                    k = page_key(im)
                    if k in done or (only is not None and k not in only):
                        continue
                    done.add(k)
                    reqs.append({"prompt": prompt, "multi_modal_data": {"image": im.convert("RGB")}}); info.append((k, i, j))
            if not reqs:
                continue
            t1 = time.time()
            outs = llm.generate(reqs, sp, use_tqdm=False)
            t_gen += time.time() - t1
            for (k, i, j), o in zip(info, outs):
                c = o.outputs[0]
                text = c.text.replace("<think>", "").replace("</think>", "").strip()
                n_len += c.finish_reason == "length"; n_empty += not text
                f.write(json.dumps({"key": k, "row": i, "pos": j, "text": text, "n_tokens": len(c.token_ids),
                                    "prompt_tokens": len(o.prompt_token_ids or []), "finish": c.finish_reason}) + "\n")
            f.flush(); n_pages += len(reqs)
            print(f"[tx] rows to {min(b + args.block, end)}: {n_pages} pages, {t_gen / n_pages:.2f} s/page in generation "
                  f"({(time.time() - t0) / n_pages:.2f} with loading), at the token cap {n_len}, empty {n_empty}; "
                  f"e.g. {outs[0].outputs[0].text[:80]!r}", flush=True)
    print(f"[tx] DONE pages {n_pages} at_cap {n_len} empty {n_empty} s_per_page_generation "
          f"{t_gen / max(n_pages, 1):.3f} s_per_page_wall {(time.time() - t0) / max(n_pages, 1):.3f}", flush=True)
    if n_pages and n_empty > 0.02 * n_pages:
        print("[tx] HEALTH FAIL: more than 2% empty transcriptions"); return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
