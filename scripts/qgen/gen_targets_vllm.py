"""Stage-2 targets that carry the VALUES of a page (owner 2026-12-16), written by the UNCOMPRESSED Qwen3.5-4B (vLLM env):
  --task table   : a chart's data as a Markdown table (replaces the short caption as the chart rows' target)
  --task numbers : every number / date / amount of a page with the words it belongs to, one `label: value` per line
Rows [start, end) of a datasets dir with an `image` column (stage-2 schema), or --idx_file. Output JSONL
{"idx", "docid", "source", "task", "text", "n_tokens", "finish"}; resumable (indices already in --out are skipped).
Greedy, one prompt per image. Check the output with scripts/qgen/check_targets.py before any use.
  python scripts/qgen/gen_targets_vllm.py --task table --data data/firstshot_s2_charts --out data/qgen/targets/charts_table.jsonl
"""
import argparse, json, pathlib, sys, time

VISION_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
PROMPTS = {
    "table": ("Write the data shown in this chart as a Markdown table. First a header row with the name of the "
              "category axis and the name of each series (with its unit), then one row per category, bar or point, "
              "with the exact values printed on the chart. If a value is not printed, read it off the axis. "
              "Output the table only, no other text."),
    "numbers": ("List every number, date and amount visible in this image, in reading order, one per line. "
                "Each line MUST have the form `label: value`, where the label is the words on the image that say "
                "what the value is (a row or column name, a caption, the words before it), and the value is copied "
                "exactly as written.\nExample:\nInvoice date: 12 March 2019\nTotal due: $1,250.00\n"
                "Facebook, share of respondents: 93%\n"
                "Never write a value alone on a line. Skip page numbers, list numbering and axis tick marks. "
                "Do not add anything that is not in the image. Output the list only."),
}
MAX_TOKENS = {"table": 700, "numbers": 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--idx_file", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    a = ap.parse_args()
    import datasets
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ds = datasets.load_from_disk(a.data)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    rows = json.load(open(a.idx_file)) if a.idx_file else list(range(a.start, min(a.end or len(ds), len(ds))))
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)["idx"])
            except Exception:
                pass
    todo = [i for i in rows if i not in done]
    print(f"[targets] {a.task} {a.data}: {len(todo)} images to do ({len(done)} done)", flush=True)
    if not todo:
        return 0
    tok = AutoTokenizer.from_pretrained(a.model)
    msgs = [{"role": "user", "content": VISION_SPAN + "\n" + PROMPTS[a.task]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("[targets] prompt:", repr(prompt), flush=True)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[a.task])
    t0, n_done, n_cut = time.time(), 0, 0
    with open(out, "a") as f:
        for b in range(0, len(todo), a.block):
            idx = todo[b: b + a.block]
            batch = ds.select(idx)
            reqs = [{"prompt": prompt, "multi_modal_data": {"image": r["image"].convert("RGB")}} for r in batch]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for i, r, o in zip(idx, batch, outs):
                c = o.outputs[0]
                n_cut += c.finish_reason != "stop"
                f.write(json.dumps({"idx": i, "docid": r.get("docid"), "source": r.get("source"), "task": a.task,
                                    "text": c.text.replace("<think>", "").replace("</think>", "").strip(),
                                    "n_tokens": len(c.token_ids), "finish": c.finish_reason}) + "\n")
            f.flush(); n_done += len(idx); dt = time.time() - t0
            print(f"[targets] {n_done}/{len(todo)} in {dt:.0f}s ({n_done / dt:.1f} img/s), cut by the token cap "
                  f"{n_cut}; e.g. {outs[0].outputs[0].text[:160]!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
