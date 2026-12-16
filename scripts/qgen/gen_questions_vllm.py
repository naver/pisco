"""Question data for page pretraining (owner 2026-12-14: "question data for sure"): the UNCOMPRESSED Qwen3.5-4B writes
questions about the DETAILS of each stage-2 image, with short exact answers (vLLM env). Later passes check that each
question needs the page (scripts/qgen/check_questions_vllm.py). The question will reach the decoder only: the slots
stay question-free.

Rows [start, end) of a datasets dir with an `image` column (stage-2 schema). Output JSONL
{"idx", "docid", "source", "raw", "qa": [{"q", "a"}], "n_tokens", "finish"}; resumable (indices already in --out are
skipped). Greedy decoding, one prompt per image.
  python scripts/qgen/gen_questions_vllm.py --data data/firstshot_s2_pdfa --idx_file <json list> --out data/qgen/pilot/pdfa.jsonl
"""
import argparse, json, pathlib, re, sys, time

VISION_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
PROMPT = (
    "Write {n} questions about this image that can be answered ONLY by looking at it, each with a short exact answer "
    "taken from the image (copied, read off, or counted).\n"
    "Rules:\n"
    "- Cover different parts of the image: top, middle and bottom.\n"
    "- Ask about different kinds of detail: a number, date or amount; a name; a word or phrase from small print; a "
    "value from a table, chart or list if there is one; and one question that needs two facts from the image.\n"
    "- Never ask what could be answered from general knowledge, and never ask about the image as a whole "
    "(no 'what is this document about').\n"
    "- Answers are at most 8 words, in the words of the image.\n"
    "Output exactly {n} lines, each in the form:\nQ: <question> || A: <answer>"
)
LINE = re.compile(r"^\s*(?:\d+[.)]\s*)?Q:\s*(.+?)\s*\|\|\s*A:\s*(.+?)\s*$")


def parse(text):
    out = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m and m.group(1) and m.group(2):
            out.append({"q": m.group(1).strip(), "a": m.group(2).strip()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--idx_file", default=None, help="json list of row indices (pilot sample) instead of a range")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max_tokens", type=int, default=400)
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
    print(f"[qgen] {a.data}: {len(todo)} images to do ({len(done)} done)", flush=True)
    if not todo:
        return 0
    tok = AutoTokenizer.from_pretrained(a.model)
    msgs = [{"role": "user", "content": VISION_SPAN + "\n" + PROMPT.format(n=a.n)}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("[qgen] prompt:", repr(prompt), flush=True)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    t0, n_done, n_q = time.time(), 0, 0
    with open(out, "a") as f:
        for b in range(0, len(todo), a.block):
            idx = todo[b: b + a.block]
            batch = ds.select(idx)
            reqs = [{"prompt": prompt, "multi_modal_data": {"image": r["image"].convert("RGB")}} for r in batch]
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for i, r, o in zip(idx, batch, outs):
                c = o.outputs[0]
                qa = parse(c.text)
                n_q += len(qa)
                f.write(json.dumps({"idx": i, "docid": r.get("docid"), "source": r.get("source"), "raw": c.text,
                                    "qa": qa, "n_tokens": len(c.token_ids), "finish": c.finish_reason}) + "\n")
            f.flush(); n_done += len(idx); dt = time.time() - t0
            print(f"[qgen] {n_done}/{len(todo)} in {dt:.0f}s ({n_done / dt:.1f} img/s), {n_q / max(1, n_done):.2f} "
                  f"questions per image; e.g. {outs[0].outputs[0].text[:160]!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
