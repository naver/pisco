"""Question data, check pass: does each generated question NEED its image? The uncompressed Qwen3.5-4B answers every
question twice, greedy, brief: WITH the image and WITHOUT it (vLLM env). A question is KEPT when the with-image answer
agrees with the generated answer and the without-image answer does not ("grounded"). Agreement = normalised
containment either way, or token F1 >= .5 (a judge pass can replace this later).

In: the JSONL of gen_questions_vllm.py and its datasets dir. Out: <out>.jsonl, one line per question
{"idx","docid","source","k","q","a","with","without","agree_with","agree_without","keep"}, then a per-source summary.
  python scripts/qgen/check_questions_vllm.py --data data/firstshot_s2_pdfa --gen data/qgen/pilot/pdfa.jsonl \
      --out data/qgen/pilot/pdfa_checked.jsonl
"""
import argparse, collections, json, re, sys, time

VISION_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
SYS = "Answer the question as briefly as possible."
NORM = lambda s: " ".join(re.sub(r"[^a-z0-9.% ]+", " ", (s or "").lower()).split())


def agree(pred, gold):
    p, g = NORM(pred), NORM(gold)
    if not p or not g:
        return False
    if g in p or p in g:
        return True
    pt, gt = p.split(), g.split()
    common = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if not common:
        return False
    pr, rc = common / len(pt), common / len(gt)
    return 2 * pr * rc / (pr + rc) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--gen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--max_tokens", type=int, default=32)
    ap.add_argument("--block", type=int, default=256); ap.add_argument("--gpu_mem", type=float, default=0.88)
    a = ap.parse_args()
    import datasets
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ds = datasets.load_from_disk(a.data); ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    gen = [json.loads(l) for l in open(a.gen)]
    items = [(g, k, qa) for g in gen for k, qa in enumerate(g["qa"])]
    tok = AutoTokenizer.from_pretrained(a.model)
    def prompt(q, img):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": (VISION_SPAN + "\n" if img else "") + q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    stats = collections.defaultdict(collections.Counter)
    t0 = time.time()
    with open(a.out, "w") as f:
        for b in range(0, len(items), a.block):
            chunk = items[b: b + a.block]
            imgs = {g["idx"]: ds[g["idx"]]["image"].convert("RGB") for g, _, _ in chunk}
            w = llm.generate([{"prompt": prompt(qa["q"], True), "multi_modal_data": {"image": imgs[g["idx"]]}}
                              for g, _, qa in chunk], sp, use_tqdm=False)
            wo = llm.generate([prompt(qa["q"], False) for _, _, qa in chunk], sp, use_tqdm=False)
            for (g, k, qa), o1, o2 in zip(chunk, w, wo):
                a1, a2 = o1.outputs[0].text.strip(), o2.outputs[0].text.strip()
                ag1, ag2 = agree(a1, qa["a"]), agree(a2, qa["a"])
                keep = ag1 and not ag2
                s = stats[g.get("source") or "?"]
                s["questions"] += 1; s["agree_with"] += ag1; s["agree_without"] += ag2; s["keep"] += keep
                f.write(json.dumps({"idx": g["idx"], "docid": g.get("docid"), "source": g.get("source"), "k": k,
                                    "q": qa["q"], "a": qa["a"], "with": a1, "without": a2, "agree_with": ag1,
                                    "agree_without": ag2, "keep": keep}) + "\n")
            print(f"[check] {min(b + a.block, len(items))}/{len(items)} questions, {time.time() - t0:.0f}s", flush=True)
    imgs_with_q = collections.Counter(g.get("source") or "?" for g in gen if g["qa"])
    for src, s in sorted(stats.items()):
        n = s["questions"]
        print(f"SUMMARY {src}: images {sum(1 for g in gen if (g.get('source') or '?') == src)} "
              f"(with >= 1 parsed question {imgs_with_q[src]}), questions {n}, with-image agrees {s['agree_with'] / n:.2f}, "
              f"without-image agrees {s['agree_without'] / n:.2f}, KEPT {s['keep'] / n:.2f} ({s['keep']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
