"""Recovery probe (docs/latent_reasoning_review.md, shortlist rank 2; inference only, no training): can the current
model use a written REASONING CHAIN when the chain reaches the decoder as <MEM> slots instead of text?

Model: the reference finetune `expQ/ft_mm_4b_184778/model` (QA finetune, spread layout, rate 8). For each held-out
row (question, reasoning chain, gold answer) the chain is cut into pieces of <= --piece compressor tokens (line
boundaries when possible; the finetune saw 256-token text chunks) and given as "Document j:" in the finetune prompt.
Arms, all on the same decoder, paired per row:
  text    the full chain in clear                                  (ceiling)
  slots   the full chain as <MEM> slots (the existing compressor)  (the question)
  none    no chain at all                                          (floor)
  head    the first N text tokens of the chain, N = number of slots   (equal-token control)
  tail    the last  N text tokens of the chain                        (equal-token control; the end of a chain usually
                                                                       states the answer)
  text_p / slots_p   the chain WITHOUT its end (GSM8K: last step removed; Stratos: cut at the first line that holds
                     the gold answer): the answer needs one more step from the intermediate values, it cannot be copied
Scores per arm: NLL of the gold answer (teacher forced, mean per token) and greedy accuracy (GSM8K: last number of
the output == gold; Stratos: normalised gold string inside the output).
recovery = (none - slots) / (none - text), on mean NLL, bootstrap 95% CI over rows; same for the _p pair.
Go rule of the review: recovery > 0.5 AND slots beats both equal-token controls.
Health (the instrument's known-positive): text beats none on NLL and on accuracy in every set. Exit 0 = health OK,
3 = health FAIL (the probe says nothing then). Anything else = crash.

  python scripts/reason/recovery_probe.py --out expQ/reason/recovery_<job> [--n 500] [--sets gsm8k,stratos]
"""
import argparse, json, os, random, re, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
CKPT = f"{ROOT}/expQ/ft_mm_4b_184778/model"
SRC = f"{ROOT}/eval_data/reason_src"
ARMS = ["text", "slots", "none", "head", "tail", "text_p", "slots_p"]
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def num_norm(s):
    s = s.replace(",", "").strip().rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def str_norm(s):
    return re.sub(r"\s+", "", s.lower()).replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", "")


def load_gsm8k(n, seed):
    import pyarrow.parquet as pq
    rows = pq.read_table(f"{SRC}/gsm8k_test.parquet").to_pylist()
    out = []
    for i, r in enumerate(rows):
        chain, _, ans = r["answer"].rpartition("####")
        chain = re.sub(r"<<[^>]*>>", "", chain).strip()          # drop the calculator annotations
        lines = [l for l in chain.split("\n") if l.strip()]
        if len(lines) < 2 or not ans.strip():
            continue
        out.append({"id": f"gsm8k-{i}", "question": r["question"].strip(), "chain": "\n".join(lines),
                    "chain_p": "\n".join(lines[:-1]), "answer": num_norm(ans), "numeric": True})
    random.Random(seed).shuffle(out)
    return out[:n]


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1].strip() if depth == 0 else None


def load_stratos(n, seed, tok, max_chain_tokens):
    import pyarrow.parquet as pq
    rows = pq.read_table(f"{SRC}/stratos_train.parquet").to_pylist()
    random.Random(seed).shuffle(rows)
    out, seen = [], 0
    for i, r in enumerate(rows):
        conv = r["conversations"]
        q = next((c["value"] for c in conv if c["from"] in ("user", "human")), None)
        a = next((c["value"] for c in conv if c["from"] in ("assistant", "gpt")), None)
        if not q or not a or "<|begin_of_thought|>" not in a or "<|begin_of_solution|>" not in a:
            continue
        chain = a.split("<|begin_of_thought|>")[1].split("<|end_of_thought|>")[0].strip()
        sol = a.split("<|begin_of_solution|>")[1].split("<|end_of_solution|>")[0]
        ans = boxed(sol)
        if not ans or len(ans) > 24 or len(q) > 1500 or "```" in q:
            continue
        seen += 1
        if len(tok(chain, add_special_tokens=False)["input_ids"]) > max_chain_tokens:
            continue
        lines = [l for l in chain.split("\n") if l.strip()]
        key = str_norm(ans)
        first = next((k for k, l in enumerate(lines) if key in str_norm(l)), None)
        chain_p = "\n".join(lines[:first]) if first is not None and first >= 0.5 * len(lines) else None
        q = re.sub(r"^Return your final response within \\boxed\{\}\.\s*", "", q.strip())
        out.append({"id": f"stratos-{i}", "question": q, "chain": "\n".join(lines), "chain_p": chain_p,
                    "answer": ans, "numeric": bool(NUM.fullmatch(ans.replace(" ", "")))})
        if len(out) >= n:
            break
    print(f"[reason] stratos: kept {len(out)} of {seen} short-boxed-answer rows seen "
          f"(chain <= {max_chain_tokens} tokens)", flush=True)
    return out


def pieces(text, tok, piece):
    """The chain as documents of <= `piece` compressor tokens: whole lines when possible, a long line cut by tokens."""
    docs, cur, cur_n = [], [], 0
    for line in text.split("\n"):
        ids = tok(line, add_special_tokens=False)["input_ids"]
        if len(ids) > piece:
            if cur:
                docs.append("\n".join(cur)); cur, cur_n = [], 0
            docs.extend(tok.decode(ids[k:k + piece]) for k in range(0, len(ids), piece))
            continue
        if cur_n + len(ids) + 1 > piece:
            docs.append("\n".join(cur)); cur, cur_n = [], 0
        cur.append(line); cur_n += len(ids) + 1
    if cur:
        docs.append("\n".join(cur))
    return [d for d in docs if d.strip()]


def correct(row, out, set_name):
    if set_name == "gsm8k":
        nums = NUM.findall(out)
        return float(bool(nums) and num_norm(nums[-1]) == row["answer"])
    return float(str_norm(row["answer"]) in str_norm(out))


def boot_recovery(none, slots, text, B=2000, seed=0):
    rng, n, vals = random.Random(seed), len(none), []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        den = sum(none[i] - text[i] for i in idx)
        if den > 0:
            vals.append(sum(none[i] - slots[i] for i in idx) / den)
    vals.sort()
    return (round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals))], 3)) if vals else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--sets", default="gsm8k,stratos")
    ap.add_argument("--piece", type=int, default=224)
    ap.add_argument("--max_chain_tokens", type=int, default=2000)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    import torch.nn.functional as F
    import eval_mm_docqa as E
    from pisco.model import PISCO
    from pisco.mm_utils import collate_compressor

    t0 = time.time()
    model = PISCO.from_pretrained(a.checkpoint)
    model.to("cuda").eval()
    dtok, ctok = model.decoder_tokenizer, model.compressor_tokenizer
    eos = model.decoder_eos_ids()
    coll = E.make_collator(model, topk=64, compressor_max_length=256, image_compr_rate=None, query_dependent=False)
    print(f"[reason] loaded {a.checkpoint} in {time.time() - t0:.0f}s; compr_rate={model.compr_rate} "
          f"stride={getattr(model.config, 'mem_position_stride', 1)}", flush=True)

    @torch.inference_mode()
    def run(background, question, answer, emb=None):
        """(mean NLL of the answer tokens, greedy output) for one prompt; emb = the <MEM> vectors of the background."""
        prompt = E._build_chat_prompt(dtok, background=background, question=question)
        ids = dtok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        tgt = dtok(answer, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        full = torch.cat([ids, tgt], 1)

        def kw(x):
            attn = torch.ones_like(x)
            if emb is None:
                return {"input_ids": x, "attention_mask": attn}
            assert int((x == dtok.mem_token_id).sum()) == emb.shape[0], "<MEM> count != vectors"
            return {"inputs_embeds": model.replace_embeddings(emb, x), "attention_mask": attn,
                    **E._pos_kwargs(model, x, attn)}
        logits = model.decoder(**kw(full)).logits[0, ids.shape[1] - 1:-1].float()
        nll = F.cross_entropy(logits, tgt[0]).item()
        out = model.decoder.generate(**kw(ids), do_sample=False, top_p=None, max_new_tokens=a.max_new_tokens,
                                     eos_token_id=eos)
        if emb is None:
            out = out[:, ids.shape[1]:]
        return nll, dtok.batch_decode(out, skip_special_tokens=True)[0].strip(), int(ids.shape[1])

    @torch.inference_mode()
    def slots_of(docs):
        batch, bg_mem, bg_text = coll.example_chunks(docs, [], None)
        for d, n_ids in zip(docs, batch.input_ids):      # no silent truncation of a piece
            assert len(ctok(coll.clean_text(d), add_special_tokens=False)["input_ids"]) <= 256, "piece over 256 tokens"
        comp = {k: v.to("cuda") for k, v in collate_compressor([batch], coll, coll.vision_ids).items()}
        emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"])
        assert emb.shape[0] == batch.total_mems
        return emb, bg_mem, bg_text, batch.total_mems

    def clip(text, n, side):
        ids = dtok(text, add_special_tokens=False)["input_ids"]
        return dtok.decode(ids[:n] if side == "head" else ids[-n:])

    report = {"checkpoint": a.checkpoint, "n": a.n, "piece": a.piece, "sets": {}}
    health = True
    for name in a.sets.split(","):
        rows = load_gsm8k(a.n, a.seed) if name == "gsm8k" else load_stratos(a.n, a.seed, ctok, a.max_chain_tokens)
        recs, t1 = [], time.time()
        for i, row in enumerate(rows):
            q, ans = coll.clean_text(row["question"]), row["answer"]
            rec = {k: row[k] for k in ("id", "answer", "numeric")}
            docs = pieces(row["chain"], ctok, a.piece)
            emb, bg_mem, bg_text, n_slots = slots_of(docs)
            chain_clean = "\n".join(coll.clean_text(d) for d in docs)
            rec.update(n_slots=n_slots, docs=len(docs), chain_tokens=len(dtok(chain_clean, add_special_tokens=False)["input_ids"]))
            todo = {"text": (bg_text, None), "slots": (bg_mem, emb), "none": ("", None),
                    "head": ("Document 0:" + clip(chain_clean, n_slots, "head"), None),
                    "tail": ("Document 0:" + clip(chain_clean, n_slots, "tail"), None)}
            if row["chain_p"] and row["chain_p"].strip():
                docs_p = pieces(row["chain_p"], ctok, a.piece)
                emb_p, bg_mem_p, bg_text_p, n_p = slots_of(docs_p)
                todo.update(text_p=(bg_text_p, None), slots_p=(bg_mem_p, emb_p)); rec["slots_p_n"] = n_p
            for arm, (bg, e) in todo.items():
                nll, out, plen = run(bg, q, ans, e)
                rec[arm] = {"nll": round(nll, 4), "out": out, "acc": correct(row, out, name), "prompt_tokens": plen}
            recs.append(rec)
            if (i + 1) % 25 == 0 or i == 0:
                print(f"[reason] {name} {i + 1}/{len(rows)} {time.time() - t1:.0f}s  " +
                      " ".join(f"{k}={rec[k]['nll']:.2f}" for k in ARMS if k in rec), flush=True)

        def summ(sub, tag):
            if not sub:
                return None
            s = {"n": len(sub), "median_slots": statistics.median(r["n_slots"] for r in sub),
                 "median_chain_tokens": statistics.median(r["chain_tokens"] for r in sub)}
            for arm in ARMS:
                have = [r for r in sub if arm in r]
                if have:
                    s[arm] = {"n": len(have), "nll": round(statistics.mean(r[arm]["nll"] for r in have), 4),
                              "acc": round(statistics.mean(r[arm]["acc"] for r in have), 4)}
            for sl, tx, key in (("slots", "text", "recovery"), ("slots_p", "text_p", "recovery_p")):
                have = [r for r in sub if sl in r]
                if not have:
                    continue
                no, s_, t_ = ([r[k]["nll"] for r in have] for k in ("none", sl, tx))
                den = sum(no) - sum(t_)
                s[key] = round((sum(no) - sum(s_)) / den, 3) if den > 0 else None
                s[key + "_ci"] = boot_recovery(no, s_, t_)
                s[key + "_n"] = len(have)
            print(f"[reason] {name} {tag}: {json.dumps(s)}", flush=True)
            return s

        res = {"all": summ(recs, "all"), "numeric": summ([r for r in recs if r["numeric"]], "numeric answers"),
               "non_numeric": summ([r for r in recs if not r["numeric"]], "non-numeric answers")}
        al = res["all"]
        ok = al["text"]["nll"] < al["none"]["nll"] and al["text"]["acc"] > al["none"]["acc"]
        go = bool(al.get("recovery") is not None and al["recovery"] > 0.5
                  and al["slots"]["nll"] < min(al["head"]["nll"], al["tail"]["nll"]))
        res.update(health_ok=ok, go=go)
        health &= ok
        report["sets"][name] = res
        with open(os.path.join(a.out, f"records_{name}.json"), "w") as f:
            json.dump(recs, f, indent=1, ensure_ascii=False)
        with open(os.path.join(a.out, "recovery.json"), "w") as f:
            json.dump(report, f, indent=1)

    kv = []
    for name, res in report["sets"].items():
        al = res["all"]
        kv.append(f"{name}_n={al['n']} {name}_slots_med={al['median_slots']} " +
                  " ".join(f"{name}_{arm}_nll={al[arm]['nll']} {name}_{arm}_acc={al[arm]['acc']}" for arm in ARMS if arm in al) +
                  f" {name}_recovery={al.get('recovery')} {name}_recovery_p={al.get('recovery_p')} {name}_go={int(res['go'])}")
    print(f"RESULT recovery health={'OK' if health else 'FAIL'} " + " ".join(kv), flush=True)
    print(f"wrote {os.path.join(a.out, 'recovery.json')}")
    sys.exit(0 if health else 3)


if __name__ == "__main__":
    main()
