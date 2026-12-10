"""Campaign qmem, probe R (no training; decides nothing, ranks the question rates BEFORE training — owner rule "probe
before training"): can the decoder read a QUESTION back from its own <MEM> slots, and from which question rate does
the wording go?

Model: the stage-2 start `expQ/rebuild/P/model` (its decoder was trained on autoencoding). For N questions spread over
each house eval set (documents, photos, text), the question is compressed ALONE through
MultimodalFineTuningCollator.query_chunks (the finetune's and the eval's own helper) at question rates 4 / 8 / 16 / 32,
and the decoder rebuilds it in the stage-2 AE format (<AE> <MEM>*n <bos> -> text, as scripts/probe_mem_recall.py's
`ae` arm), greedy. Plain-text control (the instrument's known-positive): the same decoder asked in its chat template
to repeat the question given in clear.
Scores per (set, rate): exact (normalised equality), content-word recall, number recall (tokens with a digit: which
number), character similarity (difflib), slots. Health (campaign_qmem/CAMPAIGN.md "Health per arm"): every generation
non-empty and the plain-text control reproduces the question exactly on >= 95% of rows.
Exit 0 = health OK, 3 = health FAIL (the probe ranks nothing then). Anything else = crash.

  python scripts/qmem/probe_question_ae.py --out expQ/qmem/probeR_<job> [--n 100] [--rates 4,8,16,32]
"""
import argparse, difflib, json, os, re, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
START = f"{ROOT}/expQ/rebuild/P/model"
PX = 1003520
SETS = [("documents", f"{ROOT}/eval_data/mm_docqa_1500_1m", 256),
        ("photos", f"{ROOT}/eval_data/mm_naturalqa_1500", 256),
        ("text", f"{ROOT}/eval_data/text_mrqa_ood_1500", 4096)]
STOP = set("a an the of in on at to for from by with and or is are was were be been what which who whom whose when "
           "where why how does do did this that these those it its as than there their his her they he she".split())
REPEAT = "Repeat the following question exactly, and output nothing else.\n\n"


def norm(s):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def words(s):
    return [w for w in norm(s).split() if w not in STOP]


def score(q, out):
    qw, ow = words(q), set(norm(out).split())
    nums = [w for w in norm(q).split() if any(c.isdigit() for c in w)]
    return {"exact": float(norm(q) == norm(out)),
            "word_recall": (sum(w in ow for w in qw) / len(qw)) if qw else None,
            "number_recall": (sum(w in ow for w in nums) / len(nums)) if nums else None,
            "char_ratio": difflib.SequenceMatcher(None, norm(q), norm(out)).ratio(),
            "empty": float(not out.strip())}


def mean(v):
    v = [x for x in v if x is not None]
    return round(statistics.mean(v), 4) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=START)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--rates", default="4,8,16,32")
    ap.add_argument("--max_new_tokens", type=int, default=96)
    a = ap.parse_args()
    rates = [int(x) for x in a.rates.split(",")]
    os.makedirs(a.out, exist_ok=True)

    import datasets
    import torch
    import eval_mm_docqa as E
    from pisco.model import PISCO
    from pisco.mm_utils import collate_compressor

    t0 = time.time()
    model = PISCO.from_pretrained(a.checkpoint, image_max_pixels=PX)
    model.to("cuda").eval()
    dtok = model.decoder_tokenizer
    eos = model.decoder_eos_ids()
    print(f"[probeR] loaded {a.checkpoint} in {time.time() - t0:.0f}s; compr_rate={model.compr_rate}", flush=True)

    @torch.inference_mode()
    def gen_embeds(emb, ids):
        ids = ids.to("cuda"); attn = torch.ones_like(ids)
        out = model.decoder.generate(inputs_embeds=model.replace_embeddings(emb, ids), attention_mask=attn,
                                     do_sample=False, top_p=None, max_new_tokens=a.max_new_tokens, eos_token_id=eos,
                                     **E._pos_kwargs(model, ids, attn))
        return dtok.batch_decode(out, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def gen_plain(q):
        p = dtok.apply_chat_template([{"role": "user", "content": REPEAT + q}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
        ids = dtok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        out = model.decoder.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, top_p=None,
                                     max_new_tokens=a.max_new_tokens, eos_token_id=eos)
        return dtok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)[0].strip()

    report, records = {"checkpoint": a.checkpoint, "n_per_set": a.n, "rates": rates}, []
    table = {}
    for name, path, cml in SETS:
        ds = datasets.load_from_disk(path)
        ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
        rows = ds.select([i * len(ds) // a.n for i in range(a.n)])
        colls = {R: E.make_collator(model, topk=4, compressor_max_length=cml, image_compr_rate=None,
                                    query_dependent=False, compress_query=True, query_compr_rate=R) for R in rates}
        per = {R: [] for R in rates}; per["plain"] = []
        t1 = time.time()
        for i, row in enumerate(rows):
            c = colls[rates[0]]
            q = c.clean_text(row["query"])
            rec = {"set": name, "query_id": row.get("query_id"), "source": row.get("source"), "query": q}
            for R in rates:
                qb, _ = colls[R].query_chunks(q)
                comp = {k: v.to("cuda") for k, v in collate_compressor([qb], colls[R], colls[R].vision_ids).items()}
                with torch.inference_mode():
                    emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"])
                assert emb.shape[0] == qb.total_mems, f"{emb.shape[0]} vectors for {qb.total_mems} <MEM>s"
                prompt = dtok.ae_token + dtok.mem_token * qb.total_mems + dtok.bos_token
                out = gen_embeds(emb, dtok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"])
                s = score(q, out); s["slots"] = qb.total_mems; s["q_tokens"] = len(qb.input_ids[0]) - qb.total_mems
                rec[f"r{R}"] = {"text": out, **s}; per[R].append(s)
            out = gen_plain(q)
            s = score(q, out); rec["plain"] = {"text": out, **s}; per["plain"].append(s)
            records.append(rec)
            if (i + 1) % 25 == 0:
                print(f"[probeR] {name} {i + 1}/{len(rows)} {time.time() - t1:.0f}s", flush=True)
        table[name] = {str(k): {"n": len(v), "exact": mean([x["exact"] for x in v]),
                                "word_recall": mean([x["word_recall"] for x in v]),
                                "number_recall": mean([x["number_recall"] for x in v]),
                                "n_with_numbers": sum(x["number_recall"] is not None for x in v),
                                "char_ratio": mean([x["char_ratio"] for x in v]),
                                "empty": int(sum(x["empty"] for x in v)),
                                "median_slots": statistics.median([x["slots"] for x in v]) if k != "plain" else None}
                       for k, v in per.items()}
        for k, v in table[name].items():
            print(f"[probeR] {name} rate {k}: {v}", flush=True)

    empty = sum(t[str(R)]["empty"] for t in table.values() for R in rates)
    plain_ok = {n: t["plain"]["exact"] for n, t in table.items()}
    health = empty == 0 and all(v is not None and v >= 0.95 for v in plain_ok.values())
    rank = sorted(rates, key=lambda R: -(table["documents"][str(R)]["word_recall"] or 0))
    report.update(table=table, health_ok=health, empty_generations=empty, plain_exact=plain_ok,
                  documents_rank_by_word_recall=rank)
    with open(os.path.join(a.out, "probeR.json"), "w") as f:
        json.dump({**report, "records": records}, f, indent=1, ensure_ascii=False)
    d = table["documents"]
    kv = " ".join(f"docs_exact_r{R}={d[str(R)]['exact']} docs_wrec_r{R}={d[str(R)]['word_recall']} "
                  f"docs_nrec_r{R}={d[str(R)]['number_recall']}" for R in rates)
    print(f"RESULT probeR health={'OK' if health else 'FAIL'} {kv} plain_exact_docs={plain_ok['documents']} "
          f"plain_exact_photos={plain_ok['photos']} plain_exact_text={plain_ok['text']} empty={empty} "
          f"rank={'>'.join(map(str, rank))}", flush=True)
    print(f"wrote {os.path.join(a.out, 'probeR.json')}")
    sys.exit(0 if health else 3)


if __name__ == "__main__":
    main()
