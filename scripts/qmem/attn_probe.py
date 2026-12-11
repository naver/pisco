"""Campaign qmem, round 2 probe D4 (campaign_qmem/CAMPAIGN.md "Round 2"; inference only): does the question steer the
decoder's attention to the right page, when the question is plain text (control) vs <MEM> slots (arm Q)?

For each documents row the prompt is built exactly as the eval builds it (scripts/eval_mm_docqa.py gen_pisco:
MultimodalFineTuningCollator.example_chunks, then query_chunks when the question is compressed), compressed, and run
through ONE eager decoder forward. The vector read is the attention of the LAST prompt position (where the answer
starts) on every position, mean over every head of every full-attention layer (the recipe of
eval_mm_docqa.mem_attention). Per row and model:
  page_mass[j] = attention mass on page j's <MEM>s; gold_share = mass on the gold page(s) / mass on all pages;
  pick1 = the most-attended page is a gold page; chance = |gold pages| / pages;
  q_mass = mass on the question (its <MEM>s for arm Q, its tokens in the plain prompt); doc_mass = mass on all pages.
Paired per query_id: arm Q - control, 95% bootstrap CI (gold_share, q_mass, doc_mass) and exact McNemar (pick1).
Known positive (law): the control's pick1 - chance >= 15 pt, else D4 decides nothing (RESULT d4_known_positive).

  python scripts/qmem/attn_probe.py --out expQ/qmem/round2_<job>/d4 [--limit N]
"""
import argparse, json, math, os, random, re, statistics, sys, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
DATA = f"{ROOT}/eval_data/mm_docqa_1500_1m"
MODELS = [("ctrl", f"{ROOT}/expQ/rebuild/ft_P_s42/model", False),
          ("armq", f"{ROOT}/expQ/qmem/ft_qc_s42/model", True)]
PX = 1003520


def boot_ci(d, boot=2000, seed=0):
    rng, n = random.Random(seed), len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return ms[int(0.025 * boot)], ms[int(0.975 * boot) - 1]


def mcnemar(a, b):
    x = sum(1 for u, v in zip(a, b) if u and not v); y = sum(1 for u, v in zip(a, b) if v and not u)
    n, k = x + y, min(x, y)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return x, y, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: the first N rows")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import datasets
    import torch
    import eval_mm_docqa as E
    from pisco.model import PISCO
    from pisco.mm_utils import collate_compressor

    ds = datasets.load_from_disk(DATA)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))

    def attn_vector(model, emb, ids, attn):
        """eval_mm_docqa.mem_attention, returning the whole vector of the last prompt position (sums to 1)."""
        cfgs = {id(c): c for m in model.decoder.modules()
                if hasattr(c := getattr(m, "config", None), "_attn_implementation")}
        saved = [(c, "_attn_implementation_internal", c._attn_implementation_internal) for c in cfgs.values()] + \
                [(m, "rope_deltas", m.rope_deltas) for m in model.decoder.modules() if hasattr(m, "rope_deltas")]
        got = []
        hooks = [m.register_forward_hook(
                     lambda _m, _i, out: got.append(out[1][0, :, -1, :].float()) if out[1] is not None else None)
                 for m in model.decoder.modules() if type(m).__name__.endswith("Attention") and hasattr(m, "o_proj")]
        try:
            for c in cfgs.values():
                c._attn_implementation_internal = "eager"
            E._reset_rope_deltas(model.decoder)
            model.decoder(inputs_embeds=model.replace_embeddings(emb, ids), attention_mask=attn, logits_to_keep=1,
                          **E._pos_kwargs(model, ids, attn))
        finally:
            for obj, attr, val in saved:
                setattr(obj, attr, val)
            for h in hooks:
                h.remove()
        assert got, "no attention weights captured (eager attention not active?)"
        return torch.stack(got).mean((0, 1)).cpu(), len(got)

    per = {}
    for tag, path, qc in MODELS:
        t0 = time.time()
        model = PISCO.from_pretrained(path, image_max_pixels=PX)
        model.to("cuda").eval()
        dtok = model.decoder_tokenizer
        mem = dtok.mem_token
        coll = E.make_collator(model, topk=4, compressor_max_length=256, image_compr_rate=None, query_dependent=False,
                               compress_query=qc, query_compr_rate=None)
        print(f"[d4] {tag}: loaded {path} in {time.time() - t0:.0f}s, compress_query={qc}", flush=True)
        rows, n_layers = {}, None
        t1 = time.time()
        for i, row in enumerate(ds):
            docs = [d if d else " " for d in row["docs"]]
            imgs = list(row.get("doc_images") or [])
            query = coll.clean_text(row["query"])
            batch, background, _ = coll.example_chunks(docs, imgs, query)
            question, nq = query, 0
            if qc:
                qb, question = coll.query_chunks(query)
                batch.extend(qb); nq = qb.total_mems
            prompt = E._build_chat_prompt(dtok, background=background, question=question)
            enc = dtok(prompt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"].to("cuda"); attn = torch.ones_like(ids)
            counts = [len(m) // len(mem) for m in re.findall(r"Document \d+:((?:%s)*)" % re.escape(mem), background)]
            mem_pos = (ids[0] == dtok.mem_token_id).nonzero().squeeze(1).cpu()
            assert sum(counts) + nq == len(mem_pos) == batch.total_mems, (counts, nq, len(mem_pos), batch.total_mems)
            comp = {k: v.to("cuda") for k, v in collate_compressor([batch], coll, coll.vision_ids).items()}
            with torch.inference_mode():
                emb = E.compress_sliced(model, comp, batch.is_image)
                vec, n_layers = attn_vector(model, emb, ids, attn)
            off, page = 0, []
            for c in counts:
                page.append(float(vec[mem_pos[off:off + c]].sum())); off += c
            if qc:
                q_mass = float(vec[mem_pos[off:]].sum())
            else:   # the question's tokens in the plain prompt (character span -> token offsets)
                s = prompt.rfind("Question: " + question); assert s >= 0, "question not found in the prompt"
                s += len("Question: "); e = s + len(question)
                offs = enc["offset_mapping"][0].tolist()
                q_mass = float(sum(vec[t] for t, (u, v) in enumerate(offs) if v > s and u < e))
            gold = [g for g in (row.get("gold_positions") or []) if g < len(page)]
            dm = sum(page)
            rows[str(row["query_id"])] = {
                "source": row["source"], "n_pages": len(page), "gold": gold, "page_mass": [round(x, 6) for x in page],
                "doc_mass": dm, "q_mass": q_mass, "q_slots": nq,
                "gold_share": (sum(page[g] for g in gold) / dm) if (gold and dm > 0) else None,
                "pick1": float(max(range(len(page)), key=page.__getitem__) in gold) if gold else None,
                "chance": len(set(gold)) / len(page) if gold else None}
            if (i + 1) % 100 == 0:
                print(f"[d4] {tag} {i + 1}/{len(ds)} {time.time() - t1:.0f}s", flush=True)
        per[tag] = rows
        print(f"[d4] {tag}: {len(rows)} rows, {n_layers} full-attention layers averaged", flush=True)
        del model; torch.cuda.empty_cache()

    keys = [k for k in per["ctrl"] if k in per["armq"]
            and all(per[t][k][m] is not None for t in ("ctrl", "armq") for m in ("pick1", "gold_share"))]
    res = {"n": len(keys)}
    for tag in ("ctrl", "armq"):
        r = per[tag]
        for m in ("gold_share", "pick1", "q_mass", "doc_mass", "chance"):
            res[f"{tag}_{m}"] = round(statistics.mean(r[k][m] for k in keys), 4)
    for m in ("gold_share", "q_mass", "doc_mass"):
        d = [per["armq"][k][m] - per["ctrl"][k][m] for k in keys]
        lo, hi = boot_ci(d)
        res[f"diff_{m}"] = round(statistics.mean(d), 4); res[f"diff_{m}_lo"] = round(lo, 4); res[f"diff_{m}_hi"] = round(hi, 4)
    d = [per["armq"][k]["pick1"] - per["ctrl"][k]["pick1"] for k in keys]
    lo, hi = boot_ci(d)
    x, y, p = mcnemar([per["armq"][k]["pick1"] for k in keys], [per["ctrl"][k]["pick1"] for k in keys])
    res.update(diff_pick1=round(statistics.mean(d), 4), diff_pick1_lo=round(lo, 4), diff_pick1_hi=round(hi, 4),
               pick1_armq_only=x, pick1_ctrl_only=y, pick1_p=round(p, 5))
    res["d4_known_positive"] = int(res["ctrl_pick1"] - res["ctrl_chance"] >= 0.15)
    by_src = defaultdict(list)
    for k in keys:
        by_src[per["ctrl"][k]["source"]].append(k)
    for s, ks in sorted(by_src.items()):
        for tag in ("ctrl", "armq"):
            res[f"{tag}_pick1_{s}"] = round(statistics.mean(per[tag][k]["pick1"] for k in ks), 4)
    with open(os.path.join(a.out, "d4.json"), "w") as f:
        json.dump({"summary": res, "rows": per}, f, indent=1)
    print("RESULT d4 " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
