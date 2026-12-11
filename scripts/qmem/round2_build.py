"""Campaign qmem, round 2 (campaign_qmem/CAMPAIGN.md "Round 2", owner 2026-12-11), inference only: builds the probe
sets and runs the question readbacks. Nothing here trains; the sets are read by the shared eval_mm_4b.sh afterwards.

Sets: documents eval_data/mm_docqa_1500_1m (compressor_max_length 256), text eval_data/text_mrqa_ood_1500 (4096).
Phases (all by default; --phases to pick):
  swap  D1  <prefix>swapq_{docs,text}: every row's question replaced by another row's of the SAME source (fixed
            derangement, random.Random(0)), never a row that shares a page (md5 of the image bytes / of a non-empty
            document text) or the same question text; pages, answers, query_id unchanged. Permutation in
            <out>/swap_perm.json. No model.
  recon D2  every question compressed ALONE (MultimodalFineTuningCollator.query_chunks, the finetune's and the eval's
            helper) at question rates 8 and 32 by the START model expQ/rebuild/P/model and read back in the stage-2 AE
            format (<AE> <MEM>*n <bos> -> text, greedy; probe R's path, scripts/qmem/probe_question_ae.py);
            <prefix>reconq{8,32}_{docs,text} = the rows with the readback as the question. Rate 32 is the GRADED
            known positive (known_issues 2026-12-11): it must make the control drop, else D2 decides nothing.
  d3    D3  the same readback at rate 8 on probe R's 100 rows per set (i * len // 100) by arm Q
            expQ/qmem/ft_qc_s42/model and by the control expQ/rebuild/ft_P_s42/model (the start model's numbers are the
            recon readbacks of the same rows), each with the plain-text repeat control (health: >= 95% exact).
Also writes <out>/gold_positions.json ({set: {query_id: [gold page positions]}}) for the D5 cuts.
Exit 0 = every set written with the source's row count and query_ids (checked on reload); anything else = crash.
Health is reported, not an exit code (a failed D3 bar must not block the D1 / D2 reads): d3_<model>_<set>_ok = the
model's plain repeat >= 95% exact (else its D3 number decides nothing); d2_<set>_r<R>_empty = empty readbacks.
RESULT line for expmon.

  python scripts/qmem/round2_build.py --out expQ/qmem/round2_<job> [--prefix qmem_] [--limit N] [--phases swap,recon,d3]
"""
import argparse, collections, difflib, hashlib, json, os, random, re, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
START = f"{ROOT}/expQ/rebuild/P/model"
ARMQ = f"{ROOT}/expQ/qmem/ft_qc_s42/model"
CTRL = f"{ROOT}/expQ/rebuild/ft_P_s42/model"
PX = 1003520
SETS = [("docs", f"{ROOT}/eval_data/mm_docqa_1500_1m", 256),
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
    return {"exact": float(norm(q) == norm(out)),
            "word_recall": (sum(w in ow for w in qw) / len(qw)) if qw else None,
            "char_ratio": difflib.SequenceMatcher(None, norm(q), norm(out)).ratio(),
            "empty": float(not out.strip())}


def mean(v):
    v = [x for x in v if x is not None]
    return round(statistics.mean(v), 4) if v else None


def load_split(path):
    import datasets
    ds = datasets.load_from_disk(path)
    return ds["train"] if isinstance(ds, datasets.DatasetDict) else ds


def col(split, name):
    """One column as a plain list (no image decoding; datasets 4 returns a lazy Column)."""
    return list(split[name])


def row_ids(n, limit):
    """Rows used: all, or `limit` rows spread evenly over the set (every source present in a smoke)."""
    return list(range(n)) if not limit else sorted({i * n // limit for i in range(limit)})


def save_set(split, idx, queries, dest):
    """`split` restricted to `idx`, its question column replaced; DatasetDict({'train': ...}) like the source sets."""
    import datasets
    if os.path.exists(dest):
        raise FileExistsError(f"{dest} exists: never overwrite a set (rename it VOID_<name> first)")
    sub = split if len(idx) == len(split) else split.select(idx)
    assert len(queries) == len(sub)
    new = sub.remove_columns("query").add_column("query", queries)
    datasets.DatasetDict({"train": new}).save_to_disk(dest)
    back = load_split(dest)
    assert len(back) == len(sub) and col(back, "query_id") == col(sub, "query_id") and col(back, "query") == queries, dest
    return len(back)


def page_keys(split, idx):
    """Per row: the set of md5s of its pages (image bytes, or non-empty document text)."""
    imgs = split.data.column("doc_images")   # list<struct<bytes, path>>, never decoded
    docs = col(split, "docs")
    keys = []
    for i in idx:
        ks = set()
        for im in (imgs[i].as_py() or []):
            if im and im.get("bytes"):
                ks.add("img:" + hashlib.md5(im["bytes"]).hexdigest())
        for d in docs[i] or []:
            if d and d.strip():
                ks.add("txt:" + hashlib.md5(d.strip().encode()).hexdigest())
        keys.append(ks)
    return keys


def derange(idx, src, qs, keys, seed=0):
    """perm[p] = the position whose question row p receives: same source, not itself, no shared page, other text."""
    rng = random.Random(seed)
    ok = lambda p, k: p != k and src[p] == src[k] and norm(qs[p]) != norm(qs[k]) and not (keys[p] & keys[k])
    perm = list(range(len(idx)))
    groups = collections.defaultdict(list)
    for p in range(len(idx)):
        groups[src[p]].append(p)
    for g in groups.values():
        sh = g[:]; rng.shuffle(sh)
        for p, k in zip(g, sh):
            perm[p] = k
        for _ in range(20):   # repair: swap targets between two rows of the group until every row is valid
            bad = [p for p in g if not ok(p, perm[p])]
            if not bad:
                break
            for p in bad:
                if ok(p, perm[p]):
                    continue
                cands = g[:]; rng.shuffle(cands)
                for q in cands:
                    if ok(p, perm[q]) and ok(q, perm[p]):
                        perm[p], perm[q] = perm[q], perm[p]
                        break
    bad = [p for p in range(len(idx)) if not ok(p, perm[p])]
    assert not bad, f"{len(bad)} rows without a valid swap partner (first {bad[:5]})"
    assert sorted(perm) == list(range(len(idx))), "not a permutation"
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="qmem_")
    ap.add_argument("--limit", type=int, default=0, help="smoke: this many rows per set, spread evenly")
    ap.add_argument("--phases", default="swap,recon,d3")
    ap.add_argument("--rates", default="8,32")
    ap.add_argument("--n_d3", type=int, default=100)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    a = ap.parse_args()
    assert a.prefix.startswith("qmem_"), "sets of this campaign are eval_data/qmem_* only (CAMPAIGN.md Patchable)"
    phases = set(a.phases.split(","))
    rates = [int(x) for x in a.rates.split(",")]
    os.makedirs(a.out, exist_ok=True)
    res, report = {}, {"limit": a.limit, "prefix": a.prefix, "rates": rates}
    splits = {name: load_split(path) for name, path, _ in SETS}
    idxs = {name: row_ids(len(splits[name]), a.limit) for name in splits}
    cols = {name: {c: col(splits[name], c) for c in ("query", "source", "query_id", "gold_positions")} for name in splits}
    gold = {name: {str(cols[name]["query_id"][i]): list(cols[name]["gold_positions"][i] or []) for i in idxs[name]}
            for name in splits}
    json.dump(gold, open(os.path.join(a.out, "gold_positions.json"), "w"))

    # ---- D1: swapped questions (no model)
    if "swap" in phases:
        perms = {}
        for name, path, _ in SETS:
            sp, idx = splits[name], idxs[name]
            qs = [cols[name]["query"][i] for i in idx]
            src = [cols[name]["source"][i] for i in idx]
            keys = page_keys(sp, idx)
            perm = derange(idx, src, qs, keys)
            new_q = [qs[perm[p]] for p in range(len(idx))]
            n = save_set(sp, idx, new_q, f"{ROOT}/eval_data/{a.prefix}swapq_{name}")
            qid = cols[name]["query_id"]
            perms[name] = {str(qid[idx[p]]): str(qid[idx[perm[p]]]) for p in range(len(idx))}
            res[f"swap_{name}_rows"] = n
            print(f"[round2] D1 {name}: {n} rows swapped within source; e.g. {qs[0]!r} <- {new_q[0]!r}", flush=True)
        json.dump(perms, open(os.path.join(a.out, "swap_perm.json"), "w"), indent=1)

    if not ({"recon", "d3"} & phases):
        json.dump({**report, "result": res}, open(os.path.join(a.out, "round2_build.json"), "w"), indent=1)
        print("RESULT round2_build " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)
        return 0

    import torch
    import eval_mm_docqa as E
    from pisco.model import PISCO
    from pisco.mm_utils import collate_compressor

    def load(path):
        t0 = time.time()
        m = PISCO.from_pretrained(path, image_max_pixels=PX)
        m.to("cuda").eval()
        print(f"[round2] loaded {path} in {time.time() - t0:.0f}s; compr_rate={m.compr_rate}", flush=True)
        return m

    def readers(model):
        dtok, eos = model.decoder_tokenizer, model.decoder_eos_ids()

        @torch.inference_mode()
        def readback(coll, q):
            qb, _ = coll.query_chunks(q)
            comp = {k: v.to("cuda") for k, v in collate_compressor([qb], coll, coll.vision_ids).items()}
            emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"])
            assert emb.shape[0] == qb.total_mems, f"{emb.shape[0]} vectors for {qb.total_mems} <MEM>s"
            ids = dtok(dtok.ae_token + dtok.mem_token * qb.total_mems + dtok.bos_token, return_tensors="pt",
                       add_special_tokens=False)["input_ids"].to("cuda")
            attn = torch.ones_like(ids)
            out = model.decoder.generate(inputs_embeds=model.replace_embeddings(emb, ids), attention_mask=attn,
                                         do_sample=False, top_p=None, max_new_tokens=a.max_new_tokens, eos_token_id=eos,
                                         **E._pos_kwargs(model, ids, attn))
            return dtok.batch_decode(out, skip_special_tokens=True)[0].strip(), qb.total_mems

        @torch.inference_mode()
        def plain(q):
            p = dtok.apply_chat_template([{"role": "user", "content": REPEAT + q}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
            ids = dtok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
            out = model.decoder.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                         top_p=None, max_new_tokens=a.max_new_tokens, eos_token_id=eos)
            return dtok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)[0].strip()
        return readback, plain

    def colls(model, cml, rs):
        return {R: E.make_collator(model, topk=4, compressor_max_length=cml, image_compr_rate=None,
                                   query_dependent=False, compress_query=True, query_compr_rate=R) for R in rs}

    d3_rows = {name: set(row_ids(len(splits[name]), a.n_d3)) & set(idxs[name]) or set(idxs[name][:a.n_d3])
               for name in splits}
    d3 = collections.defaultdict(dict)   # d3[model][set] = summary
    records = []

    # ---- D2 (+ start model's D3): readback by the start model at rates 8 / 32, sets with the readback as question
    if "recon" in phases:
        model = load(START)
        readback, plain = readers(model)
        for name, path, cml in SETS:
            sp, idx = splits[name], idxs[name]
            cs = colls(model, cml, rates)
            outs = {R: [] for R in rates}
            per = {R: [] for R in rates}; d3s, d3p = [], []
            t1 = time.time()
            for k, i in enumerate(idx):
                q = cs[rates[0]].clean_text(cols[name]["query"][i])
                rec = {"phase": "recon", "set": name, "query_id": cols[name]["query_id"][i],
                       "source": cols[name]["source"][i], "query": q}
                for R in rates:
                    txt, n = readback(cs[R], q)
                    s = score(q, txt); s["slots"] = n
                    outs[R].append(txt); per[R].append(s); rec[f"r{R}"] = {"text": txt, **s}
                    if R == 8 and i in d3_rows[name]:
                        d3s.append(s)
                if i in d3_rows[name]:
                    pt = plain(q); ps = score(q, pt); d3p.append(ps); rec["plain"] = {"text": pt, **ps}
                records.append(rec)
                if (k + 1) % 100 == 0:
                    print(f"[round2] D2 {name} {k + 1}/{len(idx)} {time.time() - t1:.0f}s", flush=True)
            for R in rates:
                empty = sum(s["empty"] for s in per[R])
                res[f"d2_{name}_r{R}_exact"] = mean([s["exact"] for s in per[R]])
                res[f"d2_{name}_r{R}_wrec"] = mean([s["word_recall"] for s in per[R]])
                res[f"d2_{name}_r{R}_empty"] = int(empty)
                res[f"d2_{name}_r{R}_rows"] = save_set(sp, idx, outs[R], f"{ROOT}/eval_data/{a.prefix}reconq{R}_{name}")
            d3["start"][name] = {"n": len(d3s), "exact": mean([s["exact"] for s in d3s]),
                                 "word_recall": mean([s["word_recall"] for s in d3s]),
                                 "plain_exact": mean([s["exact"] for s in d3p])}
            print(f"[round2] D2 {name}: " + " ".join(f"{k}={v}" for k, v in res.items() if k.startswith(f"d2_{name}")),
                  flush=True)
        del model; torch.cuda.empty_cache()

    # ---- D3: readback at rate 8 by arm Q and by the control, on the same rows
    if "d3" in phases:
        for tag, path in (("armq", ARMQ), ("ctrl", CTRL)):
            model = load(path)
            readback, plain = readers(model)
            for name, _, cml in SETS:
                sp = splits[name]
                c = colls(model, cml, [8])[8]
                ss, ps = [], []
                for i in sorted(d3_rows[name]):
                    q = c.clean_text(cols[name]["query"][i])
                    txt, n = readback(c, q); s = score(q, txt); s["slots"] = n; ss.append(s)
                    pt = plain(q); p = score(q, pt); ps.append(p)
                    records.append({"phase": "d3", "model": tag, "set": name, "query_id": cols[name]["query_id"][i],
                                    "query": q, "r8": {"text": txt, **s}, "plain": {"text": pt, **p}})
                d3[tag][name] = {"n": len(ss), "exact": mean([s["exact"] for s in ss]),
                                 "word_recall": mean([s["word_recall"] for s in ss]),
                                 "plain_exact": mean([p["exact"] for p in ps])}
                print(f"[round2] D3 {tag} {name}: {d3[tag][name]}", flush=True)
            del model; torch.cuda.empty_cache()
    for tag, sets in d3.items():
        for name, v in sets.items():
            res[f"d3_{tag}_{name}_wrec"] = v["word_recall"]; res[f"d3_{tag}_{name}_exact"] = v["exact"]
            res[f"d3_{tag}_{name}_plain"] = v["plain_exact"]
            # per-model known positive: a model whose plain repeat misses 95% has a D3 number that decides nothing
            res[f"d3_{tag}_{name}_ok"] = int(v["plain_exact"] is not None and v["plain_exact"] >= 0.95)
    report.update(result=res, d3=d3)
    with open(os.path.join(a.out, "round2_build.json"), "w") as f:
        json.dump({**report, "records": records}, f, indent=1, ensure_ascii=False)
    print("RESULT round2_build " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
