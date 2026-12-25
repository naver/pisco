"""Campaign textslots: the question finetune's document rows with, per page, its image THEN its transcription.

Port of the `imgtext` row format of scripts/slotcheck/build_text_sets.py (lines 138-140: docs ["", t0, "", t1, …],
doc_images [page0, None, page1, None, …], gold page g -> positions 2g and 2g + 1) to the finetune set. CPU (SLURM).

  --src   the finetune document rows (data/mm_ft_docpages_20k_1m_teacher); only the first --topk pages of a row are
          kept (4 = the finetune's topk_docs, so the pages are those the reference finetune trains on)
  --tx    JSONL files of scripts/textslots/transcribe_ft_vllm.py (glob); a page is found by its `page_key`
  --shuffle_text   the wrong-words twin (arm N): every page gets the transcription of ANOTHER page (one fixed
          rotation of the shuffled list of distinct pages), same row format and nearly the same slot count
  Every other column is copied as is (query, mistral_label, answers, source, query_id, gold_label).

Audit, every row through the finetune's own collator (MultimodalFineTuningCollator, topk_docs 8, chunk_docs true,
compressor_max_length 256, nothing cut): decoder tokens (prompt + label), <MEM>s per row. Writes <out>/stats.json and
<out>/dml.txt = the largest decoder length rounded up to a multiple of 64 (the finetune's decoder_max_length: the
training collator cuts silently above it, so it must cover every row). Exit 4 on a failed health check: a page
without transcription, rows != expected, more than 2% empty transcriptions.

  python -u scripts/textslots/build_ft_imgtext.py --tx 'expQ/textslots/tx_ft/part_*.jsonl' --out data/textslots_ft_imgtext_20k
  python -u scripts/textslots/build_ft_imgtext.py --tx … --out data/textslots_ft_wrongtext_20k --shuffle_text
"""
import argparse, collections, glob, hashlib, json, os, pathlib, random, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
MODEL = str(ROOT / "expQ/rebuild/P/model")     # the finetune's start model: its tokenizers and image settings
PX = 1003520
_C = {}


def log(*a):
    print(f"[imgtext {time.strftime('%H:%M:%S')}]", *a, flush=True)


def page_key(img):   # = scripts/slotcheck/transcribe_pages.py page_key = scripts/textslots/transcribe_ft_vllm.py
    img = img.convert("RGB")
    return hashlib.md5(img.tobytes()).hexdigest()[:16] + f"_{img.size[0]}x{img.size[1]}"


def _keys(row, topk=4):
    return {"keys": [page_key(im) for im in (row["doc_images"] or [])[:topk] if im is not None]}


def _audit(row):
    if not _C:
        from pisco.model import PISCO, PISCOConfig
        from pisco.mm_utils import load_image_processor
        from pisco.mm_collator import MultimodalFineTuningCollator
        cfg = PISCOConfig.from_pretrained(MODEL)
        cfg.compressor_model_name = f"{MODEL}/compressor"; cfg.decoder_model_name = MODEL
        ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
        ip = load_image_processor(f"{MODEL}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
        _C["coll"] = MultimodalFineTuningCollator(
            compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate, compressor_max_length=256,
            decoder_max_length=16384, image_processor=ip, image_compr_rate=None, topk_docs=8, query_dependent=False,
            pad_to_multiple_of=None, chunk_docs=True)
        _C["mem"] = dtok.convert_tokens_to_ids(dtok.mem_token)
    out = _C["coll"].torch_call([row])
    ids = out["decoder_input_ids"][0]
    return {"dec_len": int(out["decoder_attention_mask"][0].sum()), "n_mem": int((ids == _C["mem"]).sum()),
            "chunks": int(out["compressor_input_ids"].shape[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/mm_ft_docpages_20k_1m_teacher"))
    ap.add_argument("--tx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--shuffle_text", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_proc", type=int, default=8)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    import datasets
    from mm_data_utils import ShardWriter
    tx = {}
    files = sorted(glob.glob(a.tx))
    for f in files:
        for line in open(f):
            r = json.loads(line); tx.setdefault(r["key"], r["text"])
    log(f"{len(tx)} transcribed pages from {len(files)} files")
    ds = datasets.load_from_disk(a.src); ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))
    keys = ds.select_columns(["doc_images"]).map(_keys, fn_kwargs={"topk": a.topk}, num_proc=a.num_proc,
                                                 remove_columns=["doc_images"], desc="page keys")["keys"]
    fails = []
    miss = sorted({k for ks in keys for k in ks if k not in tx})
    if miss:
        fails.append(f"{len(miss)} pages without transcription, e.g. {miss[:3]}")
    text_of = dict(tx)
    same_row = 0
    if a.shuffle_text:
        order = sorted({k for ks in keys for k in ks if k in tx}); random.Random(a.seed).shuffle(order)
        text_of = {k: tx[order[(i + 1) % len(order)]] for i, k in enumerate(order)}
        donor = {k: order[(i + 1) % len(order)] for i, k in enumerate(order)}
        same_row = sum(1 for ks in keys for k in ks if donor.get(k) in ks)
        log(f"wrong-words twin: {len(order)} distinct pages rotated; {same_row} pages got the text of a page of their own row")
    raw = ds.cast_column("doc_images", datasets.Sequence(datasets.Image(decode=False)))
    # decode=False is for READING the stored bytes only. The written set declares the default Image() like the source
    # and the photo set, or datasets refuses to concatenate them in pisco/train.py (job 205247).
    out_features = datasets.Features({**raw.features, "doc_images": datasets.Sequence(datasets.Image())})
    w = ShardWriter(a.out, out_features, shard_size=1000)
    st = collections.Counter()
    for i in range(len(raw)):
        r = raw[i]; ks = keys[i]
        imgs = [b for b in (r["doc_images"] or [])[: a.topk] if b is not None]
        if len(imgs) != len(ks) or any(k not in text_of for k in ks):
            st["rows_skipped"] += 1; continue
        d2, i2 = [], []
        for k, b in zip(ks, imgs):
            t = text_of[k]; st["pages"] += 1; st["empty_text"] += not t.strip()
            d2 += ["", t]; i2 += [b, None]
        gold = [int(g) for g in (r.get("gold_positions") or []) if int(g) < len(ks)]
        w.add(dict(r, docs=d2, doc_images=i2, gold_positions=sorted([2 * g for g in gold] + [2 * g + 1 for g in gold])))
        st["rows"] += 1
    w.finalize()
    if st["rows"] != len(ds):
        fails.append(f"{st['rows']} rows written of {len(ds)}")
    if st["empty_text"] > 0.02 * max(st["pages"], 1):
        fails.append(f"{st['empty_text']} empty transcriptions of {st['pages']} pages")
    out = datasets.load_from_disk(a.out)["train"]
    au = out.map(_audit, num_proc=a.num_proc, remove_columns=out.column_names, desc="collator audit")
    dl, nm = sorted(au["dec_len"]), sorted(au["n_mem"])
    q = lambda v, p: int(v[min(len(v) - 1, int(p * len(v)))])
    dml = (dl[-1] + 63) // 64 * 64
    stats = {"rows": st["rows"], "pages": st["pages"], "empty_text": st["empty_text"], "rows_skipped": st["rows_skipped"],
             "shuffle_text": a.shuffle_text, "pages_with_text_of_own_row": same_row, "topk": a.topk, "src": a.src,
             "decoder_tokens": {"p50": q(dl, .5), "p90": q(dl, .9), "p99": q(dl, .99), "max": dl[-1]},
             "mems_per_row": {"mean": round(sum(nm) / len(nm), 1), "p50": q(nm, .5), "max": nm[-1]},
             "compressor_chunks_per_row_mean": round(sum(au["chunks"]) / len(au), 2), "decoder_max_length": dml,
             "fails": fails}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    open(os.path.join(a.out, "dml.txt"), "w").write(str(dml))
    log(json.dumps(stats))
    log("HEALTH " + ("OK" if not fails else "FAIL: " + "; ".join(fails)))
    sys.exit(0 if not fails else 4)


if __name__ == "__main__":
    main()
