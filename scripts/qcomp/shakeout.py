"""Campaign qcomp, feasibility gate G0: can query-dependent compression be compared at an equal slot budget?

Every page is built through MultimodalFineTuningCollator.example_chunks (the finetune's and the eval's own path) with
query_dependent False (control), True (the arm), and True with the question repeated 20x (known-positive control of
the counter). Measured (campaign_qcomp/CAMPAIGN.md, "Feasibility gate G0"):
  (a) plumbing: torch_call (which runs assert_consistent_n_mems) on every row with query_dependent=True, the decoder
      prompt fits the finetune's decoder_max_length, and one PISCO.compress forward on a mixed batch (one documents
      row + one photos row + one text row) returns one finite vector per <MEM>, both modes;
  (b) slot inflation per page = (slots QD - slots control) / slots control, median per set;
  (c) placement: image chunks -> share of <MEM>s whose compressor position id (model.compressor_position_ids, the
      spread layout) lies inside the box of the image's own <|image_pad|> position ids on all 3 axes; text chunks ->
      share of <MEM>s whose segment centre falls on the question prefix;
  (d) the counter's known-positive: question x20 must inflate documents by >= 20%.
Exit 0 = PASS (documents median inflation <= 5%, plumbing ok, image slots all inside the grid, known-positive ok);
3 = gate FAIL (documents > 5%: the campaign stops); 4 = instrument FAIL (known-positive < 20%: fix the counter);
5 = plumbing / placement failure. Anything else = crash.

  python scripts/qcomp/shakeout.py --out expQ/qcomp/g0_<job> [--n 20]
"""
import argparse, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
START = f"{ROOT}/expQ/rebuild/P/model"
# (name, path, compressor_max_length, decoder_max_length, gating)
SETS = [
    ("documents", f"{ROOT}/data/mm_ft_docpages_20k_1m_teacher", 256, 1024, True),
    ("photos", f"{ROOT}/data/mm_ft_natural_8k_teacher", 256, 1024, False),
    ("text", f"{ROOT}/eval_data/text_mrqa_ood_1500", 4096, 2048, False),
    ("documents_eval", f"{ROOT}/eval_data/mm_docqa_1500_1m", 256, 2048, False),   # the headline set, reported only
]
PASS_DOC, KNOWN_POS, REP = 0.05, 0.20, 20


def load(path, n):
    import datasets
    ds = datasets.load_from_disk(path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    idx = [i * len(ds) // n for i in range(n)]   # spread over the set (builds are grouped by source)
    return ds.select(idx), len(ds)


def pct(x):
    return round(100.0 * x, 2)


def summ(v):
    return {"n": len(v), "median": statistics.median(v), "mean": statistics.mean(v), "min": min(v), "max": max(v)} if v else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=START)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    from pisco.model import PISCO
    from pisco.mm_collator import MultimodalFineTuningCollator, _as_pil
    from pisco.mm_utils import collate_compressor

    t0 = time.time()
    model = PISCO.from_pretrained(a.checkpoint)
    model.to("cuda").eval()
    print(f"[g0] loaded {a.checkpoint} in {time.time() - t0:.0f}s; compr_rate={model.compr_rate} "
          f"layout={model.config.compressor_mem_layout} px={model.config.image_max_pixels}", flush=True)
    ctok = model.compressor_tokenizer
    mem_id = ctok.mem_token_id
    img_id = int(model.compressor.config.image_token_id)

    def coll(qd, cml, dml):
        return MultimodalFineTuningCollator(
            compressor_tokenizer=ctok, decoder_tokenizer=model.decoder_tokenizer, compr_rate=model.compr_rate,
            compressor_max_length=cml, decoder_max_length=dml, image_processor=model.image_processor,
            image_compr_rate=None, topk_docs=4, query_dependent=qd)

    def chunks(c, row, query):
        docs = [d if d else " " for d in row["docs"]]   # as scripts/eval_mm_docqa.py gen_pisco
        imgs = [_as_pil(x) for x in (row.get("doc_images") or [])]
        return c.example_chunks(docs, imgs, query)[0]

    def placement(c, batch):
        """Per chunk: (is_image, n_mem, n inside the image box | n on the prefix, prefix tokens)."""
        comp = collate_compressor([batch], c, c.vision_ids)
        comp = {k: v.to("cuda") for k, v in comp.items()}
        ids, am = comp["compressor_input_ids"], comp["compressor_attention_mask"]
        pos = model.compressor_position_ids(ids, am, comp)   # (3, B, L), the spread layout as compress runs it
        out = []
        for b in range(ids.shape[0]):
            mem = (ids[b] == mem_id) & am[b].bool()
            pads = (ids[b] == img_id) & am[b].bool()
            n = int(mem.sum())
            if bool(pads.any()):
                pm, pp = pos[:, b, mem], pos[:, b, pads]
                lo, hi = pp.min(1).values.unsqueeze(1), pp.max(1).values.unsqueeze(1)
                inside = int(((pm >= lo) & (pm <= hi)).all(0).sum())
                out.append({"image": True, "n_mem": n, "inside_grid": inside})
            else:
                out.append({"image": False, "n_mem": n, "pos": pos[0, b, mem].tolist(),
                            "p0": int(pos[0, b, am[b].bool() & ~mem].min())})
        return out

    report, per_set, fails = {"checkpoint": a.checkpoint, "n_per_set": a.n}, {}, []
    mixed_rows = {}
    for name, path, cml, dml, gating in SETS:
        rows, n_all = load(path, a.n)
        c0, c1 = coll(False, cml, dml), coll(True, cml, dml)
        inf, inf_rep, pages, img_in, img_tot, txt_on_prefix, txt_tot, dec_len = [], [], [], 0, 0, 0, 0, []
        plumb_err = []
        for i, row in enumerate(rows):
            q = c1.clean_text(row["query"])
            b0, b1 = chunks(c0, row, q), chunks(c1, row, q)
            b20 = chunks(c1, row, " ".join([q] * REP))
            assert len(b0.n_mems) == len(b1.n_mems) == len(b20.n_mems), "chunk count differs between modes"
            for j, (n0, n1, n20, im) in enumerate(zip(b0.n_mems, b1.n_mems, b20.n_mems, b1.is_image)):
                inf.append((n1 - n0) / n0); inf_rep.append((n20 - n0) / n0)
                pages.append({"row": i, "page": j, "image": bool(im), "slots_ctl": n0, "slots_qd": n1, "slots_qd_x20": n20})
            # (c) placement on the QD chunks
            pref = len(ctok("Query: " + q + "\n Document: ", add_special_tokens=False)["input_ids"])
            for p in placement(c1, b1):
                if p["image"]:
                    img_tot += p["n_mem"]; img_in += p["inside_grid"]
                else:
                    txt_tot += p["n_mem"]; txt_on_prefix += sum(1 for x in p["pos"] if x - p["p0"] < pref)
            # (a) the finetune's batch path (assert_consistent_n_mems inside), QD on
            try:
                ex = {"docs": row["docs"], "doc_images": row.get("doc_images") or [], "query": row["query"],
                      "mistral_label": row.get("mistral_label") or row.get("label") or "x"}
                if isinstance(ex["mistral_label"], list):
                    ex["mistral_label"] = ex["mistral_label"][0]
                out = c1.torch_call([ex])
                dec_len.append(int(out["decoder_attention_mask"].sum()))
            except Exception as e:   # noqa: BLE001
                plumb_err.append(f"row {i}: {type(e).__name__}: {e}"[:300])
            if i == 0:
                mixed_rows[name] = (c1, c0, row, q)
        s = {"rows_in_set": n_all, "pages": len(pages), "inflation": summ(inf), "inflation_x20": summ(inf_rep),
             "slots_per_page_ctl": statistics.mean(p["slots_ctl"] for p in pages),
             "slots_per_page_qd": statistics.mean(p["slots_qd"] for p in pages),
             "image_mems": img_tot, "image_mems_inside_grid": img_in,
             "text_mems": txt_tot, "text_mems_on_prefix": txt_on_prefix,
             "text_share_on_prefix": (txt_on_prefix / txt_tot) if txt_tot else None,
             "decoder_len_qd_max": max(dec_len) if dec_len else None, "decoder_max_length": dml,
             "torch_call_errors": plumb_err, "pages_detail": pages}
        per_set[name] = s
        print(f"[g0] {name}: {len(pages)} pages, slots/page ctl {s['slots_per_page_ctl']:.1f} qd {s['slots_per_page_qd']:.1f}, "
              f"inflation median {pct(s['inflation']['median'])}% (mean {pct(s['inflation']['mean'])}%, max "
              f"{pct(s['inflation']['max'])}%), x{REP} median {pct(s['inflation_x20']['median'])}%; image mems inside "
              f"grid {img_in}/{img_tot}; text mems on prefix {txt_on_prefix}/{txt_tot}; decoder len max "
              f"{s['decoder_len_qd_max']} / {dml}; torch_call errors {len(plumb_err)}", flush=True)
        if plumb_err:
            fails.append((5, f"{name}: torch_call failed on {len(plumb_err)} rows: {plumb_err[0]}"))
        if img_tot and img_in != img_tot:
            fails.append((5, f"{name}: {img_tot - img_in} image <MEM>s outside the image grid"))
        if gating and s["inflation"]["median"] > PASS_DOC:
            fails.append((3, f"{name}: median slot inflation {pct(s['inflation']['median'])}% > {pct(PASS_DOC)}%"))
        if gating and s["inflation_x20"]["median"] < KNOWN_POS:
            fails.append((4, f"{name}: known-positive x{REP} inflation {pct(s['inflation_x20']['median'])}% < {pct(KNOWN_POS)}%"))

    # (a) one compress forward on a mixed batch (documents + photos + text rows), both modes
    mixed = {}
    with torch.no_grad():
        for mode in ("qd", "ctl"):
            bs, c_ref = [], None
            for name in ("documents", "photos", "text"):
                c1, c0, row, q = mixed_rows[name]
                c = c1 if mode == "qd" else c0
                c_ref = c if c_ref is None else c_ref
                bs.append(chunks(c, row, q))
            comp = collate_compressor(bs, c_ref, c_ref.vision_ids)
            comp = {k: v.to("cuda") for k, v in comp.items()}
            torch.cuda.synchronize(); t = time.perf_counter()
            emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"],
                                 comp.get("pixel_values"), comp.get("image_grid_thw"), comp.get("mm_token_type_ids"))
            torch.cuda.synchronize()
            want = sum(b.total_mems for b in bs)
            ok = emb.shape[0] == want and bool(torch.isfinite(emb).all())
            mixed[mode] = {"rows": [b.total_mems for b in bs], "chunks": int(comp["compressor_input_ids"].shape[0]),
                           "len": int(comp["compressor_input_ids"].shape[1]), "mems": want, "out": list(emb.shape),
                           "finite": bool(torch.isfinite(emb).all()), "ok": ok, "secs": time.perf_counter() - t,
                           "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
            print(f"[g0] mixed compress {mode}: {mixed[mode]}", flush=True)
            if not ok:
                fails.append((5, f"mixed compress {mode}: {emb.shape[0]} vectors for {want} <MEM>s, finite={mixed[mode]['finite']}"))

    report["sets"] = per_set
    report["mixed_compress"] = mixed
    report["gpu"] = torch.cuda.get_device_name(0)
    rc = min(f[0] for f in fails) if fails else 0
    report["fails"] = [f[1] for f in fails]
    report["verdict"] = {0: "PASS", 3: "FAIL gate (documents > 5%)", 4: "FAIL instrument (known-positive)",
                         5: "FAIL plumbing/placement"}[rc]
    with open(os.path.join(a.out, "g0.json"), "w") as f:
        json.dump(report, f, indent=1)
    d, p, t = per_set["documents"], per_set["photos"], per_set["text"]
    print(f"RESULT g0 verdict={report['verdict'].split()[0]} infl_docs_med_pct={pct(d['inflation']['median'])} "
          f"infl_photos_med_pct={pct(p['inflation']['median'])} infl_text_med_pct={pct(t['inflation']['median'])} "
          f"infl_docs_x20_med_pct={pct(d['inflation_x20']['median'])} "
          f"infl_docs_eval_med_pct={pct(per_set['documents_eval']['inflation']['median'])} "
          f"slots_docs_ctl={d['slots_per_page_ctl']:.1f} slots_docs_qd={d['slots_per_page_qd']:.1f} "
          f"text_share_on_prefix_pct={pct(t['text_share_on_prefix'] or 0)} fails={len(fails)}", flush=True)
    for f_ in report["fails"]:
        print(f"FAIL {f_}")
    print(f"wrote {os.path.join(a.out, 'g0.json')}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
