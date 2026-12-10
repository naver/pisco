"""Campaign qmem, feasibility gate G0 (campaign_qmem/CAMPAIGN.md, "Feasibility gate G0"): can "the question as
slots" be compared with the plain-text question, the documents' slots untouched, on today's code?

20 rows (spread over each set: the sets are sorted by source) of the documents finetune set and of the three house
eval sets = 80 rows, built with MultimodalFineTuningCollator(compress_query False / True) on BOTH paths: the finetune
path (torch_call, pad to 64, as training) and the eval path (scripts/eval_mm_docqa.gen_pisco itself, stopped right
before its compress call; prompt and compressor tensors captured).
 (a) the documents' slots do not move: on both paths the documents' compressor rows are token for token the same with
     and without compress_query (pixels and grids too); the only new row is the question's own chunk (= the
     question's tokens + its <MEM>s); the QC prompt = the plain prompt with the question replaced by its <MEM>s.
 (b) training and eval build the same prompt: the eval's prompt == the finetune decoder input before the answer, token
     for token, every label before it masked; compressor rows / grids / pixels equal across the two paths;
     assert_consistent_n_mems passes (inside torch_call); the prompt fits (finetune rows <= 1,024 tokens, the
     finetune's decoder_max_length; eval rows <= 2,048, the eval's, which gen_pisco enforces); one PISCO.compress
     forward on a mixed batch (documents + photo + text eval row) returns one finite vector per <MEM>, QC on and off.
 (c) the rate axis: median question tokens and question slots per set at question rates 4 / 8 / 16 / 32.
 (d) known-positive of the counter: the question repeated 20x gives >= 10x its slots at rate 8 (median over the 40
     documents rows).
 (+) the question review's confound (known_issues.md row 1): finetune rows whose compressor batch is ONE row with
     pads (the leaking one-row path, CLAUDE.md one_row_pad_guard) without the question as slots and >= 2 rows with it.
Exit 0 = PASS; 3 = (a) FAIL (the campaign stops); 5 = (b) FAIL (stops); 4 = (d) instrument FAIL (fix the counter).
(c) never fails the job: fewer than 3 distinct documents medians stops arm Q2 only (printed). Anything else = crash.

  python scripts/qmem/g0_qslots.py --out expQ/qmem/g0_<job> [--n 20] [--n_pad 100]
"""
import argparse, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
CKPT = f"{ROOT}/expQ/rebuild/ft_P_s42/model"   # the seed-42 control: arm A's model, read as the eval reads it
PX = 1003520
# (name, path, compressor_max_length, decoder limit of its path, kind)
SETS = [
    ("documents_ft", f"{ROOT}/data/mm_ft_docpages_20k_1m_teacher", 256, 1024, "ft"),
    ("documents", f"{ROOT}/eval_data/mm_docqa_1500_1m", 256, 2048, "eval"),
    ("photos", f"{ROOT}/eval_data/mm_naturalqa_1500", 256, 2048, "eval"),
    ("text", f"{ROOT}/eval_data/text_mrqa_ood_1500", 4096, 2048, "eval"),
]
PAD_SET = ("photos_ft", f"{ROOT}/data/mm_ft_natural_8k_teacher", 256)
RATES, REP, KNOWN_POS, BIG = (4, 8, 16, 32), 20, 10.0, 16384


def load(path, n):
    import datasets
    ds = datasets.load_from_disk(path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    return ds.select([i * len(ds) // n for i in range(n)]), len(ds)


def label(row):
    lab = row.get("mistral_label") or row.get("answers") or "x"
    return lab[0] if isinstance(lab, list) else lab


def rows_of(ids, am):
    """Non-pad token lists of a (left-padded) compressor batch."""
    return [ids[b][am[b].bool()].tolist() for b in range(ids.shape[0])]


def med(v):
    return statistics.median(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n_pad", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    import eval_mm_docqa as E
    from pisco.model import PISCO
    from pisco.mm_collator import MultimodalFineTuningCollator
    from pisco.mm_utils import collate_compressor

    t0 = time.time()
    model = PISCO.from_pretrained(a.checkpoint, image_max_pixels=PX)   # as scripts/eval_mm_docqa.py loads it
    model.to("cuda").eval()
    ctok, dtok = model.compressor_tokenizer, model.decoder_tokenizer
    cmem, dmem = ctok.mem_token_id, dtok.mem_token_id
    print(f"[g0] loaded {a.checkpoint} in {time.time() - t0:.0f}s; compr_rate={model.compr_rate} "
          f"px={model.config.image_max_pixels}", flush=True)

    def ft_coll(qc, cml, rate=None):   # the finetune's collator (finetune_mm.yaml kwargs, pad 64), no truncation
        return MultimodalFineTuningCollator(
            compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=model.compr_rate, compressor_max_length=cml,
            decoder_max_length=BIG, image_processor=model.image_processor, image_compr_rate=None, topk_docs=4,
            compress_query=qc, query_compr_rate=rate)

    def ev_coll(qc, cml, rate=None):   # the eval's own constructor
        return E.make_collator(model, topk=4, compressor_max_length=cml, image_compr_rate=None, query_dependent=False,
                               chunk_docs=False, compress_query=qc, query_compr_rate=rate)

    # The eval path: gen_pisco itself, stopped at its compress call (module globals looked up at call time).
    class _Stop(Exception):
        pass
    cap, build0 = {}, E._build_chat_prompt

    def _build(tok, **kw):
        cap["prompt"] = build0(tok, **kw)
        return cap["prompt"]

    def _cs(_m, comp, is_image, slice_n=None):
        cap["comp"] = {k: v.detach().cpu() for k, v in comp.items()}
        raise _Stop
    E._build_chat_prompt, E.compress_sliced = _build, _cs

    def eval_path(coll, row, dml):
        cap.clear()
        try:
            E.gen_pisco(model, coll, row, device="cuda", decoder_max_length=dml, max_new_tokens=1)
        except _Stop:
            return cap["prompt"], cap["comp"], None
        except Exception as e:   # noqa: BLE001  (the eval's own prompt-length refusal lands here)
            return cap.get("prompt"), None, f"{type(e).__name__}: {e}"[:300]
        return cap.get("prompt"), None, "gen_pisco returned before compress"

    def ft_path(coll, row):
        ex = {"docs": row["docs"], "doc_images": row.get("doc_images") or [], "query": row["query"],
              "mistral_label": label(row)}
        return coll.torch_call([ex])   # assert_consistent_n_mems runs inside

    def same_images(c1, c2):
        if ("pixel_values" in c1) != ("pixel_values" in c2):
            return False
        if "pixel_values" not in c1:
            return True
        return bool(torch.equal(c1["pixel_values"].cpu(), c2["pixel_values"].cpu())
                    and torch.equal(c1["image_grid_thw"].cpu(), c2["image_grid_thw"].cpu()))

    report, per_set, fails, mixed_rows = {"checkpoint": a.checkpoint, "n_per_set": a.n, "px": PX}, {}, [], {}
    a_ok = b_ok = n_rows = 0
    for name, path, cml, dml, kind in SETS:
        rows, n_all = load(path, a.n)
        f0, f1, e0, e1 = ft_coll(False, cml), ft_coll(True, cml), ev_coll(False, cml), ev_coll(True, cml)
        ev_rate = {r: ev_coll(True, cml, r) for r in RATES}
        s = {"rows_in_set": n_all, "rows": [], "a_fail": [], "b_fail": []}
        for i, row in enumerate(rows):
            n_rows += 1
            q = e1.clean_text(row["query"])
            qb, qmems = e1.query_chunks(q)
            r = {"row": i, "query_id": row.get("query_id"), "source": row.get("source")}
            af, bf = [], []
            # ---- finetune path
            try:
                o0, o1 = ft_path(f0, row), ft_path(f1, row)
            except Exception as e:   # noqa: BLE001
                bf.append(f"torch_call: {type(e).__name__}: {e}"[:300]); o0 = o1 = None
            # ---- eval path
            p0, c0, err0 = eval_path(e0, row, dml)
            p1, c1, err1 = eval_path(e1, row, dml)
            for tag, err in (("eval ctl", err0), ("eval qc", err1)):
                if err:
                    bf.append(f"{tag}: {err}")
            if o0 is not None:
                R0 = rows_of(o0["compressor_input_ids"], o0["compressor_attention_mask"])
                R1 = rows_of(o1["compressor_input_ids"], o1["compressor_attention_mask"])
                # (a) on the finetune path
                if not (len(R1) == len(R0) + 1 and R1[:len(R0)] == R0 and R1[-1] == qb.input_ids[0]):
                    af.append(f"ft rows: ctl {len(R0)} qc {len(R1)}, doc rows equal {R1[:len(R0)] == R0}, "
                              f"question row equal {R1[-1] == qb.input_ids[0] if R1 else None}")
                if not same_images(o0, o1):
                    af.append("ft pixels / grids differ between ctl and qc")
                r["slots_docs"] = sum(x.count(cmem) for x in R0)
                r["slots_question"] = qb.total_mems
                ft_len = int(o1["decoder_attention_mask"].sum())
                r["ft_prompt_len_qc"], r["ft_prompt_len_ctl"] = ft_len, int(o0["decoder_attention_mask"].sum())
                if kind == "ft" and max(ft_len, r["ft_prompt_len_ctl"]) > dml:
                    bf.append(f"finetune prompt {max(ft_len, r['ft_prompt_len_ctl'])} tokens > {dml}")
                # the leaking one-row path (question review)
                r["ft_ctl_one_row_pads"] = bool(len(R0) == 1 and not bool(o0["compressor_attention_mask"].all()))
                r["ft_qc_rows"] = len(R1)
                # (b) eval prompt == finetune input before the answer, both modes
                for tag, o, p in (("ctl", o0, p0), ("qc", o1, p1)):
                    if p is None:
                        continue
                    am = o["decoder_attention_mask"][0].bool()
                    ids, lab = o["decoder_input_ids"][0][am].tolist(), o["labels"][0][am].tolist()
                    pe = dtok(p, add_special_tokens=False)["input_ids"]
                    n = len(pe)
                    ok = ids[:n] == pe and all(x == -100 for x in lab[:n]) and n < len(lab) and lab[n] != -100
                    if not ok:
                        k = next((k for k, (x, y) in enumerate(zip(ids, pe)) if x != y), min(n, len(ids)))
                        bf.append(f"{tag}: eval prompt ({n} tok) != finetune prefix at token {k}: eval "
                                  f"{dtok.decode(pe[max(0, k - 8):k + 8])!r} | ft {dtok.decode(ids[max(0, k - 8):k + 8])!r}")
                    if tag == "qc":
                        r["eval_prompt_len_qc"] = n
                # (b) compressor tensors equal across paths
                for tag, o, c in (("ctl", o0, c0), ("qc", o1, c1)):
                    if c is None:
                        continue
                    if rows_of(c["compressor_input_ids"], c["compressor_attention_mask"]) != \
                            rows_of(o["compressor_input_ids"], o["compressor_attention_mask"]) or not same_images(o, c):
                        bf.append(f"{tag}: eval compressor rows / pixels != finetune's")
            # (a) on the eval path + the prompt relation
            if c0 is not None and c1 is not None:
                E0 = rows_of(c0["compressor_input_ids"], c0["compressor_attention_mask"])
                E1 = rows_of(c1["compressor_input_ids"], c1["compressor_attention_mask"])
                if not (len(E1) == len(E0) + 1 and E1[:len(E0)] == E0 and E1[-1] == qb.input_ids[0]):
                    af.append(f"eval rows: ctl {len(E0)} qc {len(E1)}")
                if not same_images(c0, c1):
                    af.append("eval pixels / grids differ between ctl and qc")
                head, sep, tail = p0.rpartition(q)
                if not sep or head + qmems + tail != p1:
                    af.append("qc prompt != plain prompt with the question replaced by its <MEM>s")
                if p1.count(dtok.mem_token) != len([t for x in E1 for t in x if t == cmem]):
                    af.append("eval qc prompt <MEM> count != compressor <MEM> count")
            # (c) rate axis, (d) known positive
            r["q_tokens"] = len(qb.input_ids[0]) - qb.total_mems
            r["q_slots"] = {R: ev_rate[R].query_chunks(q)[0].total_mems for R in RATES}
            r["rate8_is_default"] = r["q_slots"][8] == qb.total_mems   # the rate knob reads what the default does
            rep = e1.query_chunks(" ".join([q] * REP))[0]
            r["q_slots_x20"], r["x20_cut"] = rep.total_mems, (len(rep.input_ids[0]) - rep.total_mems) >= cml
            r["x20_ratio"] = rep.total_mems / qb.total_mems
            if o0 is None:
                af.append("finetune path not built")
            if c0 is None or c1 is None:
                af.append("eval path not built")
            s["rows"].append(r)
            if af:
                s["a_fail"].append({"row": i, "why": af})
            else:
                a_ok += 1
            if bf:
                s["b_fail"].append({"row": i, "why": bf})
            else:
                b_ok += 1
            if i == 0 and kind == "eval":
                mixed_rows[name] = (e0, e1, row, q)
        rr = s["rows"]
        s["median_q_tokens"] = med([x["q_tokens"] for x in rr])
        s["median_q_slots"] = {R: med([x["q_slots"][R] for x in rr]) for R in RATES}
        s["median_x20_ratio"] = med([x["x20_ratio"] for x in rr])
        sd = sum(x.get("slots_docs", 0) for x in rr)
        s["slot_growth_pct_rate8"] = round(100.0 * sum(x["q_slots"][8] for x in rr) / sd, 3) if sd else None
        s["slots_docs_per_row"] = sd / len(rr) if rr else None
        s["one_row_pad_rows_ctl"] = sum(x.get("ft_ctl_one_row_pads", False) for x in rr)
        s["max_ft_prompt_len_qc"] = max((x.get("ft_prompt_len_qc", 0) for x in rr), default=None)
        s["max_eval_prompt_len_qc"] = max((x.get("eval_prompt_len_qc", 0) for x in rr), default=None)
        per_set[name] = s
        print(f"[g0] {name}: rows {len(rr)}, (a) fails {len(s['a_fail'])}, (b) fails {len(s['b_fail'])}; question "
              f"tokens median {s['median_q_tokens']}, slots median r4/8/16/32 {list(s['median_q_slots'].values())}, "
              f"x{REP} ratio median {s['median_x20_ratio']:.1f}; doc slots/row {s['slots_docs_per_row']}; growth "
              f"{s['slot_growth_pct_rate8']}%; prompt max ft {s['max_ft_prompt_len_qc']} eval "
              f"{s['max_eval_prompt_len_qc']}; one-row-pad rows {s['one_row_pad_rows_ctl']}", flush=True)
        for f_ in s["a_fail"][:3] + s["b_fail"][:3]:
            print(f"   {name} row {f_['row']}: {f_['why']}", flush=True)

    # (+) the one-row padding path on the finetune photo rows
    rows, n_all = load(PAD_SET[1], a.n_pad)
    f0, f1 = ft_coll(False, PAD_SET[2]), ft_coll(True, PAD_SET[2])
    leak, moved, qc_leak = 0, 0, 0
    for row in rows:
        o0, o1 = ft_path(f0, row), ft_path(f1, row)
        l0 = o0["compressor_input_ids"].shape[0] == 1 and not bool(o0["compressor_attention_mask"].all())
        l1 = o1["compressor_input_ids"].shape[0] == 1 and not bool(o1["compressor_attention_mask"].all())
        leak += l0; qc_leak += l1; moved += l0 and o1["compressor_input_ids"].shape[0] >= 2
    pad = {"set": PAD_SET[1], "rows_in_set": n_all, "rows": len(rows), "one_row_pads_ctl": leak,
           "one_row_pads_qc": qc_leak, "left_the_path_under_qc": moved,
           "documents_ft_one_row_pads_ctl": per_set["documents_ft"]["one_row_pad_rows_ctl"]}
    print(f"[g0] one-row padding path, finetune photo rows: {leak}/{len(rows)} without the question as slots, "
          f"{qc_leak}/{len(rows)} with it ({moved} left the path); documents finetune rows "
          f"{pad['documents_ft_one_row_pads_ctl']}/{a.n}", flush=True)

    # (b) one compress forward on a mixed batch, both modes
    mixed = {}
    with torch.no_grad():
        for mode in ("qc", "ctl"):
            bs = []
            for name in ("documents", "photos", "text"):
                e0, e1, row, q = mixed_rows[name]
                c = e1 if mode == "qc" else e0
                b = c.example_chunks([d if d else " " for d in row["docs"]], list(row.get("doc_images") or []), q)[0]
                if mode == "qc":
                    b.extend(c.query_chunks(q)[0])
                bs.append(b)
            cref = mixed_rows["documents"][1 if mode == "qc" else 0]
            comp = {k: v.to("cuda") for k, v in collate_compressor(bs, cref, cref.vision_ids).items()}
            emb = model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"],
                                 comp.get("pixel_values"), comp.get("image_grid_thw"), comp.get("mm_token_type_ids"))
            want = sum(b.total_mems for b in bs)
            mixed[mode] = {"mems": want, "out": list(emb.shape), "finite": bool(torch.isfinite(emb).all()),
                           "chunks": int(comp["compressor_input_ids"].shape[0]),
                           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            mixed[mode]["ok"] = emb.shape[0] == want and mixed[mode]["finite"]
            print(f"[g0] mixed compress {mode}: {mixed[mode]}", flush=True)
            if not mixed[mode]["ok"]:
                fails.append((5, f"mixed compress {mode}: {emb.shape[0]} vectors for {want} <MEM>s"))

    # verdicts
    if a_ok != n_rows:
        fails.append((3, f"(a) documents' slots moved on {n_rows - a_ok}/{n_rows} rows"))
    if b_ok != n_rows:
        fails.append((5, f"(b) train / eval prompt or plumbing differ on {n_rows - b_ok}/{n_rows} rows"))
    doc_ratio = med([x["x20_ratio"] for n_ in ("documents_ft", "documents") for x in per_set[n_]["rows"]])
    if doc_ratio < KNOWN_POS:
        fails.append((4, f"(d) known-positive: x{REP} gives {doc_ratio:.1f}x the slots < {KNOWN_POS}x"))
    bad_rate = sum(not x["rate8_is_default"] for s_ in per_set.values() for x in s_["rows"])
    if bad_rate:
        fails.append((4, f"(c) query_compr_rate=8 differs from the default on {bad_rate} rows"))
    doc_meds = [med([x["q_slots"][R] for n_ in ("documents_ft", "documents") for x in per_set[n_]["rows"]]) for R in RATES]
    rate_axis = len(set(doc_meds)) >= 3
    report.update(sets=per_set, pad_path=pad, mixed_compress=mixed, gpu=torch.cuda.get_device_name(0),
                  a_rows_ok=a_ok, b_rows_ok=b_ok, n_rows=n_rows, doc_x20_ratio_median=doc_ratio,
                  doc_q_slots_median_by_rate=dict(zip(RATES, doc_meds)), rate_axis_exists=rate_axis)
    rc = min(f[0] for f in fails) if fails else 0
    report["fails"] = [f[1] for f in fails]
    report["verdict"] = {0: "PASS", 3: "FAIL (a) slots not separable", 4: "FAIL (d) instrument",
                         5: "FAIL (b) train/eval prompt"}[rc]
    with open(os.path.join(a.out, "g0.json"), "w") as f:
        json.dump(report, f, indent=1)
    d = per_set["documents"]
    print(f"RESULT g0 verdict={report['verdict'].split()[0]} a_rows={a_ok}/{n_rows} b_rows={b_ok}/{n_rows} "
          f"docs_q_tokens_med={d['median_q_tokens']} docs_q_slots_r4={doc_meds[0]} docs_q_slots_r8={doc_meds[1]} "
          f"docs_q_slots_r16={doc_meds[2]} docs_q_slots_r32={doc_meds[3]} rate_axis={int(rate_axis)} "
          f"docs_growth_pct={d['slot_growth_pct_rate8']} text_growth_pct={per_set['text']['slot_growth_pct_rate8']} "
          f"photos_growth_pct={per_set['photos']['slot_growth_pct_rate8']} x20_ratio_med={doc_ratio:.1f} "
          f"photo_ft_one_row_pads={pad['one_row_pads_ctl']}/{pad['rows']} photo_ft_left_path={pad['left_the_path_under_qc']} "
          f"fails={len(fails)}", flush=True)
    for f_ in report["fails"]:
        print(f"FAIL {f_}")
    print(f"wrote {os.path.join(a.out, 'g0.json')}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
