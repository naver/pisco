"""Stage-2 value task: dry run of pisco.mm_value_collator.MultimodalValuePretrainingCollator on the REAL tokenizers,
image processor, training sets and built targets (data/qgen/targets), before any training. CPU (SLURM), no weights.
Per set, --n rows spread evenly, batches of 8, first-shot task mix + a `val` share of --p_val. Checked on every val
row (exit 3 on any failure): the trained tokens decode to whole consecutive lines of that page's own target, then
the end-of-turn marker; one thinking block; the row is not cut by decoder_max_length; <MEM> counts agree (asserted
by the collator). Then rows with teacher_inputs=True (build_teacher_inputs asserts the answer tails coincide).
  cpu.sbatch scripts/qgen/dryrun_val.py --out expQ/qgen/dryrun_val.json
"""
import argparse, collections, json, os, sys, unicodedata
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = f"{ROOT}/expQ/rebuild/P/model"
T = f"{ROOT}/data/qgen/targets"
PATHS = [f"{T}/charts_table_verified.jsonl", f"{T}/pdfa_numbers.jsonl", f"{T}/pages_numbers.jsonl"]
SETS = [("charts", "data/firstshot_s2_charts"), ("pdf_pages", "data/firstshot_s2_pdfa"), ("new_pages", "data/firstshot_s2_pages"),
        ("photos", "data/firstshot_s2_photos")]
KW = dict(compressor_max_length=256, decoder_max_length=1024, ae_ratio=0.5, p_text=0.5, p_image_ae=0.2,
          p_image_cont=0.05, p_desc=0.15, p_find=0.1, ae_target_max_tokens=768, log_task_counts_every=0)


def q(v):
    v = sorted(v)
    return {"p10": int(v[len(v) // 10]), "p50": int(v[len(v) // 2]), "p90": int(v[9 * len(v) // 10]), "max": int(v[-1])} if v else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--n_teacher", type=int, default=64); ap.add_argument("--p_val", type=float, default=0.5)
    a = ap.parse_args()
    import datasets
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_value_collator import MultimodalValuePretrainingCollator
    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=1003520)
    mk = lambda **kw: MultimodalValuePretrainingCollator(  # noqa: E731
        compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate, image_processor=ip,
        p_val=a.p_val, val_paths=PATHS, **{**KW, **kw})
    coll = mk()
    end, think = coll._turn_end_text(), coll._think_text()
    res = {"collator_kwargs": {**KW, "p_val": a.p_val}, "task_mix": coll.task_probs, "sets": {}}
    bad, shown = [], set()
    np.random.seed(0)
    for name, path in SETS:
        d = datasets.load_from_disk(os.path.join(ROOT, path)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        idx = np.linspace(0, len(d) - 1, min(a.n, len(d))).astype(int)
        coll._task_counts = {}; coll._val_counts = {}
        targets, dec_len, n_val, windowed, cut = [], [], 0, 0, 0
        for s in range(0, len(idx), 8):
            ex = [d[int(i)] for i in idx[s:s + 8]]
            out = coll.torch_call(ex)
            ids, am, lab = out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"]
            dec_len += am.sum(1).tolist()
            for r, x in enumerate(ex):
                text = dtok.decode(ids[r][am[r] == 1].tolist())
                if "Markdown table" not in text and "that hold" not in text:
                    continue
                n_val += 1
                task, full_t = coll.values[str(x["docid"])]
                sup = dtok.decode(lab[r][lab[r] != -100].tolist())
                body = sup.rstrip()[: -len(end.strip())] if end.strip() and sup.rstrip().endswith(end.strip()) else None
                nfc = lambda t: unicodedata.normalize('NFC', t)      # the tokenizer normalises (U+2126 ohm -> U+03A9)  # noqa: E731
                lines = [nfc(v) for v in coll.clean_text(full_t).split("\n") if v.strip()]
                got = [nfc(v) for v in (body or "").split("\n") if v.strip()]
                k = lines.index(got[0]) if got and got[0] in lines else -1
                ok = body is not None and k >= 0 and got == lines[k: k + len(got)] and (task != "table" or k == 0)
                windowed += "starting after this line" in text; cut += "rows only" in text
                targets.append(int((lab[r] != -100).sum()))
                if not ok or text.count(think) != 1 or int(am[r].sum()) >= coll.decoder_max_length:
                    bad.append({"set": name, "docid": x["docid"], "task": task, "trained": sup[:300]})
                if task not in shown:
                    shown.add(task)
                    print(f"[dry] example ({name}, {task}, docid {x['docid']}):\n{text[-700:]}\n[dry] trained: {sup[:300]!r}")
        tasks = collections.Counter()
        for fam in coll._task_counts.values():
            tasks.update(fam)
        res["sets"][name] = {"rows": len(idx), "tasks": dict(tasks), "val_by_kind": dict(coll._val_counts),
                             "val_rows_checked": n_val, "number_lists_windowed": windowed, "tables_cut": cut,
                             "target_tokens_per_val_row": q(targets), "decoder_tokens_per_row": q(dec_len)}
        print(f"[dry] {name}: {json.dumps(res['sets'][name])}", flush=True)
    tc = mk(teacher_inputs=True, teacher_max_length=6144)
    d = datasets.load_from_disk(os.path.join(ROOT, SETS[0][1]))["train"]
    kd = 0
    for s in range(0, a.n_teacher, 8):
        kd += int(tc.torch_call([d[int(i)] for i in range(s * 50, s * 50 + 8)])["teacher_kd_rows"].sum())
    res["teacher_pass"] = {"rows": a.n_teacher, "kd_rows": kd, "val": dict(tc._val_counts)}
    print(f"[dry] teacher prompts: {res['teacher_pass']}")
    n_checked = sum(v["val_rows_checked"] for v in res["sets"].values())
    ok = not bad and n_checked > 0 and kd > 0
    res.update(bad_rows=bad[:20], n_bad_rows=len(bad), health="OK" if ok else "FAIL")
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[dry] val rows checked {n_checked}, bad {len(bad)} {bad[:3]}")
    print("HEALTH", res["health"]); sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
