"""Stage-2 QA task: dry run of pisco.mm_qa_collator.MultimodalQAPretrainingCollator on the REAL tokenizers, image
processor and training sets, before any training. CPU (SLURM), no model weights.

For every image set, --n rows spread evenly over the rows training takes, batches of 8, with the first-shot stage-2
task mix and a `qa` share of --p_qa. Checked on every qa row (exit 3 on any failure):
  - the target tokens decode to answers of that page's own questions, each followed by the end-of-turn marker;
  - every answer is preceded by the template's empty thinking block (as at inference);
  - nothing else is a target; the row is not cut by decoder_max_length; the <MEM> counts agree (the collator asserts).
Counted per set: tasks drawn, qa rows that fell back (no question), questions per qa row, target tokens per qa row,
decoder tokens per row. Then --n_teacher rows with teacher_inputs=True (the KL prompts: build_teacher_inputs asserts
that the answer tails coincide), and one printed example.
Also reported (decides nothing here): whether the chat prefix the PARENT uses to mask `desc` / `find` rows (a
generation prompt with enable_thinking=False) is a prefix of the full chat text.
  python -u scripts/qgen/dryrun_qa.py --qa data/qgen/merged/qa.jsonl --out expQ/qgen/dryrun_qa.json
"""
import argparse, collections, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = f"{ROOT}/expQ/rebuild/P/model"
PX = 1003520
SETS = [("pdf_pages", "data/firstshot_s2_pdfa", None), ("wiki_screenshots", "data/firstshot_wiki_desc", None),
        ("photos", "data/firstshot_s2_photos", None), ("new_pages", "data/firstshot_s2_pages", None),
        ("charts", "data/firstshot_s2_charts", None), ("nav_frames", "data/nav_pretrain_desc", 5000)]
KW = dict(compressor_max_length=256, decoder_max_length=1024, ae_ratio=0.5, p_text=0.5, p_image_ae=0.2,
          p_image_cont=0.05, p_desc=0.15, p_find=0.1, ae_target_max_tokens=768, log_task_counts_every=0)


def stats(v):
    v = sorted(v)
    return {"p10": int(v[len(v) // 10]), "p50": int(v[len(v) // 2]), "p90": int(v[9 * len(v) // 10]),
            "max": int(v[-1])} if v else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--n_teacher", type=int, default=64)
    ap.add_argument("--p_qa", type=float, default=0.5)
    a = ap.parse_args()
    import datasets
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_utils import load_image_processor
    from pisco.mm_qa_collator import MultimodalQAPretrainingCollator
    cfg = PISCOConfig.from_pretrained(R)
    cfg.compressor_model_name = f"{R}/compressor"; cfg.decoder_model_name = R
    ctok = PISCO.create_compressor_tokenizer(None, cfg); dtok = PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{R}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
    mk = lambda **kw: MultimodalQAPretrainingCollator(  # noqa: E731
        compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate, image_processor=ip,
        p_qa=a.p_qa, qa_path=a.qa, **{**KW, **kw})
    coll = mk()
    end = coll._turn_end_text(); think = coll._think_text()
    res = {"collator_kwargs": {**KW, "p_qa": a.p_qa}, "qa": a.qa, "turn_end": end, "think": think, "task_mix": coll.task_probs,
           "sets": {}}
    print(f"[dry] end of an assistant turn in this template: {end!r}")

    # the parent's prefix-length masking of desc / find rows, on this template (reported only)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "ANS"}]
    full = dtok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    gen = dtok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    res["generation_prompt_is_prefix_of_full_chat"] = full.startswith(gen)
    print(f"[dry] generation prompt is a prefix of the full chat: {full.startswith(gen)}\n      full tail {full[-60:]!r}"
          f"\n      prompt tail {gen[-60:]!r}")

    bad, shown = [], False
    np.random.seed(0)
    for name, path, cap in SETS:
        d = datasets.load_from_disk(os.path.join(ROOT, path)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        n_take = min(len(d), cap or len(d))
        idx = np.linspace(0, n_take - 1, min(a.n, n_take)).astype(int)
        coll._task_counts = {}; coll._qa_turns = 0
        turns, targets, dec_len, n_qa = [], [], [], 0
        for s in range(0, len(idx), 8):
            ex = [d[int(i)] for i in idx[s:s + 8]]
            out = coll.torch_call(ex)
            ids, am, lab = out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"]
            dec_len += am.sum(1).tolist()
            for r, x in enumerate(ex):
                row = ids[r][am[r] == 1]
                text = dtok.decode(row.tolist())
                if "<|im_start|>" not in text or "Describe Document" in text or "Which document contains" in text:
                    continue                                   # not a chat row, or a desc / find row
                n_qa += 1
                sup = dtok.decode(lab[r][lab[r] != -100].tolist())
                pieces = [p for p in sup.split(end.strip() or end) if p.strip()]
                answers = {coll.clean_text(q_a[1]) for q_a in coll.qa.get(str(x["docid"]), [])}
                wrong = [p for p in pieces if p.strip() not in {v.strip() for v in answers}]
                turns.append(len(pieces)); targets.append(int((lab[r] != -100).sum()))
                n_think = text.count(think) if think else len(pieces)
                if wrong or not pieces or int(am[r].sum()) >= coll.decoder_max_length or n_think != len(pieces):
                    bad.append({"set": name, "docid": x["docid"], "wrong": wrong[:3], "supervised": sup[:300]})
                if not shown:
                    shown = True
                    print(f"[dry] example ({name}, docid {x['docid']}):\n{text[-900:]}\n[dry] its targets: {sup!r}")
        tasks = collections.Counter()
        for fam in coll._task_counts.values():
            tasks.update(fam)
        res["sets"][name] = {"rows": len(idx), "tasks": dict(tasks), "qa_rows_checked": n_qa,
                             "questions_per_qa_row": stats(turns), "target_tokens_per_qa_row": stats(targets),
                             "decoder_tokens_per_row": stats(dec_len)}
        print(f"[dry] {name}: {json.dumps(res['sets'][name])}", flush=True)

    # KL teacher prompts: build_teacher_inputs asserts the answer tails coincide
    tc = mk(teacher_inputs=True, teacher_max_length=6144)
    d = datasets.load_from_disk(os.path.join(ROOT, SETS[0][1])); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    kd_rows = 0
    for s in range(0, a.n_teacher, 8):
        out = tc.torch_call([d[int(i)] for i in range(s * 50, s * 50 + 8)])
        kd_rows += int(out["teacher_kd_rows"].sum())
    res["teacher_pass"] = {"rows": a.n_teacher, "kd_rows": kd_rows, "qa_turns": tc._qa_turns}
    print(f"[dry] teacher prompts: {res['teacher_pass']}")

    res["bad_rows"] = bad[:20]; res["n_bad_rows"] = len(bad)
    n_checked = sum(v["qa_rows_checked"] for v in res["sets"].values())
    ok = not bad and n_checked > 0 and kd_rows > 0
    res["health"] = "OK" if ok else "FAIL"
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[dry] qa rows checked {n_checked}, bad {len(bad)} {bad[:3]}")
    print("HEALTH", res["health"])
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
