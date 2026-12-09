"""Campaign qcomp, arm X (cost; decides nothing): compression time per QUESTION, with and without the question prefix.

Query-independent compression stores every page's <MEM>s once (a reusable index): at question time it compresses
nothing. Query-dependent compression must compress all pages of the question again, with the prefix
"Query: <q>\n Document: " in each page's compressor input. This script times exactly that call on real eval questions:
each question's pages go through MultimodalFineTuningCollator.example_chunks (the eval's own path), then one
PISCO.compress forward over all its chunks (as scripts/eval_mm_docqa.py gen_pisco does), median of --reps timed calls
after --warmup untimed ones, for query_dependent False and True, on documents, photos and text (CML 4096).
Timing depends on shapes, not weights; the checkpoint only fixes the tokenizers, image processor and layout.

  python scripts/qcomp/bench_qd.py --out expQ/qcomp/bench_<job> [--n 30] [--reps 3]
"""
import argparse, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
CKPT = f"{ROOT}/expQ/rebuild/ft_P_s42/model"
SETS = [("documents", f"{ROOT}/eval_data/mm_docqa_1500_1m", 256),
        ("photos", f"{ROOT}/eval_data/mm_naturalqa_1500", 256),
        ("text", f"{ROOT}/eval_data/text_mrqa_ood_1500", 4096)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch, datasets
    from pisco.model import PISCO
    from pisco.mm_utils import collate_compressor
    from eval_mm_docqa import make_collator

    model = PISCO.from_pretrained(a.checkpoint)
    model.to("cuda").eval()
    gpu = torch.cuda.get_device_name(0)
    print(f"[bench_qd] {a.checkpoint} on {gpu}", flush=True)

    def timed(fn):
        for _ in range(a.warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    res = {"checkpoint": a.checkpoint, "gpu": gpu, "n_per_set": a.n, "reps": a.reps, "warmup": a.warmup, "sets": {}}
    for name, path, cml in SETS:
        ds = datasets.load_from_disk(path)
        ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
        rows = ds.select([i * len(ds) // a.n for i in range(a.n)])
        colls = {m: make_collator(model, topk=4, compressor_max_length=cml, image_compr_rate=None, query_dependent=(m == "qd"))
                 for m in ("ctl", "qd")}
        per_q = []
        for i, row in enumerate(rows):
            docs = [d if d else " " for d in row["docs"]]
            imgs = list(row.get("doc_images") or [])
            rec = {"row": i}
            for m, c in colls.items():
                q = c.clean_text(row["query"])
                batch = c.example_chunks(docs, imgs, q)[0]
                comp = collate_compressor([batch], c, c.vision_ids)
                comp = {k: v.to("cuda") for k, v in comp.items()}
                with torch.no_grad():
                    s = timed(lambda: model.compress(comp["compressor_input_ids"], comp["compressor_attention_mask"],
                                                     comp.get("pixel_values"), comp.get("image_grid_thw"),
                                                     comp.get("mm_token_type_ids")))
                rec[m] = {"ms": 1000 * s, "pages": len(batch.n_mems), "slots": batch.total_mems,
                          "tokens": int(comp["compressor_attention_mask"].sum())}
            per_q.append(rec)
        def agg(m, k):
            return statistics.median(r[m][k] for r in per_q)
        s = {m: {"ms_per_question_median": agg(m, "ms"),
                 "ms_per_question_mean": statistics.mean(r[m]["ms"] for r in per_q),
                 "pages_per_question": statistics.mean(r[m]["pages"] for r in per_q),
                 "ms_per_page_median": statistics.median(r[m]["ms"] / r[m]["pages"] for r in per_q),
                 "slots_per_question": statistics.mean(r[m]["slots"] for r in per_q),
                 "tokens_per_question": statistics.mean(r[m]["tokens"] for r in per_q)} for m in ("ctl", "qd")}
        s["qd_over_ctl_time_median"] = statistics.median(r["qd"]["ms"] / r["ctl"]["ms"] for r in per_q)
        s["query_time_compress_ms"] = {"index_reusable_ctl": 0.0, "qd": s["qd"]["ms_per_question_median"]}
        s["per_question"] = per_q
        res["sets"][name] = s
        print(f"[bench_qd] {name}: {s['ctl']['pages_per_question']:.1f} pages/q; compress per question ctl "
              f"{s['ctl']['ms_per_question_median']:.0f} ms, qd {s['qd']['ms_per_question_median']:.0f} ms "
              f"(qd/ctl {s['qd_over_ctl_time_median']:.3f}); per page ctl {s['ctl']['ms_per_page_median']:.0f} ms, "
              f"qd {s['qd']['ms_per_page_median']:.0f} ms; query-time cost: stored index 0 ms vs qd "
              f"{s['qd']['ms_per_question_median']:.0f} ms", flush=True)
    with open(os.path.join(a.out, "bench_qd.json"), "w") as f:
        json.dump(res, f, indent=1)
    S = res["sets"]
    print("RESULT bench_qd " + " ".join(
        f"{n}_qd_ms_per_q={S[n]['qd']['ms_per_question_median']:.0f} {n}_ctl_ms_per_q={S[n]['ctl']['ms_per_question_median']:.0f} "
        f"{n}_pages_per_q={S[n]['ctl']['pages_per_question']:.1f}" for n in S), flush=True)
    print(f"wrote {os.path.join(a.out, 'bench_qd.json')}")


if __name__ == "__main__":
    main()
