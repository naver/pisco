"""Campaign lowrate, retrieval arm (owner 2026-12-14): keep each question's top-K pages of its OWN document, ranked by
a visual retriever (ColQwen2, vidore/colqwen2-v1.0-hf, the ranker of scripts/build_mm_eval_retrieved.py), and write
them as a new eval set, so the unchanged eval (scripts/eval_mm_docqa.py, pisco or base mode) reads them: compressed
pages stay slots, nothing is given raw. The slots stay question-free; only the retriever sees the question.

  rank  (GPU): scores of every row's pages for its query -> <out>/scores.json {query_id: [score per page]}
  build (CPU): for each K, rows with their top-K pages in document order (gold_positions remapped; a row whose gold
               pages all fall outside the top K keeps its question with gold_positions = [] and counts as a retrieval
               miss) -> eval_data/<set>_colqwen_top<K>; prints recall@K (share of rows with >= 1 gold page kept).
  python -u scripts/lowrate/rank_topk.py rank  --data eval_data/longdoc_pages_1500_p40 --out expQ/lowrate/rank_p40
  python -u scripts/lowrate/rank_topk.py build --data eval_data/longdoc_pages_1500_p40 --out expQ/lowrate/rank_p40 --k 4,8
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load(path):
    import datasets
    d = datasets.load_from_disk(path)
    return d["train"] if isinstance(d, datasets.DatasetDict) else d


def rank(a):
    import torch
    from build_mm_eval_retrieved import load_retriever
    d = load(a.data)
    if a.limit:
        d = d.select(range(min(a.limit, len(d))))
    dev = "cuda"
    model, proc = load_retriever(dev)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "scores.json")
    scores = json.load(open(path)) if os.path.exists(path) else {}
    with torch.inference_mode():
        for i, row in enumerate(d):
            qid = str(row["query_id"])
            if qid in scores:
                continue
            imgs = [im.convert("RGB") for im in row["doc_images"] if im is not None]
            assert len(imgs) == len(row["doc_images"]), f"{qid}: a page without an image"
            pe = []
            for s in range(0, len(imgs), a.batch):
                b = proc.process_images(images=imgs[s:s + a.batch], return_tensors="pt").to(dev)
                e = model(**b).embeddings; m = b["attention_mask"].bool()
                pe.extend(e[k][m[k]] for k in range(e.shape[0]))
            b = proc.process_queries(text=[row["query"]], return_tensors="pt").to(dev)
            e = model(**b).embeddings; m = b["attention_mask"].bool()
            sc = proc.score_retrieval([e[0][m[0]]], pe, batch_size=64, output_dtype=torch.float32)[0]
            scores[qid] = [float(x) for x in sc]
            if (i + 1) % 100 == 0:
                json.dump(scores, open(path, "w"))
                print(f"[rank] {i + 1}/{len(d)} rows", flush=True)
    json.dump(scores, open(path, "w"))
    print(f"[rank] done: {len(scores)} rows -> {path}")


def build(a):
    import datasets
    from build_mm_finetune import ft_features
    d = load(a.data)
    scores = json.load(open(os.path.join(a.out, "scores.json")))
    rep = {}
    for k in [int(x) for x in a.k.split(",")]:
        out_dir = ROOT / "eval_data" / f"{pathlib.Path(a.data).name}_colqwen_top{k}"
        assert not out_dir.exists(), f"refusing to overwrite {out_dir}"
        dd = d.cast_column("doc_images", datasets.Sequence(datasets.Image(decode=False)))
        rows, hit, top1 = [], 0, 0
        for r in dd:
            sc = scores[str(r["query_id"])]
            assert len(sc) == len(r["doc_images"]), r["query_id"]
            keep = sorted(sorted(range(len(sc)), key=lambda j: -sc[j])[:k])       # top K, back in document order
            gold = set(int(g) for g in (r["gold_positions"] or []))
            new_gold = [n for n, j in enumerate(keep) if j in gold]
            hit += bool(new_gold); top1 += max(range(len(sc)), key=lambda j: sc[j]) in gold
            rows.append(dict(r, docs=[r["docs"][j] for j in keep], doc_images=[r["doc_images"][j] for j in keep],
                             gold_positions=new_gold))
        out = datasets.Dataset.from_list(rows, features=ft_features().copy())
        datasets.DatasetDict({"train": out}).save_to_disk(str(out_dir))
        rep[k] = {"rows": len(rows), "recall_at_k": round(hit / len(rows), 4), "top1_is_gold": round(top1 / len(rows), 4),
                  "out": str(out_dir)}
        print(f"[build] K={k}: {len(rows)} rows, at least one gold page kept {hit / len(rows):.3f}, "
              f"top page is gold {top1 / len(rows):.3f} -> {out_dir}", flush=True)
    json.dump(rep, open(os.path.join(a.out, "build.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rank", "build"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", default="4,8"); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rank(a) if a.what == "rank" else build(a)
