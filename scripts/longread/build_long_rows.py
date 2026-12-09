#!/usr/bin/env python
"""Campaign longread (campaign_longread/CAMPAIGN.md, arms F and T): the long-row finetune set. CPU only (SLURM).

In:  data/mm_ft_docpages_20k_1m_teacher, its first 20,000 rows (= what the control finetunes ft_P_s4{2,3} read).
Out: data/longread_<tag>/ (DatasetDict "train": the same 20,000 rows in the same order, same columns) and
     data/longread_<tag>/long_rows.json ({row index: pages} for the long rows, + the build arguments).
- EVERY row is written cut to its first 4 documents (docs, doc_images; gold_positions < 4 kept), exactly what the
  control's collator (topk_docs 4) kept, so raising topk_docs for the long rows un-cuts nothing else.
- A seeded subset, --per_size rows for each size in --sizes, gets distractor pages up to that size: the first page
  of another row of the SAME source from another document (query_id minus its last "-<qa>" part differs,
  build_mm_finetune.py:134; the eval's 12-character rule would reject every "infographic_vqa-…" row) and whose
  bytes differ from every page already in the row; then all
  pages are shuffled (seed = query_id, so the gold page sits at a uniform depth) and gold_positions remapped.
- query, answers, mistral_label, gold_label, source, query_id and the row order are unchanged; image bytes are copied,
  never decoded or re-encoded.
  python -u scripts/longread/build_long_rows.py --out data/longread_docpages_v1 [--per_size 1000] [--sizes 10,20,40]
  --smoke N (plumbing only): N rows spread evenly over the 20,000 (the set is ordered by source), "step" in long_rows.json
"""
import argparse, hashlib, json, os, random
from collections import Counter

import datasets

SRC = "/beegfs/scratch/user/hdejean/pisco/data/mm_ft_docpages_20k_1m_teacher"
KEEP = 4   # the control's collator_kwargs.topk_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--per_size", type=int, default=1000)
    ap.add_argument("--sizes", default="10,20,40")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_proc", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    assert os.path.basename(out).startswith("longread_"), "this campaign writes only data/longread_*"
    assert not os.path.exists(out), f"refusing to overwrite {out}"
    d = datasets.load_from_disk(SRC)
    d = d["train"] if isinstance(d, datasets.DatasetDict) else d
    d = d.select(range(min(len(d), a.rows)))
    step = max(1, len(d) // a.smoke) if a.smoke else 1
    if step > 1:
        d = d.select(range(0, len(d), step))
    raw_img = datasets.List(datasets.Image(decode=False))      # bytes pass through untouched
    d = d.cast_column("doc_images", raw_img)
    sizes = [int(s) for s in a.sizes.split(",")]
    pick = random.Random(a.seed).sample(range(len(d)), a.per_size * len(sizes))
    target = {i: sizes[k // a.per_size] for k, i in enumerate(pick)}
    qid, src = [str(q) for q in d["query_id"]], d["source"]
    doc = [q.rsplit("-", 1)[0] for q in qid]   # "<source>-<document>-<qa>" -> "<source>-<document>"
    by_source = {}
    for j, s in enumerate(src):
        by_source.setdefault(s, []).append(j)
    pages = d.select_columns(["docs", "doc_images"])

    def key(text, img):
        if img is not None and img.get("bytes"):
            return hashlib.md5(img["bytes"]).hexdigest()
        return "t" + hashlib.md5((text or "").encode()).hexdigest()

    def build(row, i):
        docs = list(row["docs"])[:KEEP]
        imgs = (list(row["doc_images"] or []) + [None] * len(docs))[: len(docs)]
        gold = [int(g) for g in (row["gold_positions"] or []) if int(g) < len(docs)]
        n = target.get(i)
        if n:
            seen = {key(t, im) for t, im in zip(docs, imgs)}
            pool, r, tries = by_source[row["source"]], random.Random(f"{a.seed}:{qid[i]}"), 0
            while len(docs) < n and tries < 50 * n:
                tries += 1
                j = pool[r.randrange(len(pool))]
                if j == i or doc[j] == doc[i]:
                    continue
                p = pages[j]
                t, im = p["docs"][0], (p["doc_images"] or [None])[0]
                if key(t, im) in seen:
                    continue
                seen.add(key(t, im)); docs.append(t); imgs.append(im)
            assert len(docs) == n, f"row {i} ({row['source']}): only {len(docs)} of {n} pages"
            order = list(range(n))
            random.Random(qid[i]).shuffle(order)
            docs, imgs = [docs[o] for o in order], [imgs[o] for o in order]
            gold = [order.index(g) for g in gold]
        return {"docs": docs, "doc_images": imgs, "gold_positions": gold}

    tmp = out + ".tmp"
    os.makedirs(tmp, exist_ok=False)
    res = d.map(build, with_indices=True, num_proc=a.num_proc, features=d.features,
                cache_file_name=os.path.join(tmp, "map.arrow"), desc="long rows")
    res = res.cast_column("doc_images", datasets.List(datasets.Image()))   # decode at train time, as the source
    datasets.DatasetDict({"train": res}).save_to_disk(out, max_shard_size="2GB")
    n_docs = Counter(len(x) for x in d["docs"])
    meta = {"source": SRC, "rows": len(res), "step": step, "args": vars(a),
            "docs_by_source": {s: len({doc[j] for j in js}) for s, js in by_source.items()},
            "rows_by_source": {s: len(js) for s, js in by_source.items()}, "qid_examples": qid[:: max(1, len(qid) // 8)],
            "long_rows": {str(i): target[i] for i in sorted(target)},
            "long_by_source": dict(Counter(src[i] for i in target)), "source_docs_per_row": dict(sorted(n_docs.items()))}
    json.dump(meta, open(os.path.join(out, "long_rows.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "long_rows"}, indent=1))
    print(f"[build_long_rows] wrote {len(res)} rows to {out} (tmp {tmp} can be renamed VOID_ once checked)")


if __name__ == "__main__":
    main()
