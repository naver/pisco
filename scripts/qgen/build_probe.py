"""Question data, difficulty probe set: are the generated detail questions hard for the COMPRESSED model?
Builds an eval set in the schema of scripts/eval_mm_docqa.py from data/qgen/merged/qa.jsonl: --n pages per image
group, ONE kept question per page (drawn at random), the page as the only document. It is then read by the standard
eval + judge (eval_mm_4b.sh, TOPK=1) in `pisco` mode (the compressed model) and `base` mode (the uncompressed
decoder = the questions' own teacher, the ceiling under the same judge). CPU (SLURM).

Rows: docs [page text], doc_images [page image, bytes untouched], query, mistral_label = answers[0] = the teacher's
answer, gold_positions [0], source "qgen/<group>", query_id "<group>:<docid>:<k>".
  python -u scripts/qgen/build_probe.py --qa data/qgen/merged/qa.jsonl --out eval_data/qgen_probe_2400 --n 400
"""
import argparse, collections, json, os, sys
import numpy as np

GROUP = {"pdfa_a": "pdf_pages", "pdfa_b": "pdf_pages", "wiki": "wiki_screenshots", "photos_a": "photos",
         "photos_b": "photos", "pages": "new_pages", "charts": "charts", "nav": "nav_frames"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    import datasets
    by = collections.defaultdict(list)
    for line in open(a.qa):
        r = json.loads(line); by[GROUP[r["set"]]].append(r)
    rng = np.random.RandomState(a.seed)
    parts, rep = [], {}
    for g in sorted(by):
        recs = by[g]
        pick = [recs[i] for i in sorted(rng.choice(len(recs), size=min(a.n, len(recs)), replace=False))]
        path = pick[0]["data"]; assert all(r["data"] == path for r in pick), g
        d = datasets.load_from_disk(path); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        sub = d.select([r["idx"] for r in pick]).cast_column("image", datasets.Image(decode=False))
        assert sub["docid"] == [r["docid"] for r in pick], f"{g}: docid mismatch"
        rows = {"docs": [], "doc_images": [], "query": [], "mistral_label": [], "answers": [], "gold_positions": [],
                "source": [], "query_id": []}
        for r, x in zip(pick, sub):
            k = int(rng.randint(len(r["qa"]))); q, ans = r["qa"][k]
            rows["docs"].append([x.get("text") or ""]); rows["doc_images"].append([x["image"]])
            rows["query"].append(q); rows["mistral_label"].append(ans); rows["answers"].append([ans])
            rows["gold_positions"].append([0]); rows["source"].append(f"qgen/{g}")
            rows["query_id"].append(f"{g}:{r['docid']}:{k}")
        feats = datasets.Features({
            "docs": datasets.Sequence(datasets.Value("string")), "doc_images": datasets.Sequence(datasets.Image()),
            "query": datasets.Value("string"), "mistral_label": datasets.Value("string"),
            "answers": datasets.Sequence(datasets.Value("string")), "gold_positions": datasets.Sequence(datasets.Value("int32")),
            "source": datasets.Value("string"), "query_id": datasets.Value("string")})
        parts.append(datasets.Dataset.from_dict(rows, features=feats))
        rep[g] = {"pages_with_questions": len(recs), "rows": len(pick), "example": [rows["query"][0], rows["mistral_label"][0]]}
        print(f"[probe] {g}: {rep[g]}", flush=True)
    ds = datasets.concatenate_datasets(parts)
    datasets.DatasetDict({"train": ds}).save_to_disk(a.out)
    json.dump({"qa": a.qa, "n_per_group": a.n, "seed": a.seed, "rows": len(ds), "groups": rep},
              open(os.path.join(a.out, "probe.json"), "w"), indent=1)
    back = datasets.load_from_disk(a.out)["train"]
    ok = len(back) == len(ds) and len(set(back["query_id"])) == len(back) and back[0]["doc_images"][0].size[0] > 0
    print(f"[probe] {len(ds)} rows -> {a.out}; HEALTH {'OK' if ok else 'FAIL'}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
