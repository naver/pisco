"""First-shot campaign: evaluation sets nobody has scored yet (CPU, SLURM). Same row schema and builder as the house
document set (scripts/build_mm_eval.py: VisRAG test sets, gold page(s) + 3 distractors of the same corpus, 1,003,520 px).

  docs:   the InfoVQA / MP-DocVQA / SlideVQA test questions that are in NO eval_data set (every eval_data dir whose rows
          carry these `source` values is read; their query_ids are excluded). At most 218 / 91 / 56 exist.
  charts: VisRAG ChartQA (63, all) + PlotQA (437): chart pages, never evaluated here.
  recall: single held-out pages per new stage-2 page type, for page word recall (gate 1): the_cauldron train rows
          AFTER those the first-shot builder consumed (scripts/firstshot/build_pages.py; `seen` counts of job 196324),
          and chart rows of data/mm_pretrain_charts_desc past the first 10,000 the first shot uses. Eval schema:
          docs [""], doc_images [page], gold_positions [0], source = page type.
  python -u scripts/firstshot/build_heldout.py <docs|charts|recall> --out eval_data/<name>
"""
import argparse, hashlib, os, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from build_mm_eval import visrag_rows  # noqa: E402
from build_mm_finetune import ft_features  # noqa: E402
from mm_data_utils import ShardWriter, image_bytes_feature, prepare_page  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
PX = 1003520
# page type -> (cauldron configs with rows consumed by build_pages.py job 196324)
RECALL = {"scans": {"docvqa": 10000}, "web_pages": {"visualmrc": 3000}, "app_screens": {"screen2words": 4000},
          "tables": {"hitab": 1983, "finqa": 3017, "tat_qa": 1585}}


TAG = re.compile(r"__[pm]\d+$")          # longread size tags (__p10, __m40); SlideVQA ids themselves contain "__"
NORM = lambda q: re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()


def used_ids(sources):
    """ids AND normalised question texts of every eval_data row of these sources (both are excluded)."""
    import datasets
    used = {s: set() for s in sources}
    for d in sorted((ROOT / "eval_data").iterdir()):
        if not (d / "dataset_dict.json").exists() and not (d / "state.json").exists() and not (d / "train").exists():
            continue
        try:
            ds = datasets.load_from_disk(str(d))
            ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
            if "source" not in ds.column_names or "query_id" not in ds.column_names:
                continue
            qs = ds["query"] if "query" in ds.column_names else [""] * len(ds)
            for s, i, q in zip(ds["source"], ds["query_id"], qs):
                if s in used:
                    used[s].add(TAG.sub("", str(i))); used[s].add("Q:" + NORM(q))
        except Exception as e:
            print(f"[used] skip {d.name}: {type(e).__name__}")
    print("[used]", {s: len(v) for s, v in used.items()}, flush=True)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["docs", "charts", "recall"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_type", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    import datasets
    rng = random.Random(a.seed)
    w = ShardWriter(a.out, ft_features(), shard_size=1000)
    counts = {}
    if a.what in ("docs", "charts"):
        plan = {"infovqa": 718, "mpdocvqa": 591, "slidevqa": 556} if a.what == "docs" else {"chartqa": 63, "plotqa": 437}
        used = used_ids(list(plan)) if a.what == "docs" else {s: set() for s in plan}
        for src, n in plan.items():
            k = 0
            for row in visrag_rows(src, n, 3, rng, PX, exclude=used[src]):
                if "Q:" + NORM(row["query"]) in used[src]:      # same question under another id
                    continue
                w.add(row); k += 1
            counts[src] = k
            print(f"=== {src}: {k} rows (excluded {len(used[src])} used ids)", flush=True)
    else:
        seen_md5 = set()
        for typ, cfgs in RECALL.items():
            per_cfg = -(-a.per_type // len(cfgs)); k_typ = 0
            for cfg, skip in cfgs.items():
                ds = datasets.load_dataset("HuggingFaceM4/the_cauldron", cfg, split="train", streaming=True)
                k = 0
                for i, row in enumerate(ds):
                    if i < skip:
                        continue
                    imgs = row.get("images") or []
                    if len(imgs) != 1 or min(imgs[0].size) < 200:
                        continue
                    jpg = prepare_page(imgs[0], max_pixels=PX); h = hashlib.md5(jpg).hexdigest()
                    if h in seen_md5:
                        continue
                    seen_md5.add(h)
                    w.add({"docs": [""], "doc_images": [image_bytes_feature(jpg)], "query": "", "mistral_label": "",
                           "answers": [], "gold_positions": [0], "source": typ, "query_id": f"{cfg}:{i}"})
                    k += 1
                    if k >= per_cfg or k_typ + k >= a.per_type:
                        break
                k_typ += k
            counts[typ] = k_typ
            print(f"=== {typ}: {k_typ} pages", flush=True)
        ch = datasets.load_from_disk(str(ROOT / "data/mm_pretrain_charts_desc"))
        ch = ch["train"] if isinstance(ch, datasets.DatasetDict) else ch
        for j, i in enumerate(range(10000, len(ch), (len(ch) - 10000) // a.per_type)):
            if j >= a.per_type:
                break
            r = ch[i]
            w.add({"docs": [""], "doc_images": [image_bytes_feature(prepare_page(r["image"], max_pixels=PX))],
                   "query": "", "mistral_label": "", "answers": [], "gold_positions": [0], "source": "charts",
                   "query_id": f"charts:{i}"})
        counts["charts"] = a.per_type
    w.finalize()
    print("COUNTS", counts)
    return 0


if __name__ == "__main__":
    rc = main(); sys.stdout.flush(); os._exit(rc)
