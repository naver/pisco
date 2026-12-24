"""Campaign textarm, arm B: question rows on the page types the finetune lacks (tables, web pages, app screens,
diagrams), in the finetune's row format (CPU; images are copied as stored, never re-encoded).

Source of the pages: `data/firstshot_s2_pages` (the_cauldron train splits, stored at 1,003,520 px; these pages are
ALSO stage-2 training pages of the first-shot chain, so a held-out page of these types is held out of the finetune
only). Source of the questions: `data/qgen/merged/qa.jsonl` (generated detail questions that passed the
needs-the-image check; one line per page: docid, data, idx, source, qa = [[question, answer], …]).

One row = ONE question on ONE gold page + --distractors other pages, in random order (as scripts/build_mm_finetune.py
does for scans). The questions were written for ONE page ("What time is displayed on the device?"), so the distractors
come from the OTHER page types by default (--distractors_from other): with same-type distractors the uncompressed
decoder answered from the wrong page (smoke 204724, 2026-12-24: 5 of 12 misses in 40 rows). Row fields: docs = "" per page, doc_images, query, answers = [stored answer],
mistral_label = the stored answer (replaced by the teacher's answer by scripts/textarm/label_check.sbatch label),
gold_positions, source = "pagetype/<type>/<cauldron set>", query_id = "pt-<docid>-<k>".

  scripts/textarm/cpu.sbatch scripts/textarm/build_pagetype_ft.py --out data/textarm_pagetype_ft_4k \
      [--n 4000] [--scale 0.05] [--holdout 0] [--seed 0]
--n is split evenly over the four types; a type short of pages gives what it has and says so.
--holdout H keeps H pages per type OUT of the rows (gold and distractor) and writes their rows, same format, to
<out>_holdout (for a held-out read of these types). --holdout_sets 2 keeps a second block of H pages per type and
writes it to <out>_holdout2 (the repeat set). The training rows and each held-out set share no page with each other.
Then: scripts/dedup/page_hash.py (no page may match an eval page), scripts/textarm/dryrun_ft.py, label_check.sbatch.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from build_mm_finetune import clean_question, ft_features, usable_qa  # noqa: E402
from mm_data_utils import ShardWriter, image_bytes_feature  # noqa: E402

TYPES = {"table": ["cauldron/hitab", "cauldron/tat_qa", "cauldron/finqa"],
         "web": ["cauldron/visualmrc"],
         "screen": ["cauldron/screen2words"],
         "diagram": ["cauldron/ai2d"]}
PAGES = "data/firstshot_s2_pages"


def page_bytes(cell):
    """A datasets.Image(decode=False) cell -> the stored bytes."""
    if cell.get("bytes"):
        return cell["bytes"]
    with open(cell["path"], "rb") as fh:
        return fh.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--qa", default=os.path.join(ROOT, "data/qgen/merged/qa.jsonl"))
    ap.add_argument("--pages", default=os.path.join(ROOT, PAGES))
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--scale", type=float, default=1.0, help="smoke: fraction of --n (and of --holdout)")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--distractors_from", choices=["other", "same"], default="other",
                    help="other = pages of the other page types (default); same = pages of the gold page's type")
    ap.add_argument("--holdout", type=int, default=0, help="pages per type kept out, written to <out>_holdout")
    ap.add_argument("--holdout_sets", type=int, default=1, choices=[1, 2], help="2 = also <out>_holdout2, disjoint pages")
    ap.add_argument("--max_answer_chars", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import datasets
    rng = random.Random(a.seed)
    per_type = max(1, int(round(a.n * a.scale / len(TYPES))))
    hold = int(round(a.holdout * a.scale)) if a.holdout else 0
    src2type = {s: t for t, ss in TYPES.items() for s in ss}

    # questions of the wanted page types, per page
    by_type = defaultdict(list)
    with open(a.qa) as fh:
        for line in fh:
            r = json.loads(line)
            if os.path.basename(r["data"].rstrip("/")) != os.path.basename(a.pages) or r["source"] not in src2type:
                continue
            qas = [(clean_question(q), (ans or "").strip()) for q, ans in r["qa"]]
            qas = [(q, ans) for q, ans in qas if usable_qa(q, ans, a.max_answer_chars)]
            if qas:
                by_type[src2type[r["source"]]].append(dict(docid=r["docid"], idx=int(r["idx"]), source=r["source"], qa=qas))
    ds = datasets.load_from_disk(a.pages)
    if isinstance(ds, datasets.DatasetDict):
        ds = ds["train"]
    ids = ds["docid"]
    img = ds.select_columns(["image"]).cast_column("image", datasets.Image(decode=False))

    def rows_of(pages, pool, tag):
        out = []
        for k, p in enumerate(pages):
            assert ids[p["idx"]] == p["docid"], (p["docid"], ids[p["idx"]])      # the join of qa.jsonl is by position
            q, ans = rng.choice(p["qa"])
            neg = []
            while len(neg) < a.distractors:                # a few draws from a pool of thousands, never a full scan
                x = rng.choice(pool)
                if x["docid"] != p["docid"] and all(x["docid"] != y["docid"] for y in neg):
                    neg.append(x)
            docs = [p] + neg
            order = list(range(len(docs)))
            rng.shuffle(order)
            out.append({"docs": [""] * len(docs),
                        "doc_images": [image_bytes_feature(page_bytes(img[docs[i]["idx"]]["image"])) for i in order],
                        "query": q, "mistral_label": ans, "answers": [ans],
                        "gold_positions": [j for j, i in enumerate(order) if i == 0],
                        "source": f"pagetype/{tag}/{p['source'].split('/')[-1]}", "query_id": f"pt-{p['docid']}-{k}"})
        return out

    train, held, held2, report = [], [], [], {}
    for t in TYPES:
        rng.shuffle(by_type[t])
    K = a.holdout_sets if hold else 0
    # per type: (held-out block 1, the training pages, held-out block 2)
    split = {t: (by_type[t][:hold], by_type[t][K * hold:], by_type[t][hold:K * hold]) for t in TYPES}

    def pool_of(t, part):
        """Distractor pages for a gold page of type t: its own type, or the other types; held-out and train never mix."""
        return [x for u in TYPES if (u == t) == (a.distractors_from == "same") for x in split[u][part]]

    for t in TYPES:
        pages = by_type[t]
        h, rest, h2 = split[t]
        take = rest[:per_type]
        if len(rest) < a.distractors + 2:
            print(f"[pagetype] {t}: only {len(rest)} pages with a usable question: no row", flush=True)
            report[t] = dict(pages_with_questions=len(pages), rows=0, holdout_rows=0)
            continue
        if len(take) < per_type:
            print(f"[pagetype] {t}: {len(take)} pages for {per_type} wanted rows: short", flush=True)
        tr = rows_of(take, pool_of(t, 1), t)              # distractors: non-held-out pages only
        ho = rows_of(h, pool_of(t, 0), t) if len(pool_of(t, 0)) >= a.distractors + 2 else []
        ho2 = rows_of(h2, pool_of(t, 2), t) if len(pool_of(t, 2)) >= a.distractors + 2 else []
        train += tr; held += ho; held2 += ho2
        report[t] = dict(pages_with_questions=len(pages), rows=len(tr), holdout_rows=len(ho),
                         sources={s: sum(1 for r in tr if r["source"].endswith("/" + s.split("/")[-1])) for s in TYPES[t]})
        print(f"[pagetype] {t}: {len(pages)} pages with a usable question -> {len(tr)} rows, {len(ho)} held-out rows", flush=True)
    rng.shuffle(train)                                    # the first N rows of the set hold every type
    rng.shuffle(held)
    rng.shuffle(held2)
    for rows, out in ((train, a.out), (held, a.out.rstrip("/") + "_holdout"), (held2, a.out.rstrip("/") + "_holdout2")):
        if not rows:
            continue
        w = ShardWriter(out, ft_features(), shard_size=500)
        if w.n_written:
            print(f"refusing: {out} already holds {w.n_written} rows"); sys.exit(3)
        for r in rows:
            w.add(r)
        w.finalize()
    gold = [{r["query_id"].rsplit("-", 1)[0] for r in rows} for rows in (train, held, held2)]
    used = (gold[0] & gold[1]) | (gold[0] & gold[2]) | (gold[1] & gold[2])
    json.dump(dict(report=report, rows=len(train), holdout_rows=len(held), holdout2_rows=len(held2),
                   gold_pages_shared=len(used), args=vars(a)),
              open(a.out.rstrip("/") + "_build.json", "w"), indent=1)
    print(f"RESULT rows={len(train)} holdout_rows={len(held)} holdout2_rows={len(held2)} gold_pages_shared={len(used)} "
          + " ".join(f"{t}={report[t]['rows']}" for t in report))
    sys.exit(0 if train else 3)


if __name__ == "__main__":
    main()
