"""Campaign textarm, gate B style check: the held-out new-type pages a SECOND time, with questions and answers from
the page collections' OWN annotations instead of the generated question file (CPU; images copied as stored).

Input: a held-out set written by build_pagetype_ft.py (`<out>_holdout`). Each row's gold page is named by its
query_id `pt-<config>:<n>-<k>`: row n (1-based, every row counted) of the_cauldron config's TRAIN split, as
scripts/firstshot/build_pages.py streamed it. This script streams the `texts` column of those configs (no image is
decoded), takes the annotation turns of the wanted rows, and writes the SAME rows (same pages, same order, same gold
position) with `query` / `answers` / `mistral_label` from one annotation turn. query_id gets the suffix `-annot`.

Per collection (what the annotation is, seen with --inspect):
  hitab, visualmrc                 question -> answer turns: used as they are (a closing full stop removed).
  tat_qa, finqa                    the user turn is the page's own text followed by the question on its last line:
                                   ONLY that last line is kept (the page text must not reach the decoder in clear);
                                   "Answer scale should be: X" stays as a suffix; finqa's answer is the value after
                                   "Answer:" (a computed number: the hardest of the four).
  "Parse the table in full" turns  dropped (a transcription task, not a question).
  ai2d                             multiple choice: the choices stay in the question, the answer is the chosen
                                   option's TEXT (the letter alone would make the judge compare letters).
  screen2words                     captions, not questions: NO annotation version (reported, rows skipped).
A page whose turns give no usable question (too short, answer longer than --max_answer_chars) is skipped and counted.

  scripts/textarm/cpu.sbatch scripts/textarm/build_pagetype_annot.py --holdout data/textarm_pagetype_ft_4k_holdout \
      --out data/textarm_pagetype_ft_4k_holdout_annot            [--inspect 3 = print 3 raw rows per config, write nothing]
Needs the_cauldron in the HF cache or the network: run with `--env HF_HUB_OFFLINE=0` if the cache misses a config.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from build_mm_finetune import clean_question, ft_features, usable_qa  # noqa: E402
from mm_data_utils import ShardWriter, image_bytes_feature  # noqa: E402

CAULDRON = "HuggingFaceM4/the_cauldron"
NO_QA = {"screen2words"}
INSTR = re.compile(r"(answer the question using a single word or phrase\.?|answer with the letter\.?|"
                   r"answer with the option'?s? letter from the given choices directly\.?|"
                   r"give a very brief answer\.?|answer briefly\.?|short answer required\.?)", re.I)


def turn_qa(cfg, user, assistant):
    """One annotation turn -> (question, answer) or None."""
    q = (user or "").replace("<image>", " ").strip()
    a = (assistant or "").strip()
    if "Answer:" in a:                                   # finqa: "Computations: (...)\nAnswer: 1.00564."
        a = a.rsplit("Answer:", 1)[1].strip()
    a = re.sub(r"^\s*answer\s*:\s*", "", a, flags=re.I).strip()
    if a.endswith(".") and ". " not in a:                # "28." / "Quebec." -> one value, no sentence
        a = a[:-1].strip()
    if cfg in ("finqa", "tat_qa"):
        lines = [x.strip() for x in re.sub(r"\\+n\??\s*$", "", q).split("\n") if x.strip()]
        scale = [x for x in lines if x.lower().startswith("answer scale should be")]
        lines = [x for x in lines if x not in scale]
        if not lines:
            return None
        q = lines[-1] + (" (" + scale[0].rstrip(".") + ")" if scale else "")
    if re.match(r"\s*(parse|convert|summari[sz]e|transcribe)\b.{0,20}\btable", q, re.I):
        return None
    if cfg == "ai2d" or re.search(r"\bchoices\s*:", q, re.I):
        m = re.search(r"choices\s*:\s*(.*)", q, re.I | re.S)
        opts = dict(re.findall(r"(?m)^\s*([A-H])[.)]\s*(.+?)\s*$", m.group(1))) if m else {}
        letter = a.strip(" .").upper()
        if letter in opts:
            a = opts[letter]
        elif opts:                       # an answer that is neither a letter nor one of the options: drop the turn
            if a.lower() not in {v.lower() for v in opts.values()}:
                return None
    q = INSTR.sub(" ", q)
    q = re.sub(r"^\s*question\s*:\s*", "", q, flags=re.I)
    q = clean_question(re.sub(r"[ \t]+", " ", q).strip())
    return (q, a) if q and a else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect", type=int, default=0)
    ap.add_argument("--configs", nargs="*", default=None, help="only these cauldron configs (inspection)")
    ap.add_argument("--max_answer_chars", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import datasets
    rng = random.Random(a.seed)
    d = datasets.load_from_disk(a.holdout)
    if isinstance(d, datasets.DatasetDict):
        d = d["train"]
    qids = d["query_id"]
    want = defaultdict(dict)                                   # config -> {row number: [row indices of the set]}
    for i, qid in enumerate(qids):
        m = re.match(r"pt-(.+):(\d+)-\d+$", qid)
        if not m:
            print(f"refusing: {qid} is not a build_pagetype_ft.py query_id"); sys.exit(3)
        want[m.group(1)].setdefault(int(m.group(2)), []).append(i)
    turns = {}
    for cfg, rows in want.items():
        if a.configs and cfg not in a.configs:
            continue
        ds = datasets.load_dataset(CAULDRON, cfg, split="train", streaming=True).select_columns(["texts"])
        last, shown = max(rows), 0
        for n, row in enumerate(ds, 1):
            if n in rows:
                turns[(cfg, n)] = row["texts"]
                if shown < a.inspect:
                    shown += 1
                    print(f"[inspect] {cfg}:{n} {json.dumps(row['texts'], ensure_ascii=False)[:900]}", flush=True)
                    for t in row["texts"][:3]:
                        print(f"[tail] {cfg}:{n} USER…{t.get('user', '')[-260:]!r} ASSISTANT {t.get('assistant', '')[:200]!r}", flush=True)
            if n >= last:
                break
        print(f"[annot] {cfg}: {len(rows)} pages wanted, {sum((cfg, n) in turns for n in rows)} found "
              f"(streamed {min(n, last)} rows)", flush=True)
    if a.inspect:
        for (cfg, n), tt in list(turns.items())[:40]:
            qa = [turn_qa(cfg, t.get("user"), t.get("assistant")) for t in tt]
            print(f"[parsed] {cfg}:{n} {[x for x in qa if x][:2]}")
        return
    if not a.out:
        print("give --out (or --inspect N)"); sys.exit(2)
    img = d.cast_column("doc_images", datasets.Sequence(datasets.Image(decode=False)))
    rep = defaultdict(lambda: dict(pages=0, rows=0, no_annotation=0, no_usable_turn=0))
    out = []
    for cfg, rows in want.items():
        for n, idxs in rows.items():
            r = rep[cfg]; r["pages"] += len(idxs)
            if cfg in NO_QA or (cfg, n) not in turns:
                r["no_annotation"] += len(idxs); continue
            qas = [turn_qa(cfg, t.get("user"), t.get("assistant")) for t in turns[(cfg, n)]]
            qas = [x for x in qas if x and usable_qa(x[0], x[1], a.max_answer_chars)]
            if not qas:
                r["no_usable_turn"] += len(idxs); continue
            for i in idxs:
                row = img[i]; q, ans = rng.choice(qas)
                out.append({"docs": row["docs"],
                            "doc_images": [image_bytes_feature(c["bytes"] if c.get("bytes") else open(c["path"], "rb").read())
                                           for c in row["doc_images"]],
                            "query": q, "mistral_label": ans, "answers": [ans], "gold_positions": row["gold_positions"],
                            "source": row["source"], "query_id": row["query_id"] + "-annot"})
                r["rows"] += 1
    for cfg, r in rep.items():
        print(f"[annot] {cfg}: {r}", flush=True)
    if not out:
        print("RESULT rows=0"); sys.exit(3)
    rng.shuffle(out)
    w = ShardWriter(a.out, ft_features(), shard_size=500)
    if w.n_written:
        print(f"refusing: {a.out} already holds {w.n_written} rows"); sys.exit(3)
    for r in out:
        w.add(r)
    w.finalize()
    json.dump(dict(report=rep, rows=len(out), args=vars(a)), open(a.out.rstrip("/") + "_build.json", "w"), indent=1)
    print(f"RESULT rows={len(out)} of={len(qids)} " + " ".join(f"{c}={r['rows']}" for c, r in rep.items()))


if __name__ == "__main__":
    main()
