"""What does each training stage's data hold? (CPU, read-only; images are never decoded)

  cpu.sbatch scripts/evalcheck/stage_data.py --out expQ/evalcheck/stage_data.json \
      --ft NAME=path[:N] … --s2 NAME=path[:N] …

--ft : question rows (docs, doc_images, query, answers, mistral_label, source). Per set and per source: rows, pages per
       row, text-only rows, words of text given, words in the question, words in the training target (the teacher's
       answer), targets that are a number, targets that hold a gold answer, total target words.
--s2 : page / text rows of stage 2 (image, text, source, teacher_text). Per set and per source: rows, rows with an
       image, words of text.
"""
import argparse
import json
import re
from collections import defaultdict

import datasets
import pyarrow.compute as pc

W = re.compile(r"\w+")
NUM = re.compile(r"^[\s$€£%.,:()\-+]*\d[\d\s$€£%.,:()\-+/]*[a-z%]{0,12}\.?$", re.I)


def norm(s):
    return " ".join(W.findall((s or "").lower()))


def open_set(spec):
    path, _, n = spec.partition(":")
    d = datasets.load_from_disk(path)
    if isinstance(d, datasets.DatasetDict):
        d = d["train"]
    if n:
        d = d.select(range(min(int(n), len(d))))
    return d


def list_lengths(d, col):
    out = []
    for b in d.select_columns([col]).with_format("arrow").iter(batch_size=2000):
        out += pc.list_value_length(b.column(col)).to_pylist()
    return [x or 0 for x in out]


def not_null(d, col):
    out = []
    for b in d.select_columns([col]).with_format("arrow").iter(batch_size=2000):
        out += pc.is_valid(b.column(col)).to_pylist()
    return out


def mean(x):
    return sum(x) / len(x) if x else 0.0


def pct(x):
    return 100.0 * mean([1.0 if v else 0.0 for v in x])


def ft_stats(name, spec):
    d = open_set(spec)
    n_img = list_lengths(d, "doc_images") if "doc_images" in d.column_names else [0] * len(d)
    txt = d.select_columns([c for c in ("docs", "query", "answers", "mistral_label", "source", "gold_label")
                            if c in d.column_names])
    rows = defaultdict(list)
    for i, r in enumerate(txt):
        docs = r.get("docs") or []
        lab = r.get("mistral_label") or ""
        gold = [norm(a) for a in (r.get("answers") or []) if a]
        nl = norm(lab)
        rec = dict(pages=n_img[i], docs=len(docs), text_only=n_img[i] == 0,
                   doc_words=sum(len(W.findall(x or "")) for x in docs), q_words=len(W.findall(r.get("query") or "")),
                   t_words=len(W.findall(lab)), t_number=bool(NUM.match(lab.strip())),
                   t_has_gold=any(g and g in nl for g in gold), t_empty=not nl)
        rows[r.get("source") or "?"].append(rec)
        rows["ALL"].append(rec)
    out = {}
    for s, R in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        out[s] = dict(rows=len(R), pages_per_row=mean([x["pages"] for x in R]), docs_per_row=mean([x["docs"] for x in R]),
                      text_only_pct=pct([x["text_only"] for x in R]), doc_words=mean([x["doc_words"] for x in R]),
                      q_words=mean([x["q_words"] for x in R]), target_words=mean([x["t_words"] for x in R]),
                      target_words_total=sum(x["t_words"] for x in R),
                      target_number_pct=pct([x["t_number"] for x in R]),
                      target_has_gold_pct=pct([x["t_has_gold"] for x in R]), target_empty_pct=pct([x["t_empty"] for x in R]))
        o = out[s]
        print(f"[ft] {name:10s} {s:28s} rows {o['rows']:6d} pages/row {o['pages_per_row']:.2f} docs/row "
              f"{o['docs_per_row']:.2f} text-only {o['text_only_pct']:5.1f}% doc words {o['doc_words']:7.0f} "
              f"q words {o['q_words']:5.1f} target words {o['target_words']:5.1f} (total {o['target_words_total']}) "
              f"number {o['target_number_pct']:4.1f}% has-gold {o['target_has_gold_pct']:4.1f}%", flush=True)
    return out


def s2_stats(name, spec):
    d = open_set(spec)
    has_img = not_null(d, "image") if "image" in d.column_names else [False] * len(d)
    txt = d.select_columns([c for c in ("text", "source", "teacher_text") if c in d.column_names])
    rows = defaultdict(list)
    for i, r in enumerate(txt):
        rec = dict(img=has_img[i], words=len(W.findall(r.get("text") or "")),
                   desc_words=len(W.findall(r.get("teacher_text") or "")))
        rows[r.get("source") or "?"].append(rec)
        rows["ALL"].append(rec)
    out = {}
    for s, R in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        out[s] = dict(rows=len(R), image_pct=pct([x["img"] for x in R]), text_words=mean([x["words"] for x in R]),
                      text_words_total=sum(x["words"] for x in R), teacher_words=mean([x["desc_words"] for x in R]))
        o = out[s]
        print(f"[s2] {name:10s} {s:28s} rows {o['rows']:6d} with image {o['image_pct']:5.1f}% text words "
              f"{o['text_words']:7.0f} (total {o['text_words_total']}) teacher words {o['teacher_words']:6.0f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", nargs="*", default=[])
    ap.add_argument("--s2", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"ft": {}, "s2": {}}
    for x in a.ft:
        n, p = x.split("=", 1)
        res["ft"][n] = ft_stats(n, p)
        json.dump(res, open(a.out, "w"), indent=1)
    for x in a.s2:
        n, p = x.split("=", 1)
        res["s2"][n] = s2_stats(n, p)
        json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
