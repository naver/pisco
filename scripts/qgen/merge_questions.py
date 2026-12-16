"""Question data, merge pass: the KEPT questions of every checked file -> one side file the stage-2 QA collator reads
(pisco.mm_qa_collator.MultimodalQAPretrainingCollator, kwarg `qa_path`). CPU (SLURM). The image datasets are not
copied or changed: a page is joined to its questions by `docid`.

In: <gen>/<name>_checked.jsonl of scripts/qgen/check_questions_vllm.py, one line per question, and for each name the
datasets dir it was generated from (the `idx` of a line is a row of that dir).
A question is written when: keep is true (right with the image, wrong without it), question and answer are not empty,
the answer has at most --max_answer_words words, and the same question (case and spaces ignored) was not already
written for that page.
Checks (exit 3 on any): every checked file exists; the docid of row `idx` in the datasets dir equals the docid of the
line; no docid is shared by two rows of the training sets (the join key must be unique).
Out: <out>/qa.jsonl, one line per page with at least one question
     {"docid", "set", "data", "idx", "source", "qa": [[question, answer], ...]}, and <out>/merge.json (counts per set).
  python -u scripts/qgen/merge_questions.py --gen data/qgen/full --out data/qgen/merged \
      pdfa_a=data/firstshot_s2_pdfa pdfa_b=data/firstshot_s2_pdfa wiki=data/firstshot_wiki_desc ...
"""
import argparse, collections, json, os, re, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_answer_words", type=int, default=12)
    ap.add_argument("--no_verify", action="store_true", help="skip the datasets checks (stdlib only)")
    ap.add_argument("sets", nargs="+", help="<name>=<datasets dir>[:N]  (N = rows training takes, first N)")
    a = ap.parse_args()
    out_file = os.path.join(a.out, "qa.jsonl")
    assert not os.path.exists(out_file), f"refusing to overwrite {out_file}"
    os.makedirs(a.out, exist_ok=True)

    specs = []
    for s in a.sets:
        name, rest = s.split("=", 1)
        m = re.match(r"^(.*?)(?::(\d+))?$", rest)
        specs.append((name, m.group(1).rstrip("/"), int(m.group(2)) if m.group(2) else None))

    ok = True
    docids = {}                      # datasets dir -> list of docid (rows training takes)
    if not a.no_verify:
        import datasets
        for path in sorted({p for _, p, _ in specs}):
            d = datasets.load_from_disk(path); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
            cap = max((c or len(d)) for _, p, c in specs if p == path)
            docids[path] = d.select_columns(["docid"])[: min(cap, len(d))]["docid"]
            print(f"[merge] {path}: {len(docids[path])} rows", flush=True)
        seen = collections.Counter(x for v in docids.values() for x in v)
        dup = [k for k, n in seen.items() if n > 1]
        print(f"[merge] docids: {len(seen)} distinct over {sum(seen.values())} rows; shared by two rows: {len(dup)}"
              f" {dup[:5]}")
        if dup:
            ok = False

    rep, pages = {}, {}              # pages: docid -> record
    for name, path, _ in specs:
        f = os.path.join(a.gen, f"{name}_checked.jsonl")
        c = collections.Counter()
        if not os.path.exists(f):
            print(f"[merge] {name}: {f} MISSING"); rep[name] = "MISSING"; ok = False; continue
        seen_q = collections.defaultdict(set)
        imgs = set()
        for line in open(f):
            r = json.loads(line)
            c["questions"] += 1; imgs.add(r["idx"])
            if path in docids and (r["idx"] >= len(docids[path]) or docids[path][r["idx"]] != r["docid"]):
                c["docid_mismatch"] += 1; continue
            if not r.get("keep"):
                c["not_kept_by_the_check"] += 1; continue
            q, ans = " ".join((r.get("q") or "").split()), " ".join((r.get("a") or "").split())
            if not q or not ans:
                c["empty"] += 1; continue
            if len(ans.split()) > a.max_answer_words:
                c["answer_too_long"] += 1; continue
            key = q.lower()
            if key in seen_q[r["idx"]]:
                c["repeated_question"] += 1; continue
            seen_q[r["idx"]].add(key)
            rec = pages.setdefault(r["docid"], {"docid": r["docid"], "set": name, "data": path, "idx": r["idx"],
                                                "source": r.get("source"), "qa": []})
            if rec["idx"] != r["idx"] or rec["data"] != path:
                c["docid_on_two_pages"] += 1; continue
            rec["qa"].append([q, ans]); c["written"] += 1
        c["images_with_questions_generated"] = len(imgs)
        c["images_with_a_written_question"] = len(seen_q)
        rep[name] = dict(c)
        if c["docid_mismatch"] or c["docid_on_two_pages"]:
            ok = False
        print(f"[merge] {name}: {dict(c)}", flush=True)

    with open(out_file, "w") as w:
        for rec in pages.values():
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_q = sum(len(r["qa"]) for r in pages.values())
    per = collections.Counter(len(r["qa"]) for r in pages.values())
    total = {"pages_with_questions": len(pages), "questions_written": n_q,
             "pages_by_number_of_questions": {str(k): per[k] for k in sorted(per)},
             "training_rows_with_an_image": sum(len(v) for v in docids.values()) if docids else None,
             "max_answer_words": a.max_answer_words, "verified_against_datasets": not a.no_verify}
    json.dump({"total": total, "by_set": rep, "sets": [list(s) for s in specs]},
              open(os.path.join(a.out, "merge.json"), "w"), indent=1)
    print("REPORT", json.dumps(total))
    print("HEALTH", "OK" if ok and n_q > 0 else "FAIL (missing file, docid mismatch or a docid shared by two rows)")
    sys.exit(0 if ok and n_q > 0 else 3)


if __name__ == "__main__":
    main()
