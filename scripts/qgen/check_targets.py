"""Quality check of the value targets (scripts/qgen/gen_targets_vllm.py) against what the rows already hold. CPU (SLURM).
  table   : rows and numeric cells per table, share cut by the token cap, share with no table; coverage = share of
            the numbers of the teacher's DESCRIPTION of the same image (`teacher_text`) found in the table.
  numbers : lines per list, share cut, share of repeated lines (loops); precision = share of the list's numbers found
            in the page text (`text`: PDF text layer / teacher transcription); coverage = share of the page text's
            numbers found in the list.
Numbers are compared as digit strings with thousands separators removed. --dump N saves N images + targets to read.
  cpu.sbatch scripts/qgen/check_targets.py --out expQ/qgen/targets_smoke <name>=<data dir>=<jsonl> ...
"""
import argparse, collections, json, os, re, sys
import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NUM = re.compile(r"\d+(?:\.\d+)?")
nums = lambda t: collections.Counter(NUM.findall(re.sub(r"(?<=\d)[,  ](?=\d{3}\b)", "", t or "")))  # noqa: E731
share = lambda a, b: (sum(min(c, b[w]) for w, c in a.items()) / sum(a.values())) if a else None  # noqa: E731
mean = lambda v: round(sum(v) / len(v), 3) if v else None  # noqa: E731
med = lambda v: sorted(v)[len(v) // 2] if v else None  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--dump", type=int, default=4)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for spec in a.specs:
        name, data, path = spec.split("=")
        recs = [json.loads(line) for line in open(path)]
        d = datasets.load_from_disk(os.path.join(ROOT, data)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        m = d.remove_columns(["image"])
        task = recs[0]["task"]
        cut = sum(r["finish"] != "stop" for r in recs)
        s = {"task": task, "rows": len(recs), "cut_share": round(cut / len(recs), 4), "tokens_median": med([r["n_tokens"] for r in recs])}
        bad_id = sum(str(m[r["idx"]]["docid"]) != str(r["docid"]) for r in recs)
        s["docid_mismatch"] = bad_id
        if task == "table":
            rows_n, cells, cov, none = [], [], [], 0
            for r in recs:
                lines = [x for x in r["text"].splitlines() if x.strip().startswith("|") and not re.match(r"^\s*\|[\s:|-]+\|\s*$", x)]
                if len(lines) < 2:
                    none += 1; continue
                rows_n.append(len(lines) - 1)
                t = nums("\n".join(lines)); cells.append(sum(t.values()))
                c = share(nums(m[r["idx"]].get("teacher_text")), t)
                if c is not None:
                    cov.append(c)
            s.update(no_table_share=round(none / len(recs), 4), data_rows_median=med(rows_n), numbers_per_table_median=med(cells),
                     description_numbers_found_in_table=mean(cov))
        else:
            n_lines, rep, prec, cov, fmt = [], [], [], [], []
            for r in recs:
                lines = [x.strip() for x in r["text"].splitlines() if x.strip()]
                n_lines.append(len(lines))
                rep.append(1 - len(set(lines)) / len(lines) if lines else 0)
                fmt.append(sum(":" in x for x in lines) / len(lines) if lines else 0)
                vals = nums("\n".join(x.rsplit(":", 1)[-1] for x in lines))
                page = nums(m[r["idx"]]["text"])
                p, c = share(vals, page), share(page, nums(r["text"]))
                if p is not None:
                    prec.append(p)
                if c is not None:
                    cov.append(c)
            s.update(lines_median=med(n_lines), empty_share=round(sum(n == 0 for n in n_lines) / len(recs), 4),
                     repeated_line_share=mean(rep), label_value_format_share=mean(fmt),
                     list_numbers_found_in_page_text=mean(prec), page_text_numbers_found_in_list=mean(cov))
        res[name] = s
        print(f"[check] {name}: {json.dumps(s)}", flush=True)
        step = max(1, len(recs) // max(1, a.dump))
        for r in recs[::step][: a.dump]:
            d[r["idx"]]["image"].convert("RGB").save(f"{a.out}/{name}_{r['idx']}.jpg")
            print(f"--- {name} row {r['idx']} ({r['finish']}, {r['n_tokens']} tokens)\n{r['text'][:1200]}")
    json.dump(res, open(f"{a.out}/check.json", "w"), indent=1)
    ok = all(v["docid_mismatch"] == 0 for v in res.values())
    print("HEALTH", "OK" if ok else "FAIL"); sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
