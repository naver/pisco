"""Stage-2 number-list target, cut from each page's OWN text (no model): the lines / sentences of `text` that hold a
number, in page order. CPU (SLURM). `text` = the PDF text layer (data/firstshot_s2_pdfa) or the teacher transcription
(data/firstshot_s2_pages). The model-written list was dropped (2026-12-16 shake-out: values without labels).
A segment = a line; a line over --max_words words is split at sentence ends, and a still longer piece is cut to
--max_words words centred on its first number. Rows with fewer than --min_numbers numbers get no target.
Output JSONL {"idx","docid","source","task":"numbers","text","n_segments","n_numbers","kept_word_share"} + stats.
  cpu.sbatch scripts/qgen/build_number_lines.py --out data/qgen/targets pdfa=data/firstshot_s2_pdfa pages=data/firstshot_s2_pages
"""
import argparse, json, os, re, sys
import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAS = re.compile(r"\d")


def segments(text, max_words):
    for line in text.split("\n"):
        line = " ".join(line.split())
        if not line:
            continue
        parts = [line] if len(line.split()) <= max_words else re.split(r"(?<=[.;!?])\s+", line)
        for p in parts:
            if not HAS.search(p):
                continue
            w = p.split()
            if len(w) < 2 and len(re.sub(r'\D', '', p)) < 3:      # a bare list number or page number
                continue
            if len(w) > max_words:
                k = next(i for i, x in enumerate(w) if HAS.search(x))
                s = max(0, min(k - max_words // 2, len(w) - max_words))
                w = w[s: s + max_words]
            yield " ".join(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_words", type=int, default=24); ap.add_argument("--min_numbers", type=int, default=3)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats = {}
    for spec in a.specs:
        name, data = spec.split("=")
        d = datasets.load_from_disk(os.path.join(ROOT, data)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        m = d.remove_columns(["image"])
        n_out, words, segs, share, nl = 0, [], [], [], 0
        with open(f"{a.out}/{name}_numbers.jsonl", "w") as f:
            for i, r in enumerate(m):
                t = r["text"] or ""
                nl += "\n" in t
                seg = list(segments(t, a.max_words))
                tgt = "\n".join(seg)
                n_num = len(re.findall(r"\d+(?:[.,]\d+)*", tgt))
                if n_num < a.min_numbers:
                    continue
                n_out += 1; segs.append(len(seg)); words.append(len(tgt.split()))
                share.append(len(tgt.split()) / max(1, len(t.split())))
                f.write(json.dumps({"idx": i, "docid": r["docid"], "source": r["source"], "task": "numbers", "text": tgt,
                                    "n_segments": len(seg), "n_numbers": n_num, "kept_word_share": round(share[-1], 3)}) + "\n")
                if n_out in (1, 2000):
                    print(f"--- {name} row {i}\n{tgt[:700]}")
        q = lambda v: {"p10": sorted(v)[len(v) // 10], "p50": sorted(v)[len(v) // 2], "p90": sorted(v)[9 * len(v) // 10]}  # noqa: E731
        stats[name] = {"rows": len(m), "rows_with_a_target": n_out, "text_has_line_breaks_share": round(nl / len(m), 3),
                       "segments": q(segs), "target_words": q(words),
                       "kept_word_share": {k: round(v, 3) for k, v in q(share).items()}}
        print(f"[numbers] {name}: {json.dumps(stats[name])}", flush=True)
    json.dump(stats, open(f"{a.out}/numbers_stats.json", "w"), indent=1)
    print("HEALTH", "OK" if all(v["rows_with_a_target"] > 0 for v in stats.values()) else "FAIL")


if __name__ == "__main__":
    main()
