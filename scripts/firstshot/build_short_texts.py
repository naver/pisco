"""First-shot stage-2 set: SHORT TEXT rows (8-64 compressor tokens), so the compressor sees inputs the size of a
question (a median question is 12 tokens = 2 slots). CPU only (SLURM).

Rows {image: None, text, title, docid, source}: the stage-2 schema; a row with no image takes the text task in
MultimodalPretrainingCollator (rebuild 50% / continue 50%; on a short text "continue" compresses the first half and
predicts the second).
Half real questions, half short passages (whole sentences), both from maxoul/pisco_finetuning_data (TRAIN; the text
set of the PISCO paper), taken from different rows. Any text whose normalised string is a question of an eval set
(eval_data/*) is left out.
  python -u scripts/firstshot/build_short_texts.py --out data/firstshot_short_texts [--n 10000]
"""
import argparse, collections, json, os, random, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVALS = ["mm_docqa_1500_1m", "mm_naturalqa_1500", "text_hotpotqa_1500", "text_mrqa_ood_1500", "mm_docqa_longdoc_1m",
         "longdoc_text_1500", "longdoc_pages_1500_p10", "mm_mcq_1000"]


def norm(q):
    return re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import datasets
    from transformers import AutoTokenizer
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    block = set()
    for e in EVALS:
        p = os.path.join(ROOT, "eval_data", e)
        if not os.path.isdir(p):
            print(f"[block] {e} missing"); continue
        d = datasets.load_from_disk(p)
        d = d[list(d.keys())[0]] if isinstance(d, datasets.DatasetDict) else d
        block.update(norm(q) for q in d["query"])
    print(f"[block] {len(block)} eval question strings", flush=True)
    rng = random.Random(a.seed)
    ds = datasets.load_dataset("maxoul/pisco_finetuning_data", split="train", streaming=True).shuffle(
        seed=a.seed, buffer_size=5000)
    half = a.n // 2
    rows, seen, stats = [], set(), collections.Counter()
    nq = npass = 0
    for i, r in enumerate(ds):
        if nq >= half and npass >= a.n - half:
            break
        if i % 2 == 0 and nq < half:                       # even source rows -> a question
            t = " ".join((r.get("query") or "").split()); kind = "question"
        elif i % 2 == 1 and npass < a.n - half:            # odd source rows -> whole sentences of one document
            docs = [d for d in (r.get("docs") or []) if isinstance(d, str) and d.strip()]
            if not docs:
                continue
            sents = re.split(r"(?<=[.!?])\s+", " ".join(rng.choice(docs).split()))
            want = rng.randint(a.lo, a.hi); t = ""
            for s in sents:
                if t and ntok(t + " " + s) > want:
                    break
                t = (t + " " + s).strip()
            kind = "passage"
        else:
            continue
        k = norm(t)
        if not t or k in seen:
            stats[f"{kind}_dup_or_empty"] += 1; continue
        if k in block:
            stats[f"{kind}_in_eval"] += 1; continue
        n = ntok(t)
        if not a.lo <= n <= a.hi:
            stats[f"{kind}_out_of_range"] += 1; continue
        seen.add(k)
        rows.append({"image": None, "text": t, "title": "", "docid": f"short:{i}", "source": f"short/{kind}", "_n": n})
        if kind == "question":
            nq += 1
        else:
            npass += 1
        if len(rows) % 2000 == 0:
            print(f"[short] {len(rows)} rows (questions {nq}, passages {npass}; source rows read {i + 1})", flush=True)
    rng.shuffle(rows)
    lens = {k: sorted(r["_n"] for r in rows if r["source"] == f"short/{k}") for k in ("question", "passage")}
    rep = {"rows": len(rows), "questions": nq, "passages": npass, "left_out": dict(stats),
           "tokens": {k: {"p10": v[len(v) // 10], "p50": v[len(v) // 2], "p90": v[9 * len(v) // 10]} for k, v in lens.items() if v}}
    feats = datasets.Features({"image": datasets.Image(), "text": datasets.Value("string"),
                               "title": datasets.Value("string"), "docid": datasets.Value("string"),
                               "source": datasets.Value("string")})
    out = datasets.Dataset.from_dict({k: [r[k] for r in rows] for k in feats}, features=feats)
    datasets.DatasetDict({"train": out}).save_to_disk(a.out)
    json.dump(rep, open(os.path.join(a.out, "build.json"), "w"), indent=1)
    print("REPORT", json.dumps(rep)); print("e.g.", [r["text"] for r in rows[:4]])
    ok = len(rows) == a.n
    print("HEALTH", "OK" if ok else f"FAIL: {len(rows)} rows of {a.n}")
    return 0 if ok else 3


if __name__ == "__main__":
    rc = main(); sys.stdout.flush(); os._exit(rc)
