"""Campaign rebuild, gate 1 for arm W (CAMPAIGN.md "Gate 1 for W"): 100 untrained LONG pdfa pages.

Port of scripts/slotcheck/build_dense100.py (build 191891) with the length rule turned around: a page qualifies when
its text layer has at least --min_tokens compressor tokens (default 1,536 = 2 x ae_target_max_tokens, so the page's
LAST 768-token window shares no token with the top window every stage-2 arm trains on), at most --max_tokens.
Source: TAIL of data/mm_pretrain_pdfa_1m (--scan rows), never a docid among the rows stage 2 trains on (first
--exclude_n rows of data/mm_pretrain_pdfa_1m_desc), one page per docid; the --n longest-but-capped pages are kept in
a seeded shuffle. Text is cleaned and tokenized exactly as the stage-2 collator does (escape_vision_tokens over
BaseCollator.clean_text, then the compressor tokenizer, no truncation).

Writes:
  eval_data/rebuild_long100<tag>   eval format of scripts/longdoc/mem_recall.py (doc_images=[page], gold [0]) plus
                                   `text` (the cleaned text layer) and `n_tokens`
  <out>/summary.json               counts, token distribution, docids
  python scripts/rebuild/build_long100.py --out expQ/rebuild/long100_<job> [--scan 60000] [--tag _smoke]
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=f"{ROOT}/data/mm_pretrain_pdfa_1m")
    ap.add_argument("--exclude", default=f"{ROOT}/data/mm_pretrain_pdfa_1m_desc")
    ap.add_argument("--exclude_n", type=int, default=80000)
    ap.add_argument("--scan", type=int, default=60000, help="rows read from the tail of --src")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min_tokens", type=int, default=1536, help="2 x 768: last window disjoint from the top one")
    ap.add_argument("--max_tokens", type=int, default=6000, help="drop extraction garbage (whole-PDF text layers)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix of the written set name (a smoke writes _smoke)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import datasets
    from datasets import Features, Image, Sequence, Value
    from transformers import AutoTokenizer
    from pisco.collator import BaseCollator
    from pisco.mm_utils import escape_vision_tokens
    t0 = time.time()

    def load(p):
        d = datasets.load_from_disk(p)
        return d["train"] if isinstance(d, datasets.DatasetDict) else d

    src, exc = load(a.src), load(a.exclude)
    trained_docids = set(exc.select(range(min(a.exclude_n, len(exc))))["docid"])
    lo = max(0, len(src) - a.scan)
    meta = src.select(range(lo, len(src))).select_columns(["text", "docid", "source"])
    texts, docids = meta["text"], meta["docid"]
    print(f"[long] src rows {len(src)}, scanning {lo}..{len(src)}; trained docids excluded {len(trained_docids)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    clean = lambda t: escape_vision_tokens(BaseCollator.clean_text(None, t))  # noqa: E731  (the collator's cleaning)
    # tokens >= words on this tokenizer: a page under min_tokens/4 words cannot reach min_tokens, skip it unread
    cand = [k for k, t in enumerate(texts) if t and docids[k] not in trained_docids
            and len(t.split()) >= a.min_tokens // 4]
    n_excl = sum(1 for d in docids if d in trained_docids)
    cleaned = {k: clean(texts[k]) for k in cand}
    ntoks = [len(x) for x in tok([cleaned[k] for k in cand], add_special_tokens=False)["input_ids"]]
    pool = [(n, k) for n, k in zip(ntoks, cand) if a.min_tokens <= n <= a.max_tokens]
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    picked, seen = [], set()
    for n, k in pool:
        if docids[k] in seen:
            continue
        picked.append((n, k)); seen.add(docids[k])
        if len(picked) == a.n:
            break
    assert len(picked) == a.n, f"only {len(picked)} pages in [{a.min_tokens}, {a.max_tokens}] tokens: raise --scan"
    idx = [lo + k for _, k in picked]
    sel = src.select(idx)
    assert not (set(sel["docid"]) & trained_docids)
    raw = sel.cast_column("image", Image(decode=False))["image"]   # original bytes: no JPEG re-encode
    imgs = [{"bytes": r["bytes"], "path": None} for r in raw]
    feat = Features({"query_id": Value("string"), "source": Value("string"), "query": Value("string"),
                     "answers": Sequence(Value("string")), "docs": Sequence(Value("string")),
                     "doc_images": Sequence(Image()), "gold_positions": Sequence(Value("int64")),
                     "text": Value("string"), "n_tokens": Value("int64")})
    ev = datasets.Dataset.from_dict({
        "query_id": [f"long_{d}" for d in sel["docid"]], "source": ["pdfa_long"] * len(idx),
        "query": ["Transcribe the page."] * len(idx), "answers": [[] for _ in idx], "docs": [[""] for _ in idx],
        "doc_images": [[im] for im in imgs], "gold_positions": [[0] for _ in idx],
        "text": [cleaned[k] for _, k in picked], "n_tokens": [n for n, _ in picked]}, features=feat)
    ev_path = f"{ROOT}/eval_data/rebuild_long100{a.tag}"
    if os.path.exists(ev_path):
        print(f"[long] exists, kept: {ev_path}"); return 3
    ev.save_to_disk(ev_path)
    toks = [n for n, _ in picked]
    all_ok = [n for n in ntoks if n >= 769]
    summary = {"src": a.src, "rows_src": len(src), "scan_from": lo, "rows_scanned": len(texts),
               "scanned_rows_excluded_as_trained": n_excl, "candidates": len(cand), "pool": len(pool),
               "candidates_over_768": len(all_ok), "min_tokens": a.min_tokens, "max_tokens": a.max_tokens,
               "seed": a.seed, "eval_path": ev_path, "rows": len(idx), "tokens_mean": statistics.mean(toks),
               "tokens_median": statistics.median(toks), "tokens_min": min(toks), "tokens_max": max(toks),
               "docids": list(sel["docid"])}
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"RESULT arm=W_long100_build pages={len(idx)} tokens_min={min(toks)} tokens_median={statistics.median(toks):.0f} "
          f"tokens_max={max(toks)} pool={len(pool)} excluded_trained={n_excl} ok={len(idx) == a.n} -> {ev_path} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
