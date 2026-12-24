"""Campaign textslots, gate 0(c) (hand-off 73925f): lay the vLLM page transcriptions out as the `tx_dir` that
scripts/slotcheck/build_text_sets.py reads, for ONE 500-question block of eval_data/mm_docqa_1500_1m. CPU (SLURM).

In : --tx   JSONL of scripts/textslots/transcribe_ft_vllm.py, lines {key,row,pos,text,n_tokens,prompt_tokens,finish}
            (comma-separated list allowed; a later line for the same page wins)
Out: <out>/questions.json   {query_id: [4 page keys]}, the block's questions (picker below) and
     transcribe_pages.page_key of each page
     <out>/shard0of1.json   {"records": [{key, text, new_tokens, sec, visual_tokens, prompt_tokens, finish, qids}]}
                            for exactly the block's pages. build_text_sets.py reads `text` only; `sec` is null and
                            `visual_tokens` is null (the vLLM lines carry the whole prompt's tokens, kept as
                            `prompt_tokens`).
     <out>/stats.json
Exit 4 naming the pages of the block that have no transcription, or when more than 2% of them are empty; nothing is
written then. Then, unchanged:
  rounds 1, 2:  scripts/slotcheck/build_text_sets.py --tx_dir <out> --n_shards 1 --round R --tag <tag> --out <audit dir>
  round 3:      scripts/textslots/build_text_sets_r3.py  (same arguments; see below)

The picker. Rounds 1 and 2 are transcribe_pages.pick_questions (imported, never edited): the r-th block of
167 / 167 / 166 rows per source in set order. A third block of that shape does not exist: each source has 500 rows, so
166 / 166 / 168 remain and pick_questions(ds, 4, 3) stops on its own assert. Round 3 here = those remaining rows, in
set order (`pick_round`). It is checked against every questions.json of the earlier blocks: no question twice.

  expmon launch --exp textslots --stage G0c scripts/textslots/cpu.sbatch tx_shards.py \
      --tx expQ/textslots/tx_eval/part_0.jsonl --round 1 --out expQ/textslots/tx_vl_r1
"""
import argparse, collections, glob, json, os, pathlib, sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "scripts/slotcheck"))
import transcribe_pages as TP  # noqa: E402  (module top is stdlib only)

_PICK = TP.pick_questions                 # the original picker, kept before any wrapper replaces the module's name
PER0 = dict(TP.PER_SOURCE)                # 167 / 167 / 166


def remainder(ds):
    """{source: rows left after two blocks of PER0}"""
    n = collections.Counter(ds["source"])
    return {s: n[s] - 2 * PER0[s] for s in PER0}


def pick_round(ds, topk, round_=1):
    """Same return as transcribe_pages.pick_questions. Rounds 1-2: that function. Round 3: the rows it leaves."""
    if round_ in (1, 2):
        return _PICK(ds, topk, round_)
    assert round_ == 3, f"round {round_}: only 1, 2, 3 exist"
    rem = remainder(ds)
    assert all(v > 0 for v in rem.values()) and sum(rem.values()) == sum(PER0.values()), f"remaining rows {rem}"
    seen, out = collections.Counter(), []
    for i, src in enumerate(ds["source"]):
        if src not in PER0:
            continue
        seen[src] += 1
        if seen[src] <= 2 * PER0[src]:
            continue
        row = ds[i]
        imgs = list(row.get("doc_images") or [])[:topk]
        assert imgs and all(x is not None for x in imgs), f"row {i}: a page without an image"
        out.append((i, str(row["query_id"]), imgs))
    got = collections.Counter(ds["source"][i] for i, _, _ in out)
    assert dict(got) == rem, f"picked {dict(got)}, expected {rem}"
    return out


def earlier_questions(out_dir):
    """query ids of every other block on disk: the recorded HF blocks and the vLLM blocks beside `out_dir`."""
    seen = {}
    pats = [str(REPO / "expQ/slotcheck/transcribe*/questions.json"), str(pathlib.Path(out_dir).resolve().parent / "*/questions.json")]
    for f in sorted({x for p in pats for x in glob.glob(p)}):
        if os.path.dirname(os.path.abspath(f)) == os.path.abspath(out_dir):
            continue
        seen[f] = set(json.load(open(f)))
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True)
    ap.add_argument("--round", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_path", default=str(REPO / "eval_data/mm_docqa_1500_1m"))
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=1024, help="the transcriber's cap, for the at-cap count")
    a = ap.parse_args()
    assert not os.path.exists(os.path.join(a.out, "questions.json")), f"refusing to overwrite {a.out}"

    tx, lines = {}, 0
    for f in a.tx.split(","):
        for ln in open(f):
            if ln.strip():
                r = json.loads(ln); tx[r["key"]] = r; lines += 1
    print(f"[tx_shards] {lines} lines, {len(tx)} distinct pages in {a.tx}", flush=True)

    import datasets
    ds = datasets.load_from_disk(a.data_path)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    qs = pick_round(ds, a.topk, a.round)
    qmap, pages = {}, collections.OrderedDict()
    for i, qid, imgs in qs:
        keys = [TP.page_key(im) for im in imgs]
        qmap[qid] = keys
        for j, k in enumerate(keys):
            pages.setdefault(k, {"loc": (i, j), "qids": []})["qids"].append(qid)
    by_src = collections.Counter(ds["source"][i] for i, _, _ in qs)
    print(f"[tx_shards] round {a.round}: {len(qs)} questions {dict(by_src)}, {sum(map(len, qmap.values()))} page slots, "
          f"{len(pages)} distinct pages", flush=True)

    fails = []
    if len(qs) != sum(PER0.values()):
        fails.append(f"{len(qs)} questions, expected {sum(PER0.values())}")
    for f, old in earlier_questions(a.out).items():
        both = old & set(qmap)
        same_round = f.rstrip("/").split("/")[-2] in (f"tx_vl_r{a.round}", "transcribe" if a.round == 1 else f"transcribe_r{a.round}")
        if same_round and old != set(qmap):
            fails.append(f"round {a.round} here differs from the recorded block {f}: {len(both)} shared of {len(old)}")
        if not same_round and both:
            fails.append(f"{len(both)} questions also in another block {f}")
        print(f"[tx_shards] {f}: {len(old)} questions, {len(both)} shared ({'same block' if same_round else 'other block'})", flush=True)
    miss = [k for k in pages if k not in tx]
    if miss:
        fails.append(f"{len(miss)} of {len(pages)} pages of the round have no transcription")
        for k in miss[:20]:
            print(f"[tx_shards] MISSING {k} row {pages[k]['loc'][0]} pos {pages[k]['loc'][1]} qids {pages[k]['qids'][:3]}", flush=True)
    recs = []
    for k, p in pages.items():
        if k in tx:
            r = tx[k]
            recs.append({"key": k, "text": r["text"], "new_tokens": r.get("n_tokens"), "sec": None, "visual_tokens": None,
                         "prompt_tokens": r.get("prompt_tokens"), "finish": r.get("finish"), "qids": p["qids"]})
    n = max(len(recs), 1)
    empty = sum(not r["text"].strip() for r in recs)
    cap = sum(r["finish"] == "length" or (r["new_tokens"] or 0) >= a.max_tokens - 2 for r in recs)
    words = sum(len(r["text"].split()) for r in recs) / n
    stats = {"round": a.round, "questions": len(qs), "by_source": dict(by_src), "pages": len(pages), "written": len(recs),
             "missing": len(miss), "empty": empty, "empty_share": round(empty / n, 4), "at_cap": cap,
             "at_cap_share": round(cap / n, 4), "words_per_page_mean": round(words, 1), "tx": a.tx, "data_path": a.data_path}
    print("[tx_shards] " + json.dumps(stats), flush=True)
    if empty > 0.02 * n:
        fails.append(f"{empty} of {n} transcriptions empty (> 2%)")
    if fails:
        print("[tx_shards] HEALTH FAIL: " + "; ".join(fails), flush=True)
        sys.exit(4)
    os.makedirs(a.out, exist_ok=True)
    TP.atomic_dump(qmap, os.path.join(a.out, "questions.json"))
    TP.atomic_dump({"args": vars(a), "records": recs}, os.path.join(a.out, "shard0of1.json"))
    TP.atomic_dump(stats, os.path.join(a.out, "stats.json"))
    print(f"[tx_shards] HEALTH OK -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
