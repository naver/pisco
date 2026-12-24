"""Campaign textslots, gate 0(b): is the vLLM transcriber the same as the recorded HF one? Stdlib only, no GPU.

  pick   writes the keys of 100 pages already transcribed by the HF path (scripts/slotcheck/transcribe_pages.py):
         the 4 pages of the first 9 / 8 / 8 questions per source (InfoVQA / MP-DocVQA / SlideVQA) of
         expQ/slotcheck/transcribe/questions.json. The vLLM cell then runs on exactly these pages
         (scripts/textslots/tx.sbatch … --only_keys).
  check  compares the two transcriptions page by page:
           word overlap  = shared words (multiset) / words of the longer text, mean over pages
           answer present = share of the picked questions with a reference answer string in one of their 4 texts
         PASS (exit 0) = mean word overlap >= --min_overlap (.90) AND the two answer-present shares within
         --max_gap points (3). Also printed: tokens at the cap, visual tokens (HF) against prompt tokens (vLLM, which
         count the page and about 30 prompt tokens), HF seconds per page. Exit 4 = FAIL, 2 = pages missing.

  python3 scripts/textslots/tx_check.py pick  --out expQ/textslots/gate0/keys_100.json
  python3 scripts/textslots/tx_check.py check --vllm expQ/textslots/gate0/tx_vllm_100.jsonl --out expQ/textslots/gate0/tx_check.json
"""
import argparse, collections, glob, json, re, statistics, sys

R = "/beegfs/scratch/user/hdejean/pisco/"
HF_DIR = R + "expQ/slotcheck/transcribe"
BASE = R + "expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520_mnt512_mm_docqa_1500_1m.json"
PER = {"infovqa": 9, "mpdocvqa": 8, "slidevqa": 8}
norm = lambda s: re.sub(r"\s+", " ", (s or "").lower()).strip()
words = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())


def picked():
    qmap = json.load(open(HF_DIR + "/questions.json"))
    recs = {r["query_id"]: r for r in json.load(open(BASE))["records"]}
    n, out = collections.Counter(), {}
    for q, keys in qmap.items():          # file order = the order the HF cell picked them
        s = recs[q]["source"]
        if n[s] < PER.get(s, 0):
            n[s] += 1; out[q] = keys
    return out, recs


def overlap(a, b):
    ca, cb = collections.Counter(words(a)), collections.Counter(words(b))
    m = max(sum(ca.values()), sum(cb.values()))
    return 1.0 if m == 0 else sum((ca & cb).values()) / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pick", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm", default=None)
    ap.add_argument("--min_overlap", type=float, default=0.90)
    ap.add_argument("--max_gap", type=float, default=3.0)
    a = ap.parse_args()
    qs, recs = picked()
    keys = sorted({k for v in qs.values() for k in v})
    if a.mode == "pick":
        json.dump(keys, open(a.out, "w"))
        print(f"{len(qs)} questions ({dict(collections.Counter(recs[q]['source'] for q in qs))}), {len(keys)} distinct pages -> {a.out}")
        return 0
    hf = {}
    for f in sorted(glob.glob(HF_DIR + "/shard?of4.json")):
        for r in json.load(open(f))["records"]:
            hf[r["key"]] = r
    vl = {}
    for line in open(a.vllm):
        r = json.loads(line); vl[r["key"]] = r
    miss = [k for k in keys if k not in vl or k not in hf]
    if miss:
        print(f"FAIL: {len(miss)} of {len(keys)} picked pages have no transcription on one side, e.g. {miss[:3]}"); return 2
    ov = [overlap(hf[k]["text"], vl[k]["text"]) for k in keys]

    def present(side, q):
        ans = [norm(x) for x in recs[q]["answers"] if norm(x)]
        return any(x in norm(side[k]["text"]) for k in qs[q] for x in ans)

    p_hf = sum(present(hf, q) for q in qs) / len(qs); p_vl = sum(present(vl, q) for q in qs) / len(qs)
    res = {"pages": len(keys), "questions": len(qs),
           "word_overlap_mean": round(statistics.mean(ov), 4), "word_overlap_median": round(statistics.median(ov), 4),
           "pages_overlap_under_0.8": sum(o < 0.8 for o in ov),
           "answer_present_hf": round(p_hf, 4), "answer_present_vllm": round(p_vl, 4),
           "answer_present_gap_pt": round(100 * (p_vl - p_hf), 1),
           "words_per_page_hf_mean": round(statistics.mean(len(words(hf[k]["text"])) for k in keys), 1),
           "words_per_page_vllm_mean": round(statistics.mean(len(words(vl[k]["text"])) for k in keys), 1),
           "at_token_cap_hf": sum(hf[k].get("new_tokens", 0) >= 1024 for k in keys),
           "at_token_cap_vllm": sum(vl[k].get("finish") == "length" for k in keys),
           "empty_hf": sum(not hf[k]["text"].strip() for k in keys), "empty_vllm": sum(not vl[k]["text"].strip() for k in keys),
           "visual_tokens_hf_mean": round(statistics.mean(hf[k]["visual_tokens"] for k in keys), 1),
           "prompt_tokens_vllm_mean": round(statistics.mean(vl[k].get("prompt_tokens", 0) for k in keys), 1),
           "hf_seconds_per_page_median": round(statistics.median(hf[k]["sec"] for k in keys), 2),
           "min_overlap": a.min_overlap, "max_gap_pt": a.max_gap}
    res["pass"] = bool(res["word_overlap_mean"] >= a.min_overlap and abs(res["answer_present_gap_pt"]) <= a.max_gap)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(f"  {k}: {v}")
    print("PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
