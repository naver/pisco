"""Is the teacher's transcription a faithful target? On PDF pages that carry a true text layer (`text`), compare the
uncompressed model's transcription (teacher_transcribe_vllm.py JSONL) with it. CPU (SLURM).
word recall = share of the text layer's words (multiset) found in the transcription; word precision = the reverse.
Also prints, for any JSONL, the share of rows at the token cap, empty rows and the length distribution per source.
  python -u scripts/firstshot/check_transcription.py --data data/mm_pretrain_pdfa_1m_desc --jsonl <tr.jsonl> [--no_ref]
"""
import argparse, collections, json, re, statistics, sys
import datasets

W = re.compile(r"[a-z0-9]+")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--jsonl", required=True)
ap.add_argument("--no_ref", action="store_true", help="the set has no true text: length / cap statistics only")
a = ap.parse_args()
d = datasets.load_from_disk(a.data); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
rows = [json.loads(l) for l in open(a.jsonl)]
src = d.select_columns(["source", "text"])
by = collections.defaultdict(list)
rec, prec = [], []
for r in rows:
    row = src[r["idx"]]; t = r.get("text", r.get("teacher_text", ""))
    hyp = collections.Counter(W.findall(t.lower()))
    by[row["source"]].append((sum(hyp.values()), r["finish"] == "length"))
    if not a.no_ref:
        ref = collections.Counter(W.findall(row["text"].lower()))
        if sum(ref.values()) >= 20:
            inter = sum((ref & hyp).values())
            rec.append(inter / sum(ref.values())); prec.append(inter / max(1, sum(hyp.values())))
for s, v in sorted(by.items()):
    w = sorted(x[0] for x in v)
    print(f"[len] {s}: n {len(v)}, words p10/p50/p90 {w[len(w)//10]}/{w[len(w)//2]}/{w[9*len(w)//10]}, "
          f"empty (<3 words) {sum(x < 3 for x in w)/len(w):.1%}, at the token cap {sum(x[1] for x in v)/len(v):.1%}")
if rec:
    rs = sorted(rec)
    print(f"[ref] n {len(rec)} pages: word recall mean {statistics.mean(rec):.3f} (p10 {rs[len(rs)//10]:.3f}, median "
          f"{rs[len(rs)//2]:.3f}); word precision mean {statistics.mean(prec):.3f}; pages under .80 recall "
          f"{sum(x < .8 for x in rec)/len(rec):.1%}")
