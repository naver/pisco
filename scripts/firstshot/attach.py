"""First-shot stage-2 set: give the new rows their targets and the common 6-column schema
{image, text, title, docid, source, teacher_text}. CPU (SLURM).
  pages: text <- the teacher transcription (teacher_transcribe_vllm.py JSONL); when it has under --min_words words (a
         diagram or a screen with almost no text) the description is used as `text`, as for photos (their `text` is a
         caption). teacher_text <- the teacher description (teacher_describe_vllm.py JSONL). A row with neither, or
         whose docid is in --drop (overlap with an eval page), is left out. Transcriptions that stopped at the token
         cap are kept (counted): the training target is cut at 768 tokens anyway, EXCEPT degenerate ones: a
         transcription whose distinct 6-word windows are under --min_distinct of all its windows (the teacher looping
         on a screen or a table; 14% of app screens and 16% of tables hit the cap, job 196437) is replaced by the
         description, like a near-empty one.
  short: teacher_text <- "" for every row (the text task never reads it).
  python -u scripts/firstshot/attach.py pages --data data/firstshot_pages --tr <jsonl> --desc <jsonl> --out data/firstshot_pages_desc [--drop ids.json]
  python -u scripts/firstshot/attach.py short --data data/firstshot_short_texts --out data/firstshot_short_texts_desc
"""
import argparse, collections, json, os, sys
import datasets

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["pages", "short"])
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tr"); ap.add_argument("--desc"); ap.add_argument("--drop")
ap.add_argument("--min_words", type=int, default=5)
ap.add_argument("--min_distinct", type=float, default=0.5)
a = ap.parse_args()
assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
d = datasets.load_from_disk(a.data); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
if a.what == "short":
    d = d.add_column("teacher_text", [""] * len(d))
    datasets.DatasetDict({"train": d}).save_to_disk(a.out)
    print(f"[attach] short: {len(d)} rows -> {a.out}; HEALTH OK"); sys.exit(0)

def read(path, key):
    out, cap = {}, 0
    for line in open(path):
        r = json.loads(line); out[r["idx"]] = (r.get(key) or "").strip(); cap += r.get("finish") == "length"
    return out, cap
tr, tr_cap = read(a.tr, "text"); de, de_cap = read(a.desc, "teacher_text")


def distinct(t, n=6):
    w = t.split()
    g = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
    return len(set(g)) / len(g) if g else 1.0
drop = set(json.load(open(a.drop))) if a.drop else set()
src, ids = d["source"], d["docid"]
keep, text, teach, st = [], [], [], collections.defaultdict(collections.Counter)
for i in range(len(d)):
    s = st[src[i]]; s["rows"] += 1
    if ids[i] in drop:
        s["dropped_overlap"] += 1; continue
    t, de_i = tr.get(i, ""), de.get(i, "")
    if len(t.split()) < a.min_words:
        s["text_from_description_empty"] += 1; t = de_i
    elif distinct(t) < a.min_distinct:
        s["text_from_description_loop"] += 1; t = de_i
    s["description_loops"] += distinct(de_i) < a.min_distinct if de_i else 0
    if not t:
        s["dropped_no_target"] += 1; continue
    s["no_description"] += not de_i
    keep.append(i); text.append(t); teach.append(de_i); s["kept"] += 1
out = d.select(keep).remove_columns("text").add_column("text", text).add_column("teacher_text", teach)
out = out.select_columns(["image", "text", "title", "docid", "source", "teacher_text"])
datasets.DatasetDict({"train": out}).save_to_disk(a.out)
rep = {"rows_in": len(d), "rows_out": len(out), "transcriptions": len(tr), "descriptions": len(de),
       "transcriptions_at_cap": tr_cap, "descriptions_at_cap": de_cap, "by_source": {k: dict(v) for k, v in st.items()}}
json.dump(rep, open(os.path.join(a.out, "attach.json"), "w"), indent=1)
print("REPORT", json.dumps(rep))
ok = len(tr) >= 0.99 * len(d) and len(de) >= 0.99 * len(d) and len(out) >= 0.95 * (len(d) - len(drop))
print("HEALTH", "OK" if ok else "FAIL (teacher files incomplete or too many rows without a target)")
sys.exit(0 if ok else 3)
