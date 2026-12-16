"""Do a chart row's caption (`text`) and teacher description (`teacher_text`) describe the same chart? CPU (SLURM).
Proxy: share of the caption's numbers found in the description. Saves a few images of rows with no shared number."""
import collections, json, os, re, sys
import datasets
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
d = datasets.load_from_disk(f"{ROOT}/data/firstshot_s2_charts")["train"]
m = d.remove_columns(["image"])
nums = lambda t: set(re.findall(r"\d+(?:\.\d+)?", t.replace(",", "")))  # noqa: E731
none, n, shares, bad = 0, 0, [], []
for i, (t, tt) in enumerate(zip(m["text"], m["teacher_text"])):
    a = {x for x in nums(t) if not (len(x) == 4 and x[:2] in ("19", "20"))}      # years excluded
    if not a:
        continue
    n += 1; s = len(a & nums(tt or "")) / len(a); shares.append(s)
    if s == 0:
        none += 1; bad.append(i)
print(f"rows with a non-year number in the caption: {n} of {len(m)}; none of them in the description: {none} "
      f"({none / n:.3f}); mean share found {sum(shares) / n:.3f}")
for i in [3224] + bad[:3]:
    d[i]["image"].convert("RGB").save(f"{out}/row{i}.jpg")
    print(f"--- row {i}\n[text] {m[i]['text'][:300]}\n[teacher] {m[i]['teacher_text'][:300]}")
json.dump({"rows": len(m), "with_number": n, "no_shared_number": none, "bad_first": bad[:50]}, open(f"{out}/align.json", "w"))
print("HEALTH OK")
