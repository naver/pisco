"""Chart rows: does the caption (`text`) share a topic word with the teacher description? CPU (SLURM).
Topic word = a caption word of 5+ letters that is in under 2% of all captions (so not 'statistic', 'percent', ...)."""
import collections, os, re, random
import datasets
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
m = datasets.load_from_disk(f"{ROOT}/data/firstshot_s2_charts")["train"].remove_columns(["image"])
W = lambda t: set(re.findall(r"[a-z]{5,}", t.lower()))  # noqa: E731
T, D = [W(t) for t in m["text"]], [W(t or "") for t in m["teacher_text"]]
df = collections.Counter(w for t in T for w in t)
rare = [{w for w in t if df[w] < 0.02 * len(T)} for t in T]
ok = [i for i, r in enumerate(rare) if len(r) >= 3]
zero = [i for i in ok if not (rare[i] & D[i])]
random.seed(0); perm = list(range(len(T))); random.shuffle(perm)
zero_shuf = [i for i in ok if not (rare[i] & D[perm[i]])]
print(f"captions with 3+ topic words: {len(ok)} of {len(T)}; no topic word in OWN description: {len(zero)} "
      f"({len(zero) / len(ok):.3f}); in a RANDOM row's description (floor of the proxy): {len(zero_shuf) / len(ok):.3f}")
for i in random.sample(zero, 6):
    print(f"--- row {i}\n[text] {m[i]['text'][:220]}\n[teacher] {m[i]['teacher_text'][:220]}")
print("HEALTH OK")
