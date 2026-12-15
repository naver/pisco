"""Campaign qmem, arm QR (restate-then-answer; campaign_qmem/CAMPAIGN.md gate 4, owner REQUEST 2026-12-15 19:59).

Builds the arm's training rows: a copy of each finetune set of the control / arm Q2 with ONE column changed,
  mistral_label := "Question: <query, whitespace collapsed>\\nAnswer: <the original mistral_label>"   (RESTATE_FMT)
every other column (pages, docs, query, answers, ids) byte-identical, same rows, same order (so train.py's
concatenate -> shuffle(seed 42) -> select draws the same rows as arm Q2 at the same positions).
  data/mm_ft_docpages_20k_1m_teacher -> data/qmem_restate_docpages
  data/mm_ft_natural_8k_teacher      -> data/qmem_restate_natural
Then checks, on the rows the finetune takes (first 20,000 + first 8,000):
  copy    every column but mistral_label equal to the source (pyarrow ChunkedArray.equals), labels = RESTATE_FMT
  batches the finetune's own collator (MultimodalFineTuningCollator, finetune_mm.yaml kwargs, compress_query=True,
          query_compr_rate=2, batch of 1 as the finetune) on EVERY row: decoder prompt length <= 1024 (the finetune's
          decoder_max_length; one longer row would crash the run mid-epoch), the supervised tokens decode to
          "Question: ... Answer: <original label>", <MEM> counts consistent (the collator asserts it)
Exit 0 = both sets written and every check passed; 3 = a check failed; anything else = crash. RESULT line for expmon.
  python scripts/qmem/restate_build.py [--workers N] [--limit N (check only N rows per set: plumbing)]
"""
import argparse, json, os, statistics, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
START = f"{ROOT}/expQ/rebuild/P/model"
RESTATE_FMT = "Question: {q}\nAnswer: {a}"
SETS = [("docpages", f"{ROOT}/data/mm_ft_docpages_20k_1m_teacher", f"{ROOT}/data/qmem_restate_docpages", 20000),
        ("natural", f"{ROOT}/data/mm_ft_natural_8k_teacher", f"{ROOT}/data/qmem_restate_natural", 8000)]
DML = 1024          # finetune_mm.yaml collator_kwargs.decoder_max_length
QCR = 2             # arm Q2's question rate, held


def restate(q, a):
    return RESTATE_FMT.format(q=" ".join(str(q).split()), a=a)


def load_split(path):
    import datasets
    d = datasets.load_from_disk(path)
    return d["train"] if isinstance(d, datasets.DatasetDict) else d


def build(src, dest):
    import datasets
    split = load_split(src)
    if os.path.exists(dest):
        print(f"[build] {dest} exists: reusing it (checked below, never overwritten)")
        return len(split)
    qs, ls = list(split["query"]), list(split["mistral_label"])
    new = split.remove_columns("mistral_label").add_column("mistral_label", [restate(q, a) for q, a in zip(qs, ls)])
    assert new.column_names == split.column_names, (new.column_names, split.column_names)
    t = time.time()
    if os.path.exists(dest + ".tmp_build"):   # a save cut by a preemption: set aside, never deleted (hard rule 2)
        os.rename(dest + ".tmp_build", f"{dest}.VOID_partial_{int(t)}")
    datasets.DatasetDict({"train": new}).save_to_disk(dest + ".tmp_build")
    os.rename(dest + ".tmp_build", dest)
    print(f"[build] {dest}: {len(new)} rows written in {time.time() - t:.0f} s")
    return len(new)


def check_copy(src, dest):
    a, b = load_split(src), load_split(dest)
    bad = []
    if len(a) != len(b) or a.column_names != b.column_names or a.features != b.features:
        bad.append(f"shape/features differ: {len(a)} vs {len(b)}, {a.column_names} vs {b.column_names}")
        return bad
    for c in a.column_names:
        if c == "mistral_label":
            continue
        if not a.data.column(c).equals(b.data.column(c)):
            bad.append(f"column {c} differs")
    src_l = list(a["mistral_label"])
    want = [restate(q, l) for q, l in zip(list(a["query"]), src_l)]
    nbad = sum(x != y for x, y in zip(want, list(b["mistral_label"])))
    if nbad:
        bad.append(f"{nbad} labels are not RESTATE_FMT")
    empty = sum(not str(l).strip() for l in src_l)
    print(f"[copy] {os.path.basename(dest)}: {len(b)} rows, columns {b.column_names}, empty source labels {empty}, "
          f"problems {bad or 'none'}")
    return bad


_W = {}


def _init():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from types import SimpleNamespace
    from pisco.model import PISCO
    from pisco.mm_utils import load_image_processor
    from pisco.mm_collator import MultimodalFineTuningCollator
    cfg = json.load(open(f"{START}/config.json"))
    names = SimpleNamespace(decoder_model_name=cfg["decoder_model_name"], compressor_model_name=cfg["compressor_model_name"])
    dtok = PISCO.create_decoder_tokenizer(None, names)
    ctok = PISCO.create_compressor_tokenizer(None, names)
    proc = load_image_processor(f"{START}/compressor", min_pixels=cfg["image_min_pixels"], max_pixels=1003520)
    _W["dtok"] = dtok
    _W["coll"] = MultimodalFineTuningCollator(   # finetune_mm.yaml collator_kwargs + the arm's two; DML lifted to MEASURE
        compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg["compr_rate"], compressor_max_length=256,
        decoder_max_length=131072, image_processor=proc, image_compr_rate=None, topk_docs=4,
        compress_query=True, query_compr_rate=QCR)   # DML: a multiple of pad_to_multiple_of 64, else HF raises (199391)
    _W["sets"] = {name: load_split(dest) for name, _, dest, _ in SETS}


def _row(job):
    name, i = job
    if not _W:
        _init()
    try:
        return _row1(name, i)
    except Exception as e:   # a row the collator refuses would crash the finetune too: report every one, then fail
        return name, i, -1, 0, False, f"ERROR {type(e).__name__}: {str(e)[:300]}"


def _row1(name, i):
    row = _W["sets"][name][i]
    b = _W["coll"].torch_call([row])
    n_prompt = int(b["decoder_attention_mask"].sum())
    lab = b["labels"][0]
    sup = lab[lab != -100]
    text = _W["dtok"].decode(sup, skip_special_tokens=True)
    ans = _W["coll"].clean_text(row["mistral_label"]).partition("\nAnswer:")[2].strip()   # the original label
    ok = text.strip().startswith("Question:") and "\nAnswer:" in text and text.strip().endswith(ans[-40:])
    return name, i, n_prompt, int(sup.numel()), ok, text if i < 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    problems = []
    for name, src, dest, _ in SETS:
        build(src, dest)
        problems += [f"{name}: {p}" for p in check_copy(src, dest)]
    jobs = []
    for name, _, dest, cap in SETS:
        n = min(cap, len(load_split(dest)))
        idx = range(n) if not a.limit else sorted({k * n // a.limit for k in range(a.limit)})
        jobs += [(name, i) for i in idx]
    print(f"[batches] {len(jobs)} rows through the finetune collator on {a.workers} workers")
    t = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        res = pool.map(_row, jobs, chunksize=64)
    print(f"[batches] done in {time.time() - t:.0f} s")
    for name in [s[0] for s in SETS]:
        rs = [r for r in res if r[0] == name]
        lens, sup = [r[2] for r in rs], [r[3] for r in rs]
        over = [(r[1], r[2]) for r in rs if r[2] > DML]
        notok = [r[1] for r in rs if not r[4]]
        errs = [r for r in rs if r[2] < 0]
        for r in [r for r in rs if r[1] < 2 and r[2] >= 0] + errs[:5]:
            print(f"[sample] {name} row {r[1]} supervised text: {r[5]!r}")
        if errs:
            problems.append(f"{name}: {len(errs)} rows raised in the collator (rows {[r[1] for r in errs[:5]]})")
        print(f"[batches] {name}: rows {len(rs)}, prompt tokens median {statistics.median(lens):.0f} max {max(lens)} "
              f"(limit {DML}), over {len(over)} {over[:5]}, supervised tokens median {statistics.median(sup):.0f} "
              f"max {max(sup)}, label not restated {len(notok)} {notok[:5]}")
        if over:
            problems.append(f"{name}: {len(over)} rows over decoder_max_length {DML}")
        if notok:
            problems.append(f"{name}: {len(notok)} rows whose supervised tokens are not 'Question: ... Answer: <label>'")
    allr = [r[2] for r in res]
    print(f"RESULT rows={len(res)} max_prompt={max(allr)} over_dml={sum(x > DML for x in allr)} "
          f"label_bad={sum(not r[4] for r in res)} problems={len(problems)} "
          f"verdict={'PASS' if not problems else 'FAIL'} secs={time.time() - t0:.0f}")
    for p in problems:
        print("PROBLEM", p)
    sys.exit(3 if problems else 0)


if __name__ == "__main__":
    main()
