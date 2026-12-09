#!/usr/bin/env python
"""Campaign longread, arm F1 (CAMPAIGN.md "Feasibility gate"): audit the long-row set through the REAL finetune
collator. CPU only, no model weights: tokenizers + image processor of the start checkpoint expQ/rebuild/P/model.

Checks (each printed with its count and written to <built>/audit.json):
  long rows (all of them by default, else --n_long sampled): assert_consistent_n_mems passes, <MEM> slots per row
    (p50 >= 1,000, max >= 4,000), untruncated decoder prompt <= --dml (a longer row would be truncated by the collator
    and crash the run on the <MEM> assertion), gold-page position as a share of the row's pages (10 bins, 5-15% each);
  --n_same untouched rows: the arm's collator (topk_docs --topk, decoder_max_length --dml) on the BUILT row gives the
    same decoder ids and <MEM> count as the control's collator (its training_config.yaml kwargs) on the SOURCE row;
  the natural set: documents per row (> 4 would be un-cut by the raised topk_docs = a second change);
  disk: size of the built set and free space under the repo.
  python -u scripts/longread/audit_long_rows.py data/longread_docpages_v1 [--dml 6144] [--topk 40] [--n_long 0] [--n_same 200]
"""
import argparse, json, os, random, shutil, subprocess, sys
from collections import Counter
from multiprocessing import Pool

ROOT = "/beegfs/scratch/user/hdejean/pisco"
sys.path.insert(0, ROOT)
START = f"{ROOT}/expQ/rebuild/P/model"
CTL_CFG = f"{ROOT}/expQ/rebuild/ft_P_s42/training_config.yaml"
SRC = f"{ROOT}/data/mm_ft_docpages_20k_1m_teacher"
NAT = f"{ROOT}/data/mm_ft_natural_8k_teacher"
PX = 1003520
G = {}


def _load(path):
    import datasets
    d = datasets.load_from_disk(path)
    return d["train"] if isinstance(d, datasets.DatasetDict) else d


def _init(built, topk, dml):
    import yaml
    from pisco.model import PISCO, PISCOConfig
    from pisco.mm_collator import MultimodalFineTuningCollator
    from pisco.mm_utils import load_image_processor
    cfg = PISCOConfig.from_pretrained(START)
    cfg.compressor_model_name, cfg.decoder_model_name = f"{START}/compressor", START
    ctok, dtok = PISCO.create_compressor_tokenizer(None, cfg), PISCO.create_decoder_tokenizer(None, cfg)
    ip = load_image_processor(f"{START}/compressor", min_pixels=cfg.image_min_pixels, max_pixels=PX)
    kw = dict(yaml.safe_load(open(CTL_CFG))["collator_kwargs"])

    def coll(**over):
        return MultimodalFineTuningCollator(compressor_tokenizer=ctok, decoder_tokenizer=dtok, compr_rate=cfg.compr_rate,
                                            image_processor=ip, **{**kw, **over})
    G.update(ctl=coll(), arm=coll(topk_docs=topk, decoder_max_length=dml), wide=coll(topk_docs=topk, decoder_max_length=1 << 17),
             mem=dtok.mem_token_id, built=_load(built), src=_load(SRC), dml=dml,
             step=json.load(open(os.path.join(built, "long_rows.json"))).get("step", 1))   # built row i = source row i*step


def _call(c, row, i):
    import numpy as np, torch
    random.seed(i); np.random.seed(i % (2 ** 31)); torch.manual_seed(i)
    b = c.torch_call([row])
    ids = b["decoder_input_ids"][0][b["decoder_attention_mask"][0].bool()].tolist()
    return ids, sum(1 for t in ids if t == G["mem"])


def task(t):
    kind, i = t
    row = G["built"][i]
    try:
        if kind == "long":   # measured untruncated: the prompt length the arm's collator must hold
            ids, n = _call(G["wide"], row, i)
            g = [int(x) / len(row["docs"]) for x in (row["gold_positions"] or [])]
            return dict(kind=kind, i=i, pages=len(row["docs"]), n_mem=n, prompt=len(ids), over=len(ids) > G["dml"], gold=g)
        a_ids, a_n = _call(G["arm"], row, i)
        c_ids, c_n = _call(G["ctl"], G["src"][i * G["step"]], i)
        return dict(kind=kind, i=i, n_mem=a_n, ctl_n_mem=c_n, same_ids=a_ids == c_ids,
                    ctl_at_cap=len(c_ids) >= G["ctl"].decoder_max_length)   # control truncated: not a build error
    except Exception as e:
        return dict(kind=kind, i=i, err=repr(e)[:300])


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("built")
    ap.add_argument("--dml", type=int, default=6144)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--n_long", type=int, default=0, help="0 = every long row")
    ap.add_argument("--n_same", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    built = os.path.abspath(a.built)
    meta = json.load(open(os.path.join(built, "long_rows.json")))
    long_idx = sorted(int(k) for k in meta["long_rows"])
    rng = random.Random(0)
    if a.n_long:
        long_idx = sorted(rng.sample(long_idx, a.n_long))
    same_idx = sorted(rng.sample(sorted(set(range(meta["rows"])) - {int(k) for k in meta["long_rows"]}), a.n_same))
    tasks = [("long", i) for i in long_idx] + [("same", i) for i in same_idx]
    with Pool(a.workers, initializer=_init, initargs=(built, a.topk, a.dml)) as p:
        res = list(p.imap(task, tasks, chunksize=4))
    L = [r for r in res if r["kind"] == "long" and "err" not in r]
    S = [r for r in res if r["kind"] == "same" and "err" not in r]
    errs = [r for r in res if "err" in r]
    gold = [g for r in L for g in r["gold"]]
    bins = Counter(min(9, int(10 * g)) for g in gold)
    nat = Counter(len(x) for x in _load(NAT).select_columns(["docs"])["docs"])
    size = subprocess.run(["du", "-sb", built], capture_output=True, text=True).stdout.split()[0]
    out = {
        "built": built, "dml": a.dml, "topk": a.topk, "errors": len(errs), "error_examples": errs[:5],
        "long_rows": len(L), "long_rows_asked": len(long_idx),
        "slots_p50": pct([r["n_mem"] for r in L], .5), "slots_max": max((r["n_mem"] for r in L), default=None),
        "slots_by_pages": {p: pct([r["n_mem"] for r in L if r["pages"] == p], .5) for p in sorted({r["pages"] for r in L})},
        "prompt_max": max((r["prompt"] for r in L), default=None), "prompt_over_dml": sum(r["over"] for r in L),
        "gold_bins_pct": {b: round(100 * bins[b] / max(1, len(gold)), 1) for b in range(10)}, "gold_pages": len(gold),
        "same_rows": len(S), "same_ids": sum(r["same_ids"] for r in S),
        "same_n_mem": sum(r["n_mem"] == r["ctl_n_mem"] for r in S),
        "same_mismatch_ctl_at_cap": sum(1 for r in S if not r["same_ids"] and r["ctl_at_cap"]),
        "natural_docs_per_row": dict(sorted(nat.items())), "built_bytes": int(size),
        "free_gb": shutil.disk_usage(ROOT).free // 2 ** 30,
    }
    json.dump(out, open(os.path.join(built, "audit.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
