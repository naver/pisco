"""Answer NLL on held-out rows at several slot budgets, paired between runs (docs/matryoshka.md, cheap test).

  python scripts/nested/nll_nested.py --runs ctl=<run dir> nested=<run dir> --n 300 --out <json>

Rows: rebuilt exactly as train_nested.py builds them (same split seed), then the 64 held-out rows plus the LAST
rows of the shuffled training set, which a run of --max_seen_rows examples never reached.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets
import torch
from omegaconf import OmegaConf

from nested_budget import NestedFineTuningCollator, NestedPISCO
from train_nested import SPLIT_SEED


def load_rows(cfg, n, max_seen_rows):
    def one(spec):
        path, _, cap = spec.rpartition(":") if ":" in spec and spec.rsplit(":", 1)[-1].isdigit() else (spec, "", "")
        d = datasets.load_from_disk(path)
        if isinstance(d, datasets.DatasetDict):
            d = d["train"]
        return d.select(range(min(len(d), int(cap)))) if cap else d
    specs = [t.strip() for t in str(cfg.data.training_dataset).split(",") if t.strip()]
    ds = one(specs[0]) if len(specs) == 1 else datasets.concatenate_datasets([one(t) for t in specs]).shuffle(seed=42)
    ds = ds.select(range(min(len(ds), cfg.data.samples)))
    ds = ds.train_test_split(test_size=min(64, len(ds) // 10), seed=SPLIT_SEED)
    train, test = ds["train"].shuffle(seed=42), ds["test"]
    extra = max(0, n - len(test))
    assert len(train) - extra >= max_seen_rows, "held-out tail overlaps the rows a run trained on"
    return [test[i] for i in range(min(n, len(test)))] + [train[i] for i in range(len(train) - extra, len(train))]


def boot(d, B=5000, seed=0):
    r = random.Random(seed); n = len(d); m = sorted(sum(r.choices(d, k=n)) / n for _ in range(B))
    return sum(d) / n, m[int(.025 * B)], m[int(.975 * B)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir (holds model/ and training_config.yaml)")
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max_seen_rows", type=int, default=60 * 64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    cfg = OmegaConf.load(os.path.join(next(iter(runs.values())), "training_config.yaml"))
    rows = load_rows(cfg, args.n, args.max_seen_rows)
    print(f"{len(rows)} held-out rows", flush=True)
    ck = {k: v for k, v in dict(cfg.collator_kwargs).items() if not k.startswith("nested_")}
    res = {}
    for name, d in runs.items():
        model = NestedPISCO.from_pretrained(os.path.join(d, "model")).cuda().eval()
        for s in args.strides:
            coll = NestedFineTuningCollator(compressor_tokenizer=model.compressor_tokenizer,
                                            decoder_tokenizer=model.decoder_tokenizer, compr_rate=model.compr_rate,
                                            image_processor=model.image_processor, nested_strides=[s], **ck)
            nll, slots = [], []
            for row in rows:
                b = {k: v.cuda() for k, v in coll.torch_call([row]).items() if torch.is_tensor(v)}
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    nll.append(float(model(**b)["loss"]))
                slots.append(int((b["decoder_input_ids"] == model.decoder_tokenizer.mem_token_id).sum()))
            res[f"{name}/{s}"] = {"nll": nll, "slots": slots}
            print(f"NLL run={name} stride={s} mean_nll={sum(nll)/len(nll):.4f} mean_slots={sum(slots)/len(slots):.1f}",
                  flush=True)
        del model; torch.cuda.empty_cache()
    names = list(runs)
    for s in args.strides:   # paired: every other run minus the first, same rows, same budget
        for other in names[1:]:
            d = [a - b for a, b in zip(res[f"{other}/{s}"]["nll"], res[f"{names[0]}/{s}"]["nll"])]
            m, lo, hi = boot(d)
            print(f"PAIRED stride={s} {other}-{names[0]} dNLL={m:+.4f} [{lo:+.4f}, {hi:+.4f}] n={len(d)}")
    for name in names:       # cost of a smaller budget inside one run
        for s in args.strides[1:]:
            d = [a - b for a, b in zip(res[f"{name}/{s}"]["nll"], res[f"{name}/{args.strides[0]}"]["nll"])]
            m, lo, hi = boot(d)
            print(f"BUDGET run={name} stride{s}-stride{args.strides[0]} dNLL={m:+.4f} [{lo:+.4f}, {hi:+.4f}] n={len(d)}")
    json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
