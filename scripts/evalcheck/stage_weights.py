"""How far does each training stage move each part of the model? (CPU, read-only)

For a list of checkpoints NAME=DIR and a list of pairs A:B, compares the saved trainable states
(compressor/compressor_state.pt, decoder_state.pt, connector.pt) of A and B.

Per part and per kind of weight:
  lora   : the adapters, compared as the update they apply (B @ A per module), so the number does not depend on how
           the update is split between the two factors. Reported: norm of the update in A, in B, norm of the change,
           change / norm in A, cosine between the two updates.
  other  : every other saved tensor (embeddings, merger, connector), compared entry by entry.
Also the share of entries that are bit-identical in A and B (a bf16 run can lose small updates).

  cpu.sbatch scripts/evalcheck/stage_weights.py --ckpt S1=… P=… --pair S1:P … --out expQ/evalcheck/stage_weights.json
"""
import argparse
import json
import os
from collections import defaultdict

import torch

FILES = {"compressor": "compressor/compressor_state.pt", "decoder": "decoder_state.pt", "connector": "connector.pt"}


def load(d, part):
    p = os.path.join(d, FILES[part])
    if not os.path.exists(p):
        return None
    sd = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and not torch.is_tensor(sd["state_dict"]):
        sd = sd["state_dict"]
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def kind(key):
    k = key.lower()
    if "lora_" in k:
        return "lora"
    if "visual" in k or "merger" in k or "vision" in k:
        return "vision"
    if "embed" in k:
        return "embed"
    return "other"


def lora_modules(sd):
    """{module prefix: (A, B)} for keys '<prefix>.lora_A.<adapter>.weight' / '<prefix>.lora_B.<adapter>.weight'."""
    out = defaultdict(dict)
    for k, v in sd.items():
        if ".lora_A." in k:
            out[k.split(".lora_A.")[0]]["A"] = v.float()
        elif ".lora_B." in k:
            out[k.split(".lora_B.")[0]]["B"] = v.float()
    return {m: (d["A"], d["B"]) for m, d in out.items() if "A" in d and "B" in d and d["A"].dim() == 2}


def frob_inner(A1, B1, A2, B2):
    """<B1 A1, B2 A2>_F without forming the products."""
    return float(((B1.T @ B2) * (A1 @ A2.T)).sum())


def compare(sa, sb):
    res = {}
    # adapters, as the update they apply
    la, lb = lora_modules(sa), lora_modules(sb)
    common = [m for m in la if m in lb and la[m][0].shape == lb[m][0].shape and la[m][1].shape == lb[m][1].shape]
    if common:
        na = nb = ip = 0.0
        ident = tot = 0
        for m in common:
            (A1, B1), (A2, B2) = la[m], lb[m]
            na += frob_inner(A1, B1, A1, B1)
            nb += frob_inner(A2, B2, A2, B2)
            ip += frob_inner(A1, B1, A2, B2)
            ident += int((A1 == A2).sum()) + int((B1 == B2).sum())
            tot += A1.numel() + B1.numel()
        d2 = max(na + nb - 2 * ip, 0.0)
        res["lora"] = dict(modules=len(common), only_a=len(la) - len(common), only_b=len(lb) - len(common),
                           norm_a=na ** .5, norm_b=nb ** .5, change=d2 ** .5,
                           rel_change=(d2 ** .5 / na ** .5) if na > 0 else None,
                           cosine=(ip / (na * nb) ** .5) if na > 0 and nb > 0 else None,
                           identical_share=ident / tot)
    # everything else, entry by entry
    g = defaultdict(lambda: dict(tensors=0, na=0.0, nb=0.0, d=0.0, ip=0.0, ident=0, tot=0))
    skipped = []
    for k, va in sa.items():
        if "lora_" in k.lower():
            continue
        vb = sb.get(k)
        if vb is None or vb.shape != va.shape:
            skipped.append(k)
            continue
        a, b = va.float(), vb.float()
        r = g[kind(k)]
        r["tensors"] += 1
        r["na"] += float((a * a).sum()); r["nb"] += float((b * b).sum())
        r["d"] += float(((a - b) ** 2).sum()); r["ip"] += float((a * b).sum())
        r["ident"] += int((a == b).sum()); r["tot"] += a.numel()
    for kd, r in g.items():
        res[kd] = dict(tensors=r["tensors"], norm_a=r["na"] ** .5, norm_b=r["nb"] ** .5, change=r["d"] ** .5,
                       rel_change=(r["d"] ** .5 / r["na"] ** .5) if r["na"] > 0 else None,
                       cosine=(r["ip"] / (r["na"] * r["nb"]) ** .5) if r["na"] > 0 and r["nb"] > 0 else None,
                       identical_share=r["ident"] / max(r["tot"], 1))
    res["_skipped"] = skipped[:8] + ([f"... {len(skipped)} in all"] if len(skipped) > 8 else [])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--pair", nargs="+", required=True, help="A:B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = dict(x.split("=", 1) for x in a.ckpt)
    out = {"ckpt": ck, "pairs": {}}
    cache = {}

    def get(name, part):
        if (name, part) not in cache:
            cache[(name, part)] = load(ck[name], part)
        return cache[(name, part)]

    for name in ck:   # what each file holds
        for part in FILES:
            sd = get(name, part)
            if sd is None:
                print(f"[keys] {name} {part}: no file"); continue
            kinds = defaultdict(lambda: [0, 0])
            for k, v in sd.items():
                kinds[kind(k)][0] += 1; kinds[kind(k)][1] += v.numel()
            dt = sorted({str(v.dtype) for v in sd.values()})
            print(f"[keys] {name} {part}: {len(sd)} tensors, dtypes {dt}, "
                  + ", ".join(f"{kd} {n} tensors / {e / 1e6:.1f}M" for kd, (n, e) in sorted(kinds.items()))
                  + f" | e.g. {list(sd)[:2]} … {list(sd)[-1]}", flush=True)
    for pr in a.pair:
        x, y = pr.split(":")
        out["pairs"][pr] = {}
        for part in FILES:
            sa, sb = get(x, part), get(y, part)
            if sa is None or sb is None:
                continue
            r = compare(sa, sb)
            out["pairs"][pr][part] = r
            for kd, v in r.items():
                if kd.startswith("_"):
                    if v: print(f"   skipped {v}")
                    continue
                f = lambda z: "   -  " if z is None else f"{z:6.3f}"
                print(f"{pr:16s} {part:10s} {kd:6s} norm_a {v['norm_a']:9.3f} norm_b {v['norm_b']:9.3f} "
                      f"change {v['change']:9.3f} rel {f(v['rel_change'])} cos {f(v['cosine'])} "
                      f"identical {100 * v['identical_share']:5.1f}%", flush=True)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
