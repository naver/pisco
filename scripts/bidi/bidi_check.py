"""Gate 0(b) and 0(c) of campaign bidi: is the slot-to-slot bidirectional forward correct on the real model, and does
the mask move the slots at all? No training. One GPU, about 15 minutes.

    expmon launch --exp bidi --stage G0 scripts/bidi/bidi_check.sbatch [--model expQ/firstshot/D/model] [--rows 64]

On N text passages of eval_data/text_mrqa_ood_1500 (first chunk of each, at most 256 tokens, built by the eval's own
collator), in fp32 and bf16, batches of 8 (left-padded):
  (i)   flag OFF = today's model: slots of BidiPISCO equal the slots of the stock PISCO, max |diff| = 0.
        The stock model is loaded with the attention kernel left unset, BidiPISCO with sdpa written out: the equality
        also shows that "unset" is sdpa.
  (ii)  flag ON, text untouched: the compressor's last hidden states at text positions equal those of the same explicit
        mask with nothing opened (must be 0, both precisions). That explicit mask against the flag-off model is
        reported apart: on a batch with no padding the stock model takes SDPA's is_causal path and the flag an explicit
        mask, two kernels that agree up to rounding (bar: minimum slot cosine 0.9999 in fp32; measured 2026-12-29:
        text max |diff| 0.0043 in fp32, so an absolute bar of 1e-5 against the flag-off model cannot hold).
  (iii) flag ON, no padding leak (fp32): a row alone against the same row in its padded batch of 8, slot by slot,
        minimum cosine >= 0.999. The stock model's own figure is printed beside it.
  (c)   flag ON against OFF (fp32, same rows): slot cosine. A WIRING check (owner 2026-12-30): the mask must reach the
        slots, minimum cosine under 0.99. It says nothing about usefulness: the share of slots under 0.99 was 91% on
        the start model, 11.5% after 20 causal steps, 3.5% after 20 steps with the flag, 47% on the finished causal
        reference (jobs 208673, 208680, 208677, 208678). The distribution is printed and decides nothing.
"""
import argparse
import gc
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import datasets  # noqa: E402

import eval_mm_docqa as E  # noqa: E402
from bidi_pisco import BidiPISCO, full_attention_layers  # noqa: E402
from pisco.mm_utils import MMChunkBatch, collate_compressor  # noqa: E402
from pisco.model import PISCO  # noqa: E402

DEV = "cuda"


def load(cls, path, dtype, **kw):
    m = cls.from_pretrained(path, torch_dtype=dtype, frozen_base_dtype=None, **kw)
    return m.to(DEV).eval()


def free():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def debug_masks(m, coll, chunks, tap, say):
    """First padded batch: what mask the full-attention layers get, and where flag off and the explicit mask differ."""
    import bidi_pisco as BP
    mem_id = m.compressor_tokenizer.mem_token_id
    comp = collate_compressor(chunks[:8], coll, coll.vision_ids)
    ids, mask = comp["compressor_input_ids"].to(DEV), comp["compressor_attention_mask"].to(DEV)
    seen = {}
    orig = BP.ctx_mask

    def spy(ctx, hidden, stock):
        out = orig(ctx, hidden, stock)
        seen.update(stock=ctx["stock"], mask=out, hdtype=hidden.dtype)
        return out

    BP.ctx_mask = spy
    try:
        m.config.bidi_slots = False
        e_off = m.compress(ids, mask).float().cpu(); h_off = tap.h.clone()
        m.config.bidi_slots, m.config.bidi_pairs = True, False
        e_none = m.compress(ids, mask).float().cpu(); h_none = tap.h.clone()
        e_none2 = m.compress(ids, mask).float().cpu()
        m.config.bidi_slots = False
        e_off2 = m.compress(ids, mask).float().cpu()
    finally:
        BP.ctx_mask = orig
        m.config.bidi_pairs = True
    st, mk = seen["stock"], seen["mask"]
    say(f"[debug] stock mask: {'None' if st is None else (str(st.dtype), tuple(st.shape))}; ours: {mk.dtype} {tuple(mk.shape)}; "
        f"equal: {None if st is None else bool(torch.equal(st, mk))}; hidden dtype {seen['hdtype']}")
    say(f"[debug] repeat of flag off: {(e_off - e_off2).abs().max():.3g}; repeat of explicit: {(e_none - e_none2).abs().max():.3g}; "
        f"explicit vs off slots: {(e_none - e_off).abs().max():.3g}")
    real = mask.bool().cpu()
    for j in range(ids.shape[0]):
        d = (h_none[j] - h_off[j])[real[j]].abs().max().item()
        dp = (h_none[j] - h_off[j])[~real[j]].abs().max().item() if (~real[j]).any() else 0.0
        say(f"[debug] row {j}: {int(real[j].sum())} real of {ids.shape[1]} tokens, max |diff| real {d:.3g}, pads {dp:.3g}, "
            f"NaN in pads off/explicit: {bool(torch.isnan(h_off[j][~real[j]]).any()) if (~real[j]).any() else False}/"
            f"{bool(torch.isnan(h_none[j][~real[j]]).any()) if (~real[j]).any() else False}")


def row_chunks(model, rows):
    """One MMChunkBatch per row: the first chunk of the row's first document, as the eval builds it."""
    coll = E.make_collator(model, topk=1, compressor_max_length=256, image_compr_rate=None, query_dependent=False,
                           chunk_docs=True)
    out = []
    for r in rows:
        b = coll.example_chunks([r["docs"][0] or " "], list(r.get("doc_images") or [])[:1], None)[0]
        assert not b.is_image[0]
        out.append(MMChunkBatch(input_ids=b.input_ids[:1], n_mems=b.n_mems[:1], is_image=[False]))
    return coll, out


class Tap:
    """The compressor's last hidden states (after the final norm), captured during compress()."""

    def __init__(self, model):
        norms = [m for n, m in model.compressor.named_modules() if n.endswith("language_model.norm")]
        assert len(norms) == 1, f"{len(norms)} modules named language_model.norm"
        self.h = None
        self.handle = norms[0].register_forward_hook(lambda mod, a, out: setattr(self, "h", out.detach().float().cpu()))


@torch.inference_mode()
def run(model, coll, chunks, bs, tap=None):
    """Slots per row (list of (n_i, hd) float32 cpu tensors) and, with a tap, the text hidden states per row."""
    mem_id = model.compressor_tokenizer.mem_token_id
    slots, text = [], []
    for i in range(0, len(chunks), bs):
        comp = collate_compressor(chunks[i:i + bs], coll, coll.vision_ids)
        ids, mask = comp["compressor_input_ids"].to(DEV), comp["compressor_attention_mask"].to(DEV)
        emb = model.compress(ids, mask).float().cpu()
        n = (ids == mem_id).sum(1).tolist()
        slots.extend(emb.split(n))
        if tap is not None:
            keep = (mask.bool() & (ids != mem_id)).cpu()
            text.extend(tap.h[j][keep[j]] for j in range(ids.shape[0]))
    return slots, text


def max_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def cosines(a, b):
    return torch.cat([F.cosine_similarity(x, y, dim=-1) for x, y in zip(a, b)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO, "expQ/firstshot/D/model"))
    ap.add_argument("--data", default=os.path.join(REPO, "eval_data/text_mrqa_ood_1500"))
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(REPO, "expQ/bidi/gate0"))
    ap.add_argument("--debug", action="store_true", help="print what mask the layers get on the first batch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = datasets.load_from_disk(a.data)["train"]
    step = len(ds) // a.rows
    rows = [ds[i * step] for i in range(a.rows)]       # spread over the six sources
    res, lines = {"rows": a.rows, "model": a.model}, []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    for name, dtype in (("fp32", "float32"), ("bf16", "bfloat16")):
        stock = load(PISCO, a.model, dtype)
        kern = getattr(full_attention_layers(stock.compressor)[0].self_attn.config, "_attn_implementation", None)
        coll, chunks = row_chunks(stock, rows)
        n_slots = sum(c.n_mems[0] for c in chunks)
        say(f"[{name}] stock model: attention kernel with the setting left unset = {kern}; {len(chunks)} rows, "
            f"{n_slots} slots, row lengths {min(len(c.input_ids[0]) for c in chunks)}-{max(len(c.input_ids[0]) for c in chunks)}")
        s_stock, _ = run(stock, coll, chunks, 8)
        s_stock_alone = run(stock, coll, chunks, 1)[0] if name == "fp32" else None
        stock = None
        free()

        m = load(BidiPISCO, a.model, dtype, attn_implementation="sdpa")
        tap = Tap(m)
        if a.debug:
            debug_masks(m, coll, chunks, tap, say)
        res["flag_saved"] = bool(m.config.bidi_slots)
        say(f"[{name}] flag as saved in the checkpoint: bidi_slots={bool(m.config.bidi_slots)}")
        m.config.bidi_slots = False            # a checkpoint trained with the flag loads with it on: set the off state here
        s_off, t_off = run(m, coll, chunks, 8, tap)
        d_off = max_diff(s_off, s_stock)
        res[f"off_maxdiff_{name}"] = d_off
        say(f"[{name}] (i) flag OFF against the stock model: max |diff| over {n_slots} slots = {d_off:.3g}  (bar 0)")

        m.config.bidi_slots = True
        m._bidi_assert_ready()
        m.config.bidi_pairs = False
        s_none, t_none = run(m, coll, chunks, 8, tap)
        m.config.bidi_pairs = True
        s_on, t_on = run(m, coll, chunks, 8, tap)
        d_text_ctl, d_text_off = max_diff(t_on, t_none), max_diff(t_on, t_off)
        d_none = max_diff(s_none, s_off)
        res[f"text_maxdiff_vs_explicit_causal_{name}"], res[f"text_maxdiff_vs_off_{name}"] = d_text_ctl, d_text_off
        res[f"explicit_causal_vs_off_slots_{name}"] = d_none
        c_kern = cosines(s_none, s_off)
        res[f"kernel_min_cos_{name}"] = c_kern.min().item()
        say(f"[{name}] (ii) flag ON, text positions: max |diff| against the explicit mask with nothing opened = "
            f"{d_text_ctl:.3g} (bar 0). The explicit mask with nothing opened against the flag-off model (two SDPA "
            f"kernels on batches with no padding, rounding only): text max |diff| {d_text_off:.3g}, slots max |diff| "
            f"{d_none:.3g}, minimum slot cosine {c_kern.min():.6f} (bar 0.9999 in fp32), under 0.99: "
            f"{100 * (c_kern < 0.99).float().mean():.1f}% of slots")
        cos = cosines(s_on, s_off)
        res[f"on_off_median_cos_{name}"] = cos.median().item()
        res[f"on_off_min_cos_{name}"] = cos.min().item()
        res[f"on_off_share_under_0.99_{name}"] = (cos < 0.99).float().mean().item()
        res[f"on_off_share_under_0.9_{name}"] = (cos < 0.9).float().mean().item()
        say(f"[{name}] (c) flag ON against OFF, slot cosine: median {cos.median():.4f}, mean {cos.mean():.4f}, "
            f"min {cos.min():.4f}, under 0.99: {100 * (cos < 0.99).float().mean():.1f}%, under 0.9: "
            f"{100 * (cos < 0.9).float().mean():.1f}%")
        if name == "fp32":
            s_on_alone, _ = run(m, coll, chunks, 1)
            c_pad = cosines(s_on_alone, s_on)
            c_pad_stock = cosines(s_stock_alone, s_stock)
            res["pad_min_cos_fp32"], res["pad_min_cos_stock_fp32"] = c_pad.min().item(), c_pad_stock.min().item()
            say(f"[fp32] (iii) flag ON, a row alone against the row in its padded batch of 8: minimum slot cosine "
                f"{c_pad.min():.6f} (bar 0.999); the stock model: {c_pad_stock.min():.6f}")
        tap.handle.remove()
        m = tap = None
        free()

    b = (res["off_maxdiff_fp32"] == 0 and res["off_maxdiff_bf16"] == 0
         and res["text_maxdiff_vs_explicit_causal_fp32"] == 0 and res["text_maxdiff_vs_explicit_causal_bf16"] == 0
         and res["kernel_min_cos_fp32"] >= 0.9999 and res["pad_min_cos_fp32"] >= 0.999)
    res["on_off_min_cos_fp32"] = min(res.get("on_off_min_cos_fp32", 1.0), 1.0)
    c = res["on_off_min_cos_fp32"] < 0.99
    res["gate_b"], res["gate_c"] = ("PASS" if b else "FAIL"), ("PASS" if c else "FAIL")
    say(f"gate 0(b) correct forward: {res['gate_b']}   gate 0(c) wiring, the mask reaches the slots: {res['gate_c']}")
    open(os.path.join(a.out, "bidi_check.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(a.out, "bidi_check.json"), "w"), indent=1)
    print(f"RESULT gate_b={res['gate_b']} gate_c={res['gate_c']} flag_saved={res['flag_saved']} off_maxdiff_fp32={res['off_maxdiff_fp32']:.3g} "
          f"off_maxdiff_bf16={res['off_maxdiff_bf16']:.3g} text_maxdiff_fp32={res['text_maxdiff_vs_explicit_causal_fp32']:.3g} "
          f"kernel_min_cos_fp32={res['kernel_min_cos_fp32']:.6f} kernel_min_cos_bf16={res['kernel_min_cos_bf16']:.4f} "
          f"pad_min_cos={res['pad_min_cos_fp32']:.5f} on_off_median_cos={res['on_off_median_cos_fp32']:.4f} "
          f"share_under_0.9={res['on_off_share_under_0.9_fp32']:.3f}")


if __name__ == "__main__":
    main()
