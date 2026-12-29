"""Bidirectional `<MEM>` slots for the compressor (campaign bidi, 2026-12-29). New file: `pisco/model.py` is untouched.

BidiPISCO = PISCO + one flag, `config.bidi_slots`:
  off  today's model, call for call (the wrapped layers pass their arguments through).
  on   in the compressor's FULL-ATTENTION layers, the `<MEM>` slots of a row attend to each other in both directions;
       every other token stays causal. The linear-attention layers (24 of 32 on Qwen3.5) are left alone: they keep
       the plain 2D mask, so their padding zeroing still runs (the leak of the old `bidirectional=True` path).

How: the compressor is called exactly as `PISCO.compress` calls it (2D mask, same position ids). Each full-attention
layer is wrapped: it takes the causal mask it was about to use and opens the slot-to-slot entries.
The `<MEM>`s sit at the tail of a row, so no text token sees a slot: text states do not change.

`config.bidi_pairs=False` (with the flag on) opens nothing: the same explicit mask, causal. It is the control that
runs a causal model through the attention kernel the flag uses (with no padding the stock model takes SDPA's
is_causal path, the flag an explicit mask: the same numbers up to rounding, which in bf16 is not small).

The flag is saved in the checkpoint's config.json. A checkpoint trained with it MUST be read through this class
(`scripts/bidi/eval_bidi.py`): the stock `PISCO` ignores the flag and would read it causally (the failure of
2026-11-02, a model trained bidirectional and read causal).
"""
import weakref
from typing import Optional

import torch

from pisco.model import PISCO


def open_slot_pairs(stock: Optional[torch.Tensor], mem: torch.Tensor) -> torch.Tensor:
    """The layer's own attention mask with the slot-to-slot entries opened.

    stock: what the full-attention layer was given: None (no padding: SDPA's is_causal path), a bool (B, 1, T, T)
    mask with True = attend, or an additive float mask of the same shape. mem: (B, T) bool, True at `<MEM>`.
    """
    B, T = mem.shape
    pair = (mem[:, :, None] & mem[:, None, :])[:, None]          # (B, 1, T, T): query slot, key slot, same row
    if stock is None:
        causal = torch.ones(T, T, dtype=torch.bool, device=mem.device).tril()
        return causal[None, None].expand(B, 1, T, T) | pair
    assert stock.dim() == 4 and stock.shape[-2:] == (T, T), f"layer mask {tuple(stock.shape)} for {T} tokens"
    pair = pair.to(stock.device)
    if stock.dtype == torch.bool:
        return stock | pair
    return stock.masked_fill(pair, 0.0)


def new_ctx(mem: torch.Tensor, attn: Optional[torch.Tensor] = None, pairs: bool = True) -> dict:
    """State of one compressor call. pairs=False opens nothing (the same explicit mask, causal): a control."""
    return {"mem": mem, "attn": attn, "mask": None, "calls": 0, "pairs": pairs}


def ctx_mask(ctx: dict, hidden: torch.Tensor, stock: Optional[torch.Tensor]) -> torch.Tensor:
    """The mask of this call, built at the first full-attention layer and reused by the others."""
    if ctx["mask"] is None:
        mem, T = ctx["mem"], hidden.shape[1]
        if mem.shape[1] != T:      # PISCO.compress dropped the pads of a one-row batch (one_row_pad_guard)
            assert mem.shape[0] == 1 and ctx["attn"] is not None, (
                f"{mem.shape[1]} ids for {T} hidden states in a batch of {mem.shape[0]}")
            mem = mem[:, ctx["attn"][0].bool()]
            assert mem.shape[1] == T
        mem = mem.to(hidden.device)
        ctx["mask"] = open_slot_pairs(stock, mem if ctx["pairs"] else torch.zeros_like(mem))
        ctx["stock"] = stock           # kept for diagnostics (bidi_check.py --debug)
    ctx["calls"] += 1
    return ctx["mask"]


def wrap_layer(layer, owner_ref):
    """Give ONE layer instance a subclass whose __call__ swaps in the slot mask BEFORE the layer's own __call__.

    Not a forward pre-hook: with gradient checkpointing the layer's forward is run a second time during backward,
    from the keyword arguments captured at the first call. A pre-hook would run again there, after compress() has
    returned, and hand the recomputation the causal mask: gradients of another forward than the one that gave the
    loss. Swapping the argument before the capture keeps both runs on the same mask (test_bidi.py tests it).
    owner_ref() is any object with a `_bidi_ctx` attribute (None = pass through).
    """
    base = layer.__class__

    def __call__(self, *args, **kwargs):
        ctx = getattr(owner_ref(), "_bidi_ctx", None)
        if ctx is not None:
            hidden = args[0] if args else kwargs["hidden_states"]
            kwargs["attention_mask"] = ctx_mask(ctx, hidden, kwargs.get("attention_mask"))
        return base.__call__(self, *args, **kwargs)

    layer.__class__ = type("Bidi" + base.__name__, (base,), {"__call__": __call__})


def full_attention_layers(model) -> list:
    return [m for m in model.modules() if getattr(m, "layer_type", None) == "full_attention"]


class BidiPISCO(PISCO):
    _bidi_ctx: Optional[dict] = None      # set for the duration of one compress() call

    def __init__(self, config):
        super().__init__(config)
        if not hasattr(self.config, "bidi_slots"):
            self.config.bidi_slots = False
        if not hasattr(self.config, "bidi_pairs"):
            self.config.bidi_pairs = True     # False (with bidi_slots on) = the explicit mask with NOTHING opened
        layers = full_attention_layers(self.compressor)
        ref = weakref.ref(self)
        for layer in layers:
            wrap_layer(layer, ref)
        self._bidi_n_layers = len(layers)
        self._bidi_impl = getattr(layers[0].self_attn.config, "_attn_implementation", None) if layers else None
        self._bidi_assert_ready()
        print(f"[bidi] bidi_slots={bool(self.config.bidi_slots)} bidi_pairs={bool(self.config.bidi_pairs)} "
              f"full-attention layers wrapped: {len(layers)} attention={self._bidi_impl}")

    def _bidi_assert_ready(self):
        if getattr(self.config, "bidi_slots", False):
            assert self._bidi_n_layers, "bidi_slots=True: the compressor has no layer marked full_attention"
            assert self._bidi_impl in ("sdpa", "eager"), (
                f"bidi_slots=True needs sdpa or eager attention in the compressor, got {self._bidi_impl!r}")

    def compress(self, input_ids, attention_mask, *args, **kwargs):
        if not getattr(self.config, "bidi_slots", False):
            return super().compress(input_ids, attention_mask, *args, **kwargs)
        mem = input_ids == self.compressor_tokenizer.mem_token_id
        self._bidi_ctx = new_ctx(mem, attention_mask, pairs=bool(getattr(self.config, "bidi_pairs", True)))
        try:
            out = super().compress(input_ids, attention_mask, *args, **kwargs)
            assert self._bidi_ctx["calls"] == self._bidi_n_layers, (
                f"slot mask applied in {self._bidi_ctx['calls']} of {self._bidi_n_layers} full-attention layers")
            return out
        finally:
            self._bidi_ctx = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """As PISCO.from_pretrained; `bidi_slots=<bool>` turns the flag on or off for a checkpoint that lacks it
        (the stock loader only overrides fields the saved config already has)."""
        flag, pairs = kwargs.pop("bidi_slots", None), kwargs.pop("bidi_pairs", None)
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if flag is not None:
            model.config.bidi_slots = bool(flag)
        if pairs is not None:
            model.config.bidi_pairs = bool(pairs)
        model._bidi_assert_ready()
        print(f"[bidi] loaded {pretrained_model_name_or_path}: bidi_slots={bool(model.config.bidi_slots)} "
              f"bidi_pairs={bool(model.config.bidi_pairs)}")
        return model
