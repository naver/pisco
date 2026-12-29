"""Tests of scripts/bidi/bidi_pisco.py on real Qwen3.5 layer classes (a tiny random model, CPU, no weights loaded).

    expmon launch --exp bidi --stage test scripts/qgen/cpu.sbatch scripts/bidi/test_bidi.py

1  the mask: slot-to-slot entries opened, nothing else, for the three forms a layer can be given
2  off state: wrapped layers with no context = the unwrapped model, bit for bit
3  the explicit mask with nothing opened = the stock causal model
4  slots on: text positions unchanged bit for bit, slot positions changed, every full-attention layer reached
5  padding: a row alone and the same row in a padded batch give the same slot states (as far as the stock model does)
6  gradient checkpointing: same gradients with and without it (the recomputation keeps the slot mask), and the test
   can see a mask change (control: nothing opened gives other gradients)
"""
import os
import sys
import weakref

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bidi_pisco import full_attention_layers, new_ctx, open_slot_pairs, wrap_layer  # noqa: E402

N_MEM = 4


class Owner:
    _bidi_ctx = None


def tiny():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
        linear_num_value_heads=8, layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        pad_token_id=0, attn_implementation="sdpa")
    return Qwen3_5ForCausalLM(cfg).eval()


def batch(lengths, T):
    """Left-padded rows; the last N_MEM tokens of every row are the slots (id 63)."""
    g = torch.Generator().manual_seed(1)
    ids = torch.zeros(len(lengths), T, dtype=torch.long)
    attn = torch.zeros(len(lengths), T, dtype=torch.long)
    for i, n in enumerate(lengths):
        ids[i, T - n:] = torch.randint(1, 60, (n,), generator=g)
        ids[i, T - N_MEM:] = 63
        attn[i, T - n:] = 1
    return ids, attn, ids == 63


def hidden(model, ids, attn):
    return model(input_ids=ids, attention_mask=attn, output_hidden_states=True, use_cache=False).hidden_states[-1]


def test_mask():
    mem = torch.tensor([[False, False, True, True], [False, True, True, True]])
    tril = torch.ones(4, 4, dtype=torch.bool).tril()
    want = tril[None, None].repeat(2, 1, 1, 1)
    want[0, 0, 2, 3] = True
    want[1, 0, 1, 2] = want[1, 0, 1, 3] = want[1, 0, 2, 3] = True
    assert torch.equal(open_slot_pairs(None, mem), want)
    stock = tril[None, None].repeat(2, 1, 1, 1)
    stock[1, 0, :, 0] = False                       # a pad key stays closed
    got = open_slot_pairs(stock, mem)
    assert torch.equal(got, want & stock | (want & ~tril)), "bool form"
    assert not got[1, 0, :, 0].any()
    f = torch.zeros(2, 1, 4, 4).masked_fill(~stock, float("-inf"))
    gf = open_slot_pairs(f, mem)
    assert torch.equal(gf == 0, got), "float form"
    assert torch.equal(open_slot_pairs(stock, torch.zeros_like(mem)), stock), "nothing to open = the stock mask"
    print("1 mask forms: ok")


def main():
    torch.set_num_threads(2)
    test_mask()
    model, owner = tiny(), Owner()
    ids, attn, mem = batch([20, 13, 9], 20)
    real = attn.bool()
    with torch.no_grad():
        ref = hidden(model, ids, attn)
        layers = full_attention_layers(model)
        assert len(layers) == 2
        ref_owner = weakref.ref(owner)
        for layer in layers:
            wrap_layer(layer, ref_owner)
        off = hidden(model, ids, attn)
        assert torch.equal(off, ref), "wrapped layers with no context changed the output"
        print("2 off state = the unwrapped model: ok (max |diff| 0)")

        owner._bidi_ctx = new_ctx(mem, attn, pairs=False)
        causal = hidden(model, ids, attn)
        assert owner._bidi_ctx["calls"] == 2
        d = (causal - ref)[real].abs().max().item()
        assert d <= 1e-5, f"explicit causal mask differs from the stock model by {d}"
        print(f"3 explicit mask, nothing opened = stock: ok (max |diff| {d:.1e})")

        owner._bidi_ctx = new_ctx(mem, attn)
        on = hidden(model, ids, attn)
        assert owner._bidi_ctx["calls"] == 2, "a full-attention layer was not reached"
        text = real & ~mem
        assert torch.equal(on[text], causal[text]), "a text position changed"
        dm = (on - causal)[mem].abs().max().item()
        assert dm > 1e-4, f"slot states did not move ({dm})"
        print(f"4 slots on: text unchanged (0), slots moved (max |diff| {dm:.2e}), 2 of 2 layers reached: ok")

        # 5 padding: row 1 (13 tokens) alone, without pads, against the same row inside the padded batch
        ids1, attn1, mem1 = ids[1:2, 7:], attn[1:2, 7:], mem[1:2, 7:]
        owner._bidi_ctx = None
        d_stock = (hidden(model, ids1, attn1)[0, -N_MEM:] - ref[1, -N_MEM:]).abs().max().item()
        owner._bidi_ctx = new_ctx(mem1, attn1)
        d_bidi = (hidden(model, ids1, attn1)[0, -N_MEM:] - on[1, -N_MEM:]).abs().max().item()
        assert d_bidi <= max(10 * d_stock, 1e-4), f"padding moves the slots: {d_bidi} (stock model {d_stock})"
        print(f"5 padding: slots of a row alone vs padded differ by {d_bidi:.1e} (stock model {d_stock:.1e}): ok")

    # 6 gradient checkpointing
    def grads(pairs, ckpt):
        model.train()
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.zero_grad()
        owner._bidi_ctx = new_ctx(mem, attn, pairs=pairs)
        h = hidden(model, ids, attn)
        owner._bidi_ctx = None          # as compress() does: the context is gone before backward
        h[mem].pow(2).sum().backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    g_plain, g_ckpt, g_causal = grads(True, False), grads(True, True), grads(False, True)
    rel = ((g_plain - g_ckpt).norm() / g_plain.norm()).item()
    ctl = ((g_plain - g_causal).norm() / g_plain.norm()).item()
    assert rel <= 1e-4, f"gradient checkpointing changes the gradients: relative difference {rel}"
    assert ctl >= 1e-2, f"control: the test cannot see a mask change ({ctl})"
    print(f"6 gradient checkpointing: relative difference {rel:.1e} (control, nothing opened: {ctl:.2f}): ok")
    print("RESULT tests=6 failed=0")


if __name__ == "__main__":
    main()
