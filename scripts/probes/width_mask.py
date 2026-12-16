"""Width probe of the compressor (docs/matryoshka.md, MatFormer section): what does the answer lose when each
language-model layer of the compressor keeps only a fraction of its feed-forward neurons, with NO training?

`apply_width(model, frac, mode)` masks the input of every feed-forward output projection (`mlp.down_proj`) of the
compressor's language model. mode "top": the neurons with the largest mean |activation| x output-weight norm on
calibration pages (training rows, never eval rows); mode "first": the first neurons, the cut a MatFormer-trained
model would use. The mask is installed on the first `compress` call, when the model is on its device. A masked
neuron costs the same time here: this measures quality only. Nothing in pisco/ is edited."""
import datasets
import torch

from exit_layer import find_lm

CALIB = "/beegfs/scratch/user/hdejean/pisco/data/mm_ft_docpages_20k_1m_teacher"


def ffn_outputs(model):
    outs = [l.mlp.down_proj for l in find_lm(model).layers if hasattr(getattr(l, "mlp", None), "down_proj")]
    n = model.compressor_num_layers()
    assert len(outs) == n, f"{len(outs)} feed-forward blocks found for {n} layers: {[type(l).__name__ for l in find_lm(model).layers][:3]}"
    return outs


@torch.inference_mode()
def importance(model, compress, n_rows=16):
    from pisco.mm_collator import MultimodalFineTuningCollator
    outs = ffn_outputs(model)
    acc = [None] * len(outs)

    def grab(i):
        def hook(_m, args):
            a = args[0].detach().abs().float().mean(dim=tuple(range(args[0].dim() - 1)))
            acc[i] = a if acc[i] is None else acc[i] + a
        return hook
    handles = [m.register_forward_pre_hook(grab(i)) for i, m in enumerate(outs)]
    coll = MultimodalFineTuningCollator(compressor_tokenizer=model.compressor_tokenizer,
                                        decoder_tokenizer=model.decoder_tokenizer, compr_rate=model.compr_rate,
                                        image_processor=model.image_processor, compressor_max_length=256,
                                        decoder_max_length=8192, topk_docs=4)
    ds = datasets.load_from_disk(CALIB)
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    dev = next(model.parameters()).device
    for i in range(n_rows):
        b = coll.torch_call([ds[i]])
        compress(b["compressor_input_ids"].to(dev), b["compressor_attention_mask"].to(dev),
                 **{k: b[k].to(dev) for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids") if k in b})
    for h in handles:
        h.remove()
    imp = []
    for m, a in zip(outs, acc):
        w = getattr(m, "base_layer", m).weight.detach().float()          # (hidden, ffn)
        imp.append(a.to(w.device) * w.norm(dim=0))
    return imp


def apply_width(model, frac, mode="top"):
    orig = model.compress
    state = {"done": False}

    def install():
        outs = ffn_outputs(model)
        imp = importance(model, orig) if mode == "top" else None
        for i, m in enumerate(outs):
            d = getattr(m, "base_layer", m).weight.shape[1]
            k = max(1, int(round(frac * d)))
            mask = torch.zeros(d)
            mask[(imp[i].topk(k).indices.cpu() if mode == "top" else torch.arange(k))] = 1
            w = getattr(m, "base_layer", m).weight
            mask = mask.to(device=w.device, dtype=w.dtype)
            m.register_forward_pre_hook(lambda _m, args, mask=mask: (args[0] * mask.to(args[0].dtype),) + tuple(args[1:]))
        print(f"[width_mask] {len(outs)} layers keep {k} of {d} feed-forward neurons (frac {frac}, mode {mode})", flush=True)

    def compress(*a, **kw):
        if not state["done"]:
            state["done"] = True
            install()
        return orig(*a, **kw)

    model.compress = compress
    return model
