"""CPU test of the slot thinning (no model, no tokenizer): python scripts/nested/test_nested.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from nested_budget import keep_mask, thin_decoder

M, CM, PAD = 9, 7, 0   # decoder <MEM>, compressor <MEM>, pad


def batch():
    # example 0: chunks of 5 and 3 slots; example 1: one chunk of 4 slots (left-padded)
    comp = torch.tensor([[1, 1, CM, CM, CM, CM, CM], [1, CM, CM, CM, 0, 0, 0], [1, 1, 1, CM, CM, CM, CM]])
    d0 = [2, M, M, M, M, M, 3, M, M, M, 4, 5, 6]
    d1 = [2, M, M, M, M, 4, 5, 6]
    L = len(d0)
    ids = torch.tensor([d0, [PAD] * (L - len(d1)) + d1])
    attn = (ids != PAD).long()
    lab = torch.full_like(ids, -100); lab[:, -2:] = ids[:, -2:]
    return ids, attn, lab, comp


def run(strides, multiple=None):
    ids, attn, lab, comp = batch()
    return thin_decoder(ids, attn, lab, comp, strides, dec_mem_id=M, comp_mem_id=CM, pad_id=PAD, multiple=multiple)


ids0, attn0, lab0, _ = batch()
ids, attn, lab, keep = run([1, 1])                       # stride 1 = identity
assert torch.equal(ids, ids0) and torch.equal(attn, attn0) and torch.equal(lab, lab0) and keep.all()

ids, attn, lab, keep = run([2, 4])
assert keep.tolist() == [True, False, True, False, True, True, False, True, True, False, False, False]
assert ids[0].tolist() == [2, M, M, M, 3, M, M, 4, 5, 6]            # 3 of 5, then 2 of 3
assert ids[1].tolist() == [PAD] * 5 + [2, M, 4, 5, 6]               # 1 of 4, left-padded
assert attn[1].tolist() == [0] * 5 + [1] * 5
assert (ids == M).sum() == keep.sum()                                 # the invariant the model checks
assert lab[0].tolist()[-2:] == [5, 6] and (lab[:, :-2] == -100).all() and lab[1].tolist()[-2:] == [5, 6]

ids, attn, lab, keep = run([2, 4], multiple=8)
assert ids.shape[1] == 16 and ids[0, :6].eq(PAD).all() and attn[0, :6].eq(0).all() and ids[0, 6:].tolist() == [2, M, M, M, 3, M, M, 4, 5, 6]

k1, k2, k4 = (keep_mask([5, 3, 4], [s] * 3) for s in (1, 2, 4))    # nested: quarter in half in full
assert (k4 <= k2).all() and (k2 <= k1).all() and k4.sum() < k2.sum() < k1.sum()
assert all(m[i] for m in (k2, k4) for i in (0, 5, 8))               # every chunk keeps its first slot
print("test_nested: OK")
