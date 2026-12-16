"""Nested slot budgets (Matryoshka), cheap test of 2026-12-16 (docs/matryoshka.md).

One compression, several budgets: the compressor always writes every <MEM> of a page; the decoder reads every slot,
every 2nd or every 4th of each chunk (slot j of a chunk is kept when j % stride == 0, the rule of
`--mem_keep_mode even` in scripts/eval_mm_docqa.py, so the sets are nested and the existing eval can read them).

New files only (owner rule: no edit to pisco/*.py while a campaign runs):
  NestedFineTuningCollator  MultimodalFineTuningCollator + a stride per example; removes the dropped <MEM>
                            placeholders from the decoder prompt and returns `mem_keep` (one bool per compressed slot).
                            nested_strides=[1] = the parent's batch, key for key.
  NestedPISCO               PISCO whose forward takes `mem_keep` and drops those slots before they enter the prompt.
                            Saves / loads as a plain PISCO checkpoint.
"""
import hashlib
from typing import Any, Dict, List, Optional, Sequence

import torch

from pisco.mm_collator import MultimodalFineTuningCollator
from pisco.model import PISCO


def keep_mask(chunk_n_mems: Sequence[int], strides: Sequence[int]) -> torch.Tensor:
    """One bool per slot, chunks in order: slot j of a chunk is kept when j % stride == 0."""
    return torch.cat([torch.arange(n) % s == 0 for n, s in zip(chunk_n_mems, strides)])


def thin_decoder(dec_ids, dec_attn, labels, comp_ids, strides, *, dec_mem_id, comp_mem_id, pad_id, multiple=None):
    """Remove the dropped <MEM> placeholders from a LEFT-padded decoder batch.

    comp_ids: (chunks, Lc) compressor rows, in the order of the decoder's <MEM>s (row-major). strides: one per
    decoder row (example). Returns (ids, attn, labels, keep) with keep over every compressed slot.
    """
    chunk_n = (comp_ids == comp_mem_id).sum(1).tolist()
    per_row = (dec_ids == dec_mem_id).sum(1).tolist()
    chunk_strides, c = [], 0
    for want, s in zip(per_row, strides):   # which chunks belong to which example
        got = 0
        while got < want:
            got += chunk_n[c]; chunk_strides.append(s); c += 1
        assert got == want, f"chunks do not tile the example's <MEM>s ({got} vs {want})"
    assert c == len(chunk_n), f"{len(chunk_n) - c} compressor chunk(s) left over"
    keep = keep_mask(chunk_n, chunk_strides)
    rows, off = [], 0
    for i, want in enumerate(per_row):
        tok = torch.ones(dec_ids.shape[1], dtype=torch.bool)
        pos = (dec_ids[i] == dec_mem_id).nonzero().squeeze(1)
        tok[pos[~keep[off:off + want]]] = False
        tok &= dec_attn[i].bool()          # drop the old padding too; it is rebuilt below
        rows.append((dec_ids[i][tok], labels[i][tok]))
        off += want
    L = max(len(r[0]) for r in rows)
    if multiple:
        L = -(-L // multiple) * multiple
    ids = torch.full((len(rows), L), pad_id, dtype=dec_ids.dtype)
    attn = torch.zeros((len(rows), L), dtype=dec_attn.dtype)
    lab = torch.full((len(rows), L), -100, dtype=labels.dtype)
    for i, (r_ids, r_lab) in enumerate(rows):
        n = len(r_ids)
        ids[i, L - n:], attn[i, L - n:], lab[i, L - n:] = r_ids, 1, r_lab
    return ids, attn, lab, keep


class NestedFineTuningCollator(MultimodalFineTuningCollator):
    # image_processor is named so that pisco/train.py (which inspects this signature) passes the model's
    def __init__(self, *args, image_processor=None, nested_strides: Sequence[int] = (1, 2, 4), nested_seed: int = 0,
                 **kwargs):
        super().__init__(*args, image_processor=image_processor, **kwargs)
        self.nested_strides = [int(s) for s in nested_strides]
        self.nested_seed = int(nested_seed)
        assert self.nested_strides and all(s >= 1 for s in self.nested_strides)
        assert not self.compress_query, "question slots are not thinned: not supported here"

    def stride_for(self, query: str) -> int:
        """Stride of an example, from a hash of its question: the same in every dataloader worker and every run."""
        h = int(hashlib.md5(f"{self.nested_seed}|{query}".encode()).hexdigest(), 16)
        return self.nested_strides[h % len(self.nested_strides)]

    def torch_call(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super().torch_call(examples)
        strides = [self.stride_for(str(e["query"])) for e in examples]
        if all(s == 1 for s in strides) and self.nested_strides == [1]:
            return out                       # control: the parent's batch, no extra key
        ids, attn, lab, keep = thin_decoder(
            out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"], out["compressor_input_ids"],
            strides, dec_mem_id=self.decoder_tokenizer.mem_token_id,
            comp_mem_id=self.compressor_tokenizer.mem_token_id, pad_id=self.decoder_tokenizer.pad_token_id,
            multiple=self.pad_to_multiple_of)
        out["decoder_input_ids"], out["decoder_attention_mask"], out["labels"], out["mem_keep"] = ids, attn, lab, keep
        return out


class NestedPISCO(PISCO):
    _mem_keep: Optional[torch.Tensor] = None

    def replace_embeddings(self, compressed_embs, dec_input_ids):
        if self._mem_keep is not None:
            assert self._mem_keep.shape[0] == compressed_embs.shape[0], (
                f"mem_keep has {self._mem_keep.shape[0]} entries for {compressed_embs.shape[0]} slots")
            compressed_embs = compressed_embs[self._mem_keep.to(compressed_embs.device).bool()]
        return super().replace_embeddings(compressed_embs, dec_input_ids)

    # Named parameters on purpose, as in PISCO.forward (no **kwargs: the HF Trainer would inject num_items_in_batch).
    def forward(self, compressor_input_ids, compressor_attention_mask, decoder_input_ids, decoder_attention_mask,
                labels=None, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
                teacher_input_ids=None, teacher_attention_mask=None, teacher_pixel_values=None,
                teacher_image_grid_thw=None, teacher_mm_token_type_ids=None, teacher_kd_rows=None, mem_keep=None):
        self._mem_keep = mem_keep
        try:
            return super().forward(
                compressor_input_ids, compressor_attention_mask, decoder_input_ids, decoder_attention_mask,
                labels=labels, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids, teacher_input_ids=teacher_input_ids,
                teacher_attention_mask=teacher_attention_mask, teacher_pixel_values=teacher_pixel_values,
                teacher_image_grid_thw=teacher_image_grid_thw, teacher_mm_token_type_ids=teacher_mm_token_type_ids,
                teacher_kd_rows=teacher_kd_rows)
        finally:
            self._mem_keep = None
