# Question for campaign bidi

The owner's words (pisco chat, 2026-12-29): "add a camp for testing the bidi".

Context of those words: the chat had just told the owner that the two June 2026 text models (`expQ/149908_nle`,
`expQ/149907_nle`) were trained with the bidirectional compressor flag, that today's code refuses that flag on
Qwen3.5, and that they can therefore only be read in causal mode.

**Does a bidirectional compressor (the compressor's attention sees the whole chunk, later tokens and later `<MEM>`
slots included, instead of only what comes before) give slots the decoder answers better from than today's causal
compressor? Test it text-only first, on the text-only reference of campaign textonly, with judge accuracy paired per
question against the causal twin and against the uncompressed decoder, at 8 tokens per slot and two seeds. Leave one
answer: bidirectional is worth carrying to the page chain, or it is not.**

The decision it serves: whether the next training chains (text and pages) keep the causal compressor or change it.
It is one variable: the attention pattern of the compressor. Everything else is the reference recipe.

## What is already known (sources to quote; do not re-run)
- **Today's code refuses it on the backbone we use.** `pisco/model.py:615-622`: `bidirectional=True` raises
  `NotImplementedError` for a hybrid backbone (Qwen3.5). Reason written there: the 4D mask only reaches the
  full-attention layers; the linear-attention (GatedDeltaNet) layers stay causal and, given a 4D mask, skip their
  padding zeroing, so the slots depend on the batch's padding. `docs/mem_tokens_review.md:155` counts 8 full-attention
  layers of 32. Images: `bidirectional` + images is refused on any backbone (the 4D mask breaks Qwen's
  `get_rope_index`, `pisco/model.py:951`), so a page test needs another mechanism than the 4D mask.
- **The June 2026 models were trained in that half-working state** (ledger 2026-06-24 / 06-25: `pt_lora_bidi` config,
  jobs 148778, 149314, finetunes 149907 = 4B compressor -> 9B decoder, 149908 = 4B -> 4B, 16 tokens per slot, chunks of
  128 tokens). The ledger of 2026-06-25 says "ALL existing pisco ckpts are bidi; no causal baseline exists yet"; a
  causal twin (finetune 162668) was trained in July and never evaluated (`HANDOFF.md:260`); it is not on this disk.
  So bidirectional against causal was never compared here.
- **A model trained bidirectional cannot be judged in causal mode.** Ledger 2026-11-02: 149908 run causal gives answer
  NLL 3.6 against about 1.5 for a working model, "the decoder barely uses the vectors". A decoder-size read of 149908
  / 149907 in causal mode is running under label `decsize` (jobs 208642, 208643, 208644, launched 2026-12-29); its
  compressed rows are expected void for this reason. Do not use them as a bidirectional result.
- **Literature** (`docs/mem_tokens_review.md` section 2.4, `docs/literature_scan_2026-11.md:251-261`): No Mean Feat
  2510.20797, bidirectional among the memory tokens and causal to the text: Qwen3-8B F1 67.0 -> 69.2 at 4x, 56.2 ->
  60.3 at 16x; Qwen3-1.7B 50.9 -> 62.0 at 4x. SAC 2510.08907: removing the bidirectional encoder costs 2.6 F1 in
  domain, 3.3 out of domain. ARC-Encoder: causal 41.3 against 41.7, "slightly worse". LCLM: causal gave a lower loss.
  Their argument for it: under a causal mask the first k slots must be a valid compression for every k, so late slots
  can only add. Several ideas of the November scan are listed as blocked because they need bidirectional attention in
  the compressor.
- **The text-only reference and its yardsticks** (`docs/textonly_reference.md`, campaign textonly): reference = page
  pretraining + 100,000 questions at lr 1e-4 (`expQ/textonly/ft_S2_s42/model`, `ft_S2_s43`), MRQA out-of-domain 71.7 /
  71.7 %, HotpotQA at 10 paragraphs 71.3 / 70.9 %, uncompressed 80.7 / 81.2 %, gap 8.9 to 10.3 pt; text pretraining +
  the same finetune (`expQ/archq3/pt_text_5M_spread/model` as start) 71.3 / 70.7 and 70.8 / 71.9; the finetune costs
  8.7 GPU-h and its three-part read 3.2 GPU-h; launcher `scripts/textonly/ft_to.sbatch`, read
  `scripts/longdoc/eval_seq.sbatch`. Where the gap sits: looking up a stated fact loses 2 to 4 pt, questions that need
  reasoning over the passage (RACE, DROP, DuoRC, two-hop HotpotQA) lose 11 to 17 pt
  (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`).
- **Pretraining matters on text**: a 100,000-row finetune with no pretraining scores 38 % (campaign textonly gate 1).
  A bidirectional compressor started from a causal checkpoint is therefore a real question (does a causal-pretrained
  compressor adapt in one finetune, or does bidirectional need its own pretraining: text pretraining on 5M chunks cost
  4 A100 x 80.6 h and is not to be repeated without the owner).

## Mechanisms the drafter must choose between and price (one variable per arm)
1. Slot-to-slot only: the `<MEM>` slots of a chunk see each other in both directions, the text stays causal (the No
   Mean Feat form). On Qwen3.5 it can only act in the 8 full-attention layers.
2. Whole chunk bidirectional in the full-attention layers, with the padding leak of the linear-attention layers
   closed (they must still get the 2D mask). This is what June trained, made correct.
3. A pure-attention compressor (Qwen3-4B, as in `expQ/135922`) where bidirectional reaches every layer: a clean test
   of the idea, but another backbone than the one in use, so it needs its own causal twin.
4. Without changing the compressor: the chunk-local bidirectional `<MEM>` mixer of `docs/mem_tokens_review.md`
   shortlist item 1 and `docs/training_plan.md:227` (round 3), named here because it is the planned substitute.

## Owner rules that bind this campaign
- No edit to training or eval files while a campaign has cells running or queued (`CLAUDE.md`, 2026-12-10): `pisco/*.py`,
  `pisco/configs/`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`, `scripts/paired_judge.py`, `eval_mm_4b.sh`. The
  bidirectional code goes in new files (the pattern of `scripts/nested/`: a subclass of `PISCO` and its own train
  script), and its off-state must equal today's model batch for batch (a test).
- Probe before training; shake out with a small model and a small set first; one variable per round; never compute on
  the login node.
- Task score, not loss: judge accuracy, paired per question, two seeds (42 / 43), next to the uncompressed decoder,
  with the compression (tokens per slot, slots per question) in every table.
- Pass bar (`CLAUDE.md`, "Setting a campaign's pass bar", owner 2026-12-28): the two text sets are small tests (1,500
  questions each): a pass = pooled gain over the two seeds of at least 2 standard errors, both seeds positive, and it
  is only a hint to confirm on other questions. The 5,000 document questions decide anything carried to pages (pooled
  two-seed gain at least +1 pt, both seeds positive, old and new parts shown). Write the bar before reading data.
- Text-only waypoint first (owner 2026-12-24); a model trained on short passages is read in chunks of its training
  length; report the wrong-document floor.
- Question-independent compression: the slots are computed without the question. No route-then-expand proposals.
- Good-enough bar: within 2 pt of the uncompressed decoder at 8 tokens per slot or fewer; report the gap in every table.

## Checks before any training (feasibility)
- A correct bidirectional forward on Qwen3.5 exists in a new file: the slots of a row do not change with the batch's
  padding (same row alone and padded: equal in fp32), and with the flag off the slots equal today's model.
- The read path loads such a checkpoint and applies the same attention pattern at compression time (a model trained
  bidirectional and read causal is the failure of 2026-11-02).
- The cheapest informative cell, named and priced, that can end the campaign before the training arms.
