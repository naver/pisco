# Matryoshka training for PISCO (review, 2026-12-16)

**Status (2026-12-17): the full test is parked by the owner until the new training set is ready. Two cheap tests are done, judge-scored: nested slot budgets work (+4.5 pt at half the slots, +6.0 pt at a quarter, −2.5 pt at the full budget after 60 steps); the compressor has no free feed-forward width (−2.1 pt at 75%, −10.5 pt at 50%, untrained).**

Matryoshka = train one model so that a small part of it works alone and each larger part contains the smaller one.
The loss is applied at several sizes, or one size is sampled per example; the size is then chosen at serving time.
Applied in the literature to embedding width (MRL 2205.13147), weight bits (MatQuant 2502.06786), depth and width,
and the number of visual or memory tokens (FlexComp 2609.11192, multi-ratio training 2510.20797, M3, MQT).
Earlier notes on the token-count version: `docs/mem_tokens_review.md` section 2.2 and shortlist item 3,
`docs/literature_scan_2026-11.md` section 3.4.

## Axes for PISCO and what is already measured

Judge accuracy, 1,500 document questions, difference to the same model read in full. A slot = one `<MEM>` vector.

| Axis | Gain | Measured without training | Source |
|---|---|---|---|
| Number of slots read by the decoder | 2–4× fewer decoder tokens, budget per page | spread layout (the base model): first half −12.1 pt, every 2nd −12.9 pt, first quarter −26.1 pt; tail layout: first half −4.3 pt, every 2nd −10.3 pt; half picked by the decoder's attention to the question: 0.0 pt (.610 = .610, two seeds) | jobs 185563, 188485, 188522 |
| Compression rate (4 / 8 / 16 tokens per slot, one model) | same knob, but one compression per rate | 4 tokens per slot: +3.7 pt on 4-page documents, −5.0 pt on 40 pages; 16 tokens per slot: −7 pt | campaign lowrate, rate round |
| Compressor depth (exit layer) | faster compression | layers 25–32 dropped: judge unchanged, compression 15–24% faster; layer 20 a small loss; layer 18 fails | `papers/steervid.md` |
| Compressor width (MatFormer) | faster compression | none possible without training | later option, see its section |
| Slot width, weight bits | storage only | slots must keep the decoder width; int8 slots probed (`--mem_quant`) | not worth a round |

## Literature, with limits

- FlexComp (Llama-3.2-1B): budget drawn per example from {1, 10, 34} memory tokens, in the finetune only, decoder
  frozen; within about 1.2 F1 of three specialists. Sampling the budget in pretraining too cost 2.3 F1. Each budget
  is a separate compression, not a subset of one. Read partly from a summary: re-check before citing.
- Multi-ratio training (2510.20797): every ratio in {4 … 128} applied to each example, losses summed; −1.2 to −2.0 F1
  against a specialist at the extreme ratios, about 0 in the middle. Notes that a causal compressor makes slots
  prefix-nested by construction.
- Neither compares with dropping slots of a model trained at one budget. Our slot-budget probe is that baseline.

## What to expect

- Speed and a budget knob, no accuracy gain. It does not move the owner's bar (within 2 pt of uncompressed at 8
  tokens per slot or fewer).
- Late slots are not linear copies of early ones (R² .01–.05), so under the spread layout a dropped slot is lost
  content. The decoder alone cannot recover it: the compressor must be trained too.
- Win condition at half the slots: better than −12 pt (blind drop) and −7 pt (re-compressing at 16 tokens per
  slot), with about 0 pt lost at the full budget.

## The test, when it runs

- Finetune only (stages 1 and 2 at a fixed budget, as FlexComp found), from the new stage-2 model, two seeds,
  control = the reference finetune on the same start.
- Per training example the decoder gets every slot, every 2nd or every 4th, counted from the end of the chunk:
  the sets are nested and still cover the whole page. Compressor trained.
- Read-out: paired judge at full, half and quarter budget on documents, photos and text (`--mem_keep_frac`,
  `--mem_keep_mode even` already exist in `scripts/eval_mm_docqa.py`).
- Code needed: a keep mask in the forward pass and a collator subclass, in new files; an expmon campaign.
- Alternatives kept open: multi-rate training at 4 / 8 / 16 tokens per slot (collator only; would also answer
  campaign lowrate's "train at 4 tokens per slot?" question); a random exit layer to go under layer 20.

## Later option: a MatFormer compressor (nested widths)

Documented on the owner's request, 2026-12-16. Not planned, not costed.

- **What it is.** MatFormer (2310.07707) trains each block's feed-forward layer so that its first 1/8, 1/4 or 1/2
  of the hidden neurons work alone; a smaller sub-model is cut out with no retraining, and the width can differ per
  layer. The feed-forward part is about 60% of a transformer's compute, so half width saves about 30%.
- **Where it pays in PISCO.** The compressor only: about 75 ms per image today, done once per page, offline
  (`docs/latency.md`). It makes indexing cheaper, not answering. The decoder is out of scope (its width is the
  serving model's).
- **Why it is not cheap.** The nested widths must be trained into the compressor's own feed-forward weights. Our
  compressor is LoRA on frozen pretrained weights; cutting those to half width untrained breaks them. So it needs a
  full-weight stage 1 (and stage 2) with the loss applied at several widths.
- **Width probe, no training (done 2026-12-17).** The reference finetune (`expQ/rebuild/ft_P_s42`, judge .649 on
  the 1,500 document questions) read with a fraction of the feed-forward neurons in each of the compressor's 32
  language-model layers (`scripts/probes/width_mask.py`, `eval_width.py`, `eval_width.sbatch`; eval and judge
  unchanged; jobs 200398–200401, files in `expQ/widthprobe/`):

  | Feed-forward neurons kept (of 9,216 per layer) | How chosen | Judge accuracy | Minus the full-width reference (pt, 95% interval) |
  |---|---|---|---|
  | 75% | largest activation x output-weight norm on 16 training rows | .627 | −2.1 [−3.9, −0.3] |
  | 50% | same | .544 | −10.5 [−12.7, −8.4] |
  | 25% | same | .402 | −24.7 [−27.2, −22.1] |
  | 50% | the first half (the MatFormer cut) | .504 | −14.5 [−16.9, −12.2] |

  There is no free width: unlike depth, where 8 of 32 layers drop at no cost, every cut loses. A masked neuron costs
  the same time here, so this is quality only; an untrained cut is a lower bound for a trained one. The control
  meant to show a collapse (2% of the neurons, 20 questions, job 200402) scored 12 of 20 against 17 of 20 at full
  width: too few questions to prove anything; the proof that the mask bites is the monotone fall on 1,500.
- **Compare with depth.** Dropping compressor layers 25–32 already gives 15–24% faster compression with no
  training (`papers/steervid.md`); a finetune could reach layer 20. Width and depth stack, so MatFormer is worth a
  round only if compression time, not answer time, becomes the bottleneck.
- **Open.** Qwen3.5 is a hybrid backbone (linear-attention layers): whether nested widths apply to those layers is
  not checked.

## Cheap test of nested slot budgets (done 2026-12-17, owner go-ahead)

Two 60-step finetunes with the reference recipe (start `expQ/rebuild/P/model`, 28k rows, bs 1 x accum 64, lr 2e-5,
seed 42, same rows in the same order): control = plain batches (job 199944), nested = each example read at every
slot, every 2nd or every 4th, picked by a hash of its question (job 199949). Read by the unmodified eval
(`KEEPF` / `KEEPM=even` of `eval_mm_4b.sh`) on the 1,500 document questions, judge Qwen3-8B rubric, paired with
`scripts/paired_judge.py` (jobs 200334, 200338–200342; files in `expQ/nested/*/eval/`). The uncompressed decoder
scores .809 on the same questions (same 32-token answer cap).

| Slots read | Slots per question (mean) | Page tokens per slot | Judge accuracy, control | Judge accuracy, nested | Nested minus control (pt, 95% interval; McNemar p) | Nested: gap to uncompressed .809 (pt) |
|---|---|---|---|---|---|---|
| every slot | 430.7 | 8 | .610 | .585 | −2.5 [−4.6, −0.5]; p = .019 | −22.4 |
| every 2nd | 216.9 | 16 | .476 | .521 | +4.5 [+2.1, +6.9]; p < .001 | −28.8 |
| every 4th | 109.7 | 32 | .357 | .417 | +6.0 [+3.5, +8.5]; p < .001 | −39.2 |

- Cost of half the slots inside one model: control −13.4 pt [−15.5, −11.1], nested −6.3 pt [−8.0, −4.5]. A
  quarter: −25.3 → −16.8 pt. Half of the loss is closed in 60 steps of 437.
- The gain holds in the three sources at both reduced budgets (+4.2 to +6.8 pt each).
- The full budget pays 2.5 pt. The nested arm saw a third of its examples at the full budget, so this may be less
  full-budget training and not a conflict between budgets; this test cannot tell the two apart.
- The answer NLL on 300 held-out rows (job 199950) gave the same signs: +.061 / −.084 / −.154 nats.
- Limits: 60 steps, one seed, the old stage-2 model, documents only (no photos, no text). Both models are
  under-trained (control .610 against .649 for the full reference finetune).
- For the full test: sample the full budget more often than 1 in 3 (or sum the losses of several budgets on each
  example, as 2510.20797 does), gate on the full-budget score, and read photos and text too.

Code, new files only: `scripts/nested/nested_budget.py` (`NestedFineTuningCollator`, `NestedPISCO`; a kept slot is
slot j of its chunk with j % stride == 0, the rule of `--mem_keep_mode even` in the eval, so a trained model can be
read by the unmodified eval), `train_nested.py` (the stock trainer with that model class and a seeded held-out
split), `nll_nested.py`, `test_nested.py` (passes, job 199932), launchers `*.sbatch`.
