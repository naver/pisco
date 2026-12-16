# BLOCKED — campaign lowrate

## Is a model TRAINED at 4 tokens per slot worth about 60 GPU-hours — and may we spend 2.7 of the 12 hours left to test the one thing that could veto it?

**In plain words:** reading today's models with twice as many compressed slots, for free, makes them clearly
better on short documents and clearly worse on long ones, and we now know the extra slots really do hold more
of the page — so the decoder, not the compressor, is the part that would have to be retrained; saying yes to
the 60-hour training is your call, and before you make it we can spend 2.7 GPU-hours on the one cheap check
that could rule it out, which would otherwise never be run.

### What is finished

Every cell this campaign planned is done (18 of 36 cells, **39.9 of 52 GPU-hours** measured over every attempt).
The full tables are in `docs/lowrate_inference.md`. In short, with the compression rate changed **only at
inference** — nothing trained — against each model's own trained rate of 8 tokens per slot, judged by the
Qwen3-8B rubric judge, paired question by question, both seeds:

| document set | pages | n questions | 4 tokens per slot: change in judge accuracy (pt, 95 % CI) | 2 tokens per slot: change in judge accuracy (pt, 95 % CI) |
|---|---|---|---|---|
| house documents | 4 | 1,500 | **+3.7 [+1.7, +5.5]** / **+3.6 [+1.9, +5.5]** | +3.3 [+1.4, +5.3] / +5.7 [+3.7, +7.8] |
| long documents | 10 | 1,407 | **+3.4 [+1.5, +5.5]** / +2.2 [+0.3, +4.1] | −0.6 [−2.6, +1.4] / +0.1 [−2.1, +2.1] |
| long documents | 40 | 1,407 | **−5.0 [−7.1, −2.9]** / **−4.7 [−6.8, −2.6]** | **−11.1 [−13.3, −8.9]** / **−12.1 [−14.3, −9.8]** |

And the last cell (job 199782, finished today) asked the slots directly, by making the model transcribe a page
from its slots alone, 360 pages, paired page by page:

| tokens per slot | page word recall (share of the page's words recovered) ↑ | change vs the trained rate (pt, 95 % CI) |
|---|---|---|
| 8 (trained) | .697 | — (reproduced the recorded read on 360 / 360 pages, exactly) |
| 4 | **.739** | **+4.1 [+1.8, +6.3]** |
| 2 | .734 | +3.7 [+1.5, +5.9] — no more than at 4 tokens per slot (−0.4 [−2.5, +1.6]) |

So: the slots are not empty, they hold 4 points more of the page at twice the density, and that content stops
growing at 4 tokens per slot. The decoder uses it on short documents and drowns in it on long ones. Of your
three pre-registered readings, the numbers support the second — *the decoder must first be trained to read
many slots*.

### What I cannot answer here

Whether a chain **trained** at 4 tokens per slot holds up on long documents. This campaign changes the rate at
inference only; training is outside its law (hard rule 8). A sibling campaign measured this month (jobs
199747 / 199748) that better page rebuilding did **not** become better answers, so this is an open route, not
a promise.

### Options

| # | what it does | GPU-hours (priced from a measured wall of the same shape) | what you learn |
|---|---|---|---|
| **A (recommended)** | One job, uncompressed decoder, **10-page documents**, two pixel budgets: 125,952 px (≈ 123 visual tokens per page = a page's slots at the trained rate) and 251,904 px (≈ 246 = a page's slots at 4 tokens per slot). Compares compression against **simply shrinking the page to the same number of tokens**. | **≈ 2.7** (2 passes × job 192287's measured 1 h 22 m for the same model, mode and set at full resolution; the real wall will be lower — these pages are 1/8 and 1/4 the pixels) | The one result that can **veto** the 60-hour training before it is funded: if a raw page shrunk to 246 tokens already matches the compressed read at 4 tokens per slot, compression at that rate is not worth training whatever the gains above. A failure here vetoes; a pass leaves the 40-page half untested (that would be ≈ 3 hours more). |
| B | Nothing more. Close the campaign on what is measured. | 0 | The tables above, and the training question decided without the raw-page comparison. |
| C | The remaining side arms in full — raw pages at all three budgets on all three lengths, ColQwen2 top-K retrieval, the missing control reads. | ≈ 20 | Everything the law planned, but it does not fit: only ≈ 12.1 GPU-hours are left of the 52 ceiling. |

### Recommendation

**Option A, ≈ 2.7 GPU-hours.** Exact command, to be run as written:

```
expmon launch --exp lowrate --stage E --time 8:15:00 --mem 16G \
  --env MNT=512 --env TOPK=1000 --env CML=1024 \
  scripts/lowrate/eval_rate.sbatch \
  /beegfs/scratch/user/hdejean/pisco/expQ/lowrate/m_s42/model base \
  PX=125952 MINPX=65536 /beegfs/scratch/user/hdejean/pisco/eval_data/longdoc_pages_1500_p10 \
  PX=251904 MINPX=65536 /beegfs/scratch/user/hdejean/pisco/eval_data/longdoc_pages_1500_p10
```

It weakens no judge, no guard and no rule; it trains nothing; it writes only two new result files (their names
carry the pixel budget, so no recorded file is touched) and can be undone by deleting them. `--time` is the
law's measured wall × 3. It is a measurement, not a choice of direction — the direction question above stays
yours.

**The 60-GPU-hour training question itself is NOT auto-acceptable and is not acted on here.** It is a choice of
direction and it is yours alone. It also belongs to the pisco chats, not to this campaign (hand-off sent).
