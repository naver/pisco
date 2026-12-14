# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

Status 2026-12-14 21:00: **the feasibility trial passed, the measuring cells are starting.** No accuracy
result exists yet. Everything below is the engineering check that the knob works and is affordable.

---

## 1. Does the knob reach the model, and can we afford it? (feasibility trial, job 198703)

One job, one GPU, seed-42 model, 10-page documents, **the same 20 questions read three times** at 8 → 4 → 2
tokens per slot. 20 questions is a trial: it decides whether the campaign may spend GPU-hours, **not** whether
low-rate reading is better.

| tokens per slot (compression) | slots per page ↑ | slots per question ↑ (mean, n 20) | slots vs the trained rate ↑ (bar) | decoder prompt, tokens (max) | wall per question ↓ (s) | prompt over the limit ↓ | rows judged | answers at the 512-token cap ↓ | judge accuracy ↑ (n 20, trial only) |
|---|---|---|---|---|---|---|---|---|---|
| 8 (trained) | ~120 | 1 199.5 | 1.00 (reference) | 1 450 | 5.9 | 0 | 20/20 | 0 % | .55 |
| 4 | ~239 | 2 394.0 | **1.9958** (bar 2.00 ± .02 ✓) | 2 630 | 3.2 | 0 | 20/20 | 0 % | .65 |
| 2 | ~478 | 4 783.0 | **3.9875** (bar 3.99 ± .02 ✓) | 5 040 | 4.2 | 0 | 20/20 | 0 % | .60 |

Health of the trial: COMPLETED exit 0, 12 m 43 s, peak host memory 6.2 GB, no out-of-memory, judge
unparseable 0 at every rate, one attempt. Slot ratios per question stayed between 1.9915–2.0000 and
3.9831–3.9917 over the 20 questions.

**What this says.** The rate knob really changes what the decoder sees: twice and four times the slots, exactly
as the formula predicts. Nothing broke and nothing was trimmed. Lower rate is **not** more expensive here — at 4
tokens per slot a question took 3.2 s against 5.9 s at the trained rate (the trained-rate row also paid the job's
one-off GPU warm-up), far under the owner's "no worse than 3×" rule. The longest prompt the decoder will ever see
in this campaign — 40 pages at 2 tokens per slot, about 19 100 slots at position step 8 ≈ 155 000 positions — fits
inside the Qwen3.5-4B limit of 262 144 positions, so no planned cell is dropped for lack of position range.

**What this does NOT say.** The three accuracy numbers above are 20 questions each; the gap between .55 and .65
is 2 questions. They are reported for completeness and decide nothing.

---

## 2. The accuracy reads — not available yet

The deciding cells (1 407 questions per long set, 1 500 house documents, both seeds, paired per question with a
bootstrap 95 % interval and McNemar) are being launched in the law's order of spend. This section gets the two
tables the campaign owes — the rate reads, and the length pattern from 4 to 10 to 40 pages — as soon as the first
arm decides.

For reference, what the campaign is measured against (recorded, same questions, judge accuracy ↑,
`docs/longread.md:20-29`):

| model | 10-page documents | 40-page documents | 4-page house documents |
|---|---|---|---|
| today's model at the trained rate 8, seed 42 | .505 | .419 | .650 |
| today's model at the trained rate 8, seed 43 | .514 (.523 re-read) | .444 | .646 |
| the uncompressed decoder (no slots at all) | .672 | .659 | .824 |

**Known limitation, named in advance:** only the rate of the **image** slots can be changed at inference
(`eval_mm_4b.sh`'s `--image_compr_rate`). A text slot rate would need a change inside the evaluation or model
code, which this campaign is forbidden to touch; the text arm uses the config override instead and is reported
separately.
