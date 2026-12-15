# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

Status 2026-12-15 19:30: **every engineering check has passed; the first three measuring cells are queued.**
No accuracy result exists yet. Sections 1–3 are the checks that the knob works, is affordable and may be
compared against the recorded references; section 4 is the empty table the campaign owes.

---

## 1. Does the knob reach the model, and can we afford it? (feasibility trials, jobs 198703 / 198725 / 198726)

Three jobs, one GPU each, seed-42 model. In each job **the same 20 questions are read three times** at 8 → 4 → 2
tokens per slot, so nothing but the rate changes. 20 questions is a trial: it decides whether the campaign may
spend GPU-hours, **not** whether low-rate reading is better.

| document set | tokens per slot (compression) | slots per page ↑ | slots per question ↑ (mean, n 20) | slots vs the trained rate ↑ (bar) | decoder prompt, tokens (max) ↓ | wall per question ↓ (s) | prompt over the limit ↓ | rows judged | answers at the 512-token cap ↓ | judge accuracy ↑ (n 20, trial only) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 pages (198703) | 8 (trained) | ~120 | 1 199.5 | 1.00 (reference) | 1 450 | 5.9 | 0 | 20/20 | 0 % | .55 |
| 10 pages | 4 | ~239 | 2 394.0 | **1.9958** (bar 2.00 ± .02 ✓) | 2 630 | 3.2 | 0 | 20/20 | 0 % | .65 |
| 10 pages | 2 | ~478 | 4 783.0 | **3.9875** (bar 3.99 ± .02 ✓) | 5 040 | 4.2 | 0 | 20/20 | 0 % | .60 |
| 40 pages (198725) | 8 (trained) | ~120 | 4 798.9 | 1.00 (reference) | 5 200 | 12.6 | 0 | 20/20 | 0 % | .55 |
| 40 pages | 4 | ~239 | 9 578.2 | **1.9959** (bar 2.00 ± .02 ✓) | 10 040 | 9.5 | 0 | 20/20 | 0 % | .40 |
| 40 pages | 2 | ~478 | 19 136.0 | **3.9876** (bar 3.99 ± .02 ✓) | 19 680 | 12.0 | 0 | 20/20 | 0 % | .35 |
| 4-page house (198726) | 8 (trained) | ~120 | 379.8 | 1.00 (reference) | 494 | 4.5 | 0 | 20/20 | 0 % | .85 |
| 4-page house | 4 | ~239 | 755.6 | **1.9895** (bar 2.00 ± .02 ✓) | 878 | 1.4 | 0 | 20/20 | 0 % | .80 |
| 4-page house | 2 | ~478 | 1 511.2 | **3.9789** (bar 3.99 ± .02 ✓) | 1 650 | 2.2 | 0 | 20/20 | 0 % | .80 |

Health of all three trials: COMPLETED exit 0 (12 m 43 s / 19 m 01 s / 11 m 17 s), peak host memory 6.2–6.3 GB,
no out-of-memory, judge unparseable 0 at every rate, one attempt each, **zero** prompts over the decoder limit.

**What this says.** The rate knob really changes what the decoder sees — twice and four times the slots, exactly
as the formula `n_mems = len // rate + 1` predicts, on every document length. Nothing broke and nothing was
trimmed. Lower rate is **not** more expensive: the per-question wall at 4 tokens per slot is 0.3–0.8× the
trained rate's, far under the owner's "no worse than 3×" rule. (Read the walls with care: the first set of each
job pays the one-off GPU warm-up, which inflates the trained-rate row. Comparing warm rows only, on 40 pages the
steady-state wall is 7.5 s per question at rate 8, 7.5 s at rate 4 and 8.7 s at rate 2 — so **rate 4 costs about
the same as the trained rate and rate 2 about 1.2×**.) The longest prompt in the whole campaign — 40 pages at 2
tokens per slot, an exact maximum of 19 680 slots at position step 8 = **157 440 positions** — fits inside the
Qwen3.5-4B limit of 262 144, so **no planned cell is dropped**, including the 40-page rate-2 cell.

**What this does NOT say.** The nine accuracy numbers above are 20 questions each; the gap between .55 and .65
is two questions. They are reported for completeness and decide nothing.

## 2. Does the rate change the answers at all? (direction check, same three jobs)

If lowering the rate left the answers untouched, every long-document row of this campaign would be meaningless.
It does not: on the same 20 questions, compared with the trained rate,

| document set | answers identical to the trained rate, at rate 4 ↓ | at rate 2 ↓ |
|---|---|---|
| 4-page house documents | 16 / 20 | 14 / 20 |
| 10-page documents | 10 / 20 | 10 / 20 |
| 40-page documents | 9 / 20 | 6 / 20 |

The longer the document, the more the extra slots change what comes out — which is the behaviour the question
is about.

## 3. May the new cells be compared with the recorded references? (same-code check, job 198727)

Seed 42's only recorded read at the trained rate was produced by code from **before** the 2026-12-11 merge, so
it had to be re-tested before anything is paired against it. Today's code, same model, same regime, first 100
recorded questions of each long set:

| set | identical predictions ↑ | identical judge verdicts ↑ | identical slot counts ↑ | judge accuracy, today ↑ | judge accuracy, recorded ↑ |
|---|---|---|---|---|---|
| 10 pages | **100 / 100** | 100 / 100 | 100 / 100 | .5100 | .5100 |
| 40 pages | **100 / 100** | 100 / 100 | 100 / 100 | .4600 | .4600 |

Exact reproduction. The campaign may pair its rate-4 and rate-2 cells directly against the recorded
trained-rate files, and the contingency re-read (arm R, ≈ 1.2 GPU-h) is closed unused. Seed 43 needed no such
check — its reference was already produced by today's code.

---

## 4. The accuracy reads — not available yet

The deciding cells (1 407 questions per long set, 1 500 house documents, both seeds, paired per question with a
bootstrap 95 % interval and McNemar) are running. This section gets the two tables the campaign owes — the rate
reads, and the length pattern from 4 to 10 to 40 pages — as soon as the first arm decides.

What the campaign is measured against (recorded, same questions, judge accuracy ↑, `docs/longread.md:20-29`;
the "gap to uncompressed" column is the owner's good-enough bar of 2 pt):

| model (8 tokens per slot = the trained rate) | 10-page documents ↑ | 40-page documents ↑ | 4-page house documents ↑ |
|---|---|---|---|
| today's model, seed 42 | .505 | .419 | .650 |
| today's model, seed 43 | .514 (.523 re-read with today's code) | .444 | .646 |
| the uncompressed decoder (no slots at all) | .672 | .659 | .824 |
| **gap to uncompressed, seed 42 (pt, bar ≤ 2)** | **−16.7** | **−24.0** | **−17.4** |

The owner's reading, fixed before any cell: a gain of at least +3 pt with the interval above 0 **at both seeds
on 10 and 40 pages** means a chain trained at the lower rate is worth proposing; a gain at 10 pages but a loss
at 40 means the decoder must first be trained to read many slots; no gain anywhere means more slots is not the
lever.

**Known limitation, named in advance:** only the rate of the **image** slots can be changed at inference
(`eval_mm_4b.sh`'s `--image_compr_rate`). A text slot rate would need a change inside the evaluation or model
code, which this campaign is forbidden to touch; the text arm uses the config override instead and is reported
separately.
