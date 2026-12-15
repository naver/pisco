# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

**Status 2026-12-16 08:30 — the 40-page loss now reads at BOTH seeds; the reversal is settled.** More slots
help on short and medium documents and **hurt on long ones**. At 4 tokens per slot (twice the slots), the models
read 4-page house documents **+3.7 / +3.6 points** better than their own trained rate (seed 42 / seed 43),
10-page documents **+3.4 / +2.2** better, and 40-page documents **−5.0 / −4.7 points WORSE** (n 1,407 questions
per seed, both intervals entirely below zero, p < .001). Measured on the same 1,407 questions, the swing from 10
pages to 40 pages is **−8.4 points** [−11.1, −5.7] at seed 42 and **−6.9** [−9.6, −4.2] at seed 43 — same sign,
both far outside the ±2.5-point noise of that contrast. The two 40-page reads at 2 tokens per slot are still
running (jobs 199776 / 199777). Sections 1–3 are the engineering checks; section 4 holds the accuracy tables,
section 5 what is still missing, section 6 the reading for the owner.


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

## 4. The accuracy reads (full sets, paired per question)

Every row below is the **same questions** read twice by the **same model**: once at the trained rate (8 tokens
per slot) and once at the lower rate. Nothing was trained. Pairing is per `query_id` with a 95 % paired
bootstrap interval and an exact McNemar test (`scripts/paired_judge.py`). Judge = Qwen3-8B rubric, answers
capped at 512 tokens.

### 4.1 The rate reads

| tokens per slot (compression) | slots per page ↑ | slots per question ↑ (mean) | model (seed) | document set | pages per question | n pairs | judge accuracy ↑ | judge accuracy at the trained rate ↑ | Δ = rate R − rate 8 (pt, 95 % CI) | McNemar (R only / 8 only, p) | uncompressed decoder ↑, same questions | gap to uncompressed (pt, owner bar ≤ 2) | model time per question ↓ (s) | slots vs trained (health bar) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 215 | 858 | 42 | house documents | 4 | 1 500 | **.687** | .650 | **+3.7 [+1.7, +5.5]** | 133 / 78, p < .001 | .824 | −13.7 | 0.85 (×1.08) | ×1.9927 ✓ | gain |
| 4 | 215 | 858 | 43 | house documents | 4 | 1 500 | **.682** | .646 | **+3.6 [+1.9, +5.5]** | 122 / 68, p < .001 | .824 | −14.2 | 0.82 (×1.02) | ×1.9927 ✓ | gain |
| 2 | 429 | 1 716 | 42 | house documents | 4 | 1 500 | **.683** | .650 | **+3.3 [+1.4, +5.3]** | 135 / 85, p = .001 | .824 | −14.1 | 0.92 (×1.16) | ×3.9834 ✓ | gain |
| 2 | 429 | 1 716 | 43 | house documents | 4 | 1 500 | **.703** | .646 | **+5.7 [+3.7, +7.8]** | 162 / 76, p < .001 | .824 | −12.1 | 0.91 (×1.14) | ×3.9834 ✓ | gain |
| 4 | 240 | 2 396 | 42 | 10-page documents | 10 | 1 407 | **.539** | .505 | **+3.4 [+1.5, +5.5]** | 126 / 78, p = .001 | .672 | −13.3 | 2.64 (×1.10) | ×1.9954 ✓ | gain |
| 4 | 240 | 2 396 | 43 | 10-page documents | 10 | 1 407 | **.545** | .523 | **+2.2 [+0.3, +4.1]** | 114 / 83, p = .032 | .672 | −12.7 | 2.50 (×1.10) | ×1.9954 ✓ | promising (0.8 pt under the bar) |
| 2 | 479 | 4 787 | 42 | 10-page documents | 10 | 1 407 | .499 | .505 | −0.6 [−2.6, +1.4] | 101 / 110, p = .58 | .672 | −17.3 | 3.21 (×1.34) | ×3.9871 ✓ | no effect |
| 2 | 479 | 4 787 | 43 | 10-page documents | 10 | 1 407 | .524 | .523 | +0.1 [−2.1, +2.1] | 118 / 117, p = 1.0 | .672 | −14.9 | 2.90 (×1.28) | ×3.9871 ✓ | no effect |
| 4 | 240 | 9 583 | 43 | **40-page documents** | 40 | 1 407 | **.397** | .444 | **−4.7 [−6.8, −2.6]** | 79 / 145, p < .001 | .659 | −26.2 | 6.30 (×1.04) | ×1.9954 ✓ | **LOSS** |
| 4 | 240 | 9 583 | 42 | **40-page documents** | 40 | 1 407 | **.370** | .419 | **−5.0 [−7.1, −2.9]** | 81 / 151, p < .001 | .659 | −28.9 | 6.81 (×1.12) | ×1.9954 ✓ | **LOSS** |
| 2 | 479 | ≈ 19 140 | 42 | 40-page documents | 40 | 1 407 | running (job 199776) | .419 | — | — | .659 | — | — | — | — |
| 2 | 479 | ≈ 19 140 | 43 | 40-page documents | 40 | 1 407 | running (job 199777) | .444 | — | — | .659 | — | — | — | — |

Health of every finished row: all 1 500 / 1 407 rows judged, `judge_unparseable` 0, **zero** prompts over the
decoder limit, longest prompt 1 060 of 2 048 (house, rate 4), 2 023 of 3 072 (house, rate 2), 2 786 of 3 328
(10 pages, rate 4), 5 196 of 6 144 (10 pages, rate 2), 10 196 of 11 264 (40 pages, rate 4). **Answers at the
512-token cap**, measured on all fourteen files (jobs 199566 and 199744): 0.13 % / 0.07 % and 0.00 % on house
documents, 1.28 % / 2.06 % / 1.42 % on 10 pages, **1.85 % on 40 pages at rate 4** against 2.49 % at the trained
rate — every row far under the law's 5 % bar, so no score here is distorted by the cap, and the 40-page loss is
not an artefact of truncated answers. The seed-42 40-page pair was measured the same way (job 199778, CPU,
exit 0): **3.27 %** at rate 4 against **2.91 %** at the trained rate — 0.4 points apart, both far under the
5 % bar, nowhere near enough to make a 5-point accuracy loss. Every other health bar of that row passes too:
slots ×1.99536 against the bar 2.00 ± .02, 1 407 / 1 407 rows judged on both sides, `judge_unparseable` 0,
zero prompts over the limit (longest 10 196 of 11 264).

**Which of the two low rates is better** (read on the SAME model and the SAME questions, so this is a real test,
not a subtraction of two differences):

| document set | model (seed) | n pairs | rate 2 − rate 4 (pt, 95 % CI) | McNemar (2 only / 4 only, p) | reading |
|---|---|---|---|---|---|
| house documents (4 pages) | 42 | 1 500 | −0.3 [−1.9, +1.4] | 80 / 85, p = .76 | no difference |
| house documents (4 pages) | 43 | 1 500 | **+2.1 [+0.4, +3.8]** | 99 / 67, p = .016 | rate 2 slightly ahead |
| 10-page documents | 42 | 1 407 | **−4.1 [−6.0, −2.1]** | 63 / 120, p < .001 | rate 4 clearly ahead |
| 10-page documents | 43 | 1 407 | **−2.1 [−3.9, −0.4]** | 74 / 104, p = .029 | rate 4 ahead |

On long documents four times the slots is **worse** than twice the slots, at both seeds. On short documents the
two seeds disagree in sign, so there is no consistent difference there. **Twice the slots (4 tokens per slot) is
the better of the two low rates.**

**Where the short-document gain comes from** (4-page house documents, rate 4 vs the trained rate, paired,
500 questions per source, both seeds):

| source | seed 42: Δ judge accuracy (pt, 95 % CI, p) | seed 43: Δ judge accuracy (pt, 95 % CI, p) |
|---|---|---|
| MP-DocVQA (dense printed pages), n 500 | **+7.0 [+3.4, +10.6]**, p < .001 | **+7.8 [+4.6, +11.2]**, p < .001 |
| InfographicVQA, n 500 | +2.6 [−0.6, +5.8], p = .17 | **+5.0 [+2.0, +8.2]**, p = .004 |
| SlideVQA (slides), n 500 | +1.4 [−1.4, +4.2], p = .39 | −2.0 [−4.6, +0.8], p = .18 |

Only **dense printed pages replicate**: ≈ +7 points with the interval above zero at both seeds. Slides never
move (the interval spans zero at both seeds and the two signs disagree). Infographics are mixed — one seed
clears, one does not.

### 4.2 The length pattern — first measurement

| tokens per slot | Δ at 4-page house documents (pt) | Δ at 10-page documents (pt) | Δ at 40-page documents (pt) | Δ from 10 to 40 pages, same 1 407 questions (pt, 95 % CI) | reading |
|---|---|---|---|---|---|
| 4, seed 42 | +3.7 [+1.7, +5.5] | +3.4 [+1.5, +5.5] | **−5.0 [−7.1, −2.9]** | **−8.4 [−11.1, −5.7]**, n 1 407, sign p 3.1e−09 | the benefit of extra slots reverses as the document grows |
| 4, seed 43 | +3.6 [+1.9, +5.5] | +2.2 [+0.3, +4.1] | **−4.7 [−6.8, −2.6]** | **−6.9 [−9.6, −4.2]**, n 1 407, sign p 4.7e−07 | same sign, same size — the reversal replicates |
| 2, seed 42 | +3.3 [+1.4, +5.3] | −0.6 [−2.6, +1.4] | running (job 199776) | pending | pending |
| 2, seed 43 | +5.7 [+3.7, +7.8] | +0.1 [−2.1, +2.1] | running (job 199777) | pending | pending |

Only the **last column** is a length test. The first three columns are three separate question sets, so the
house-document figure can never be differenced against the others; the 10-page and 40-page sets share the same
1 407 questions, and only those two are compared, with `scripts/longdoc/length_effect.py --strip_bucket`.

**Both control checks this contrast must pass were re-run at BOTH seeds and passed.** Campaign longdoc's
recorded dilution effect comes back at **+2.84 pt** (seed 42) against a recorded +2.843 and at **+3.34 pt**
(seed 43) against a recorded +3.340 — bar ±0.1 pt, n 1 407 each — and a file paired against itself gives
exactly **+0.0000**, n 1 407. The uncompressed decoder beats the trained-rate control by **+21.5 pt**
[+18.6, +24.6] on the 40-page set, far past the ≥ +10 pt the law requires before any pairing on that set counts.

### 4.3 Same number of slots, different document length (no new cell; read off the files above)

Is the 40-page loss about **how many slots** the decoder must read, or about **how much document** is in them?
Two reads of this campaign happen to use almost the same slot budget:

| what is read | tokens per slot | slots per question (mean) | n questions | judge accuracy ↑, seed 42 | judge accuracy ↑, seed 43 |
|---|---|---|---|---|---|
| 10 pages, four times the slots | 2 | 4 787 | 1 407 | .499 | .524 |
| 40 pages, the trained rate | 8 | 4 803 | 1 407 | .419 | .444 |

At an equal slot budget (≈ 4 800 slots), reading **ten pages finely beats reading forty pages coarsely** by
about 8 points at both seeds. These are two different document sets (a 10-page window and a 40-page window of
the same PDFs), so this is printed side by side as the law requires and is **not** a paired test; it is a
caution against reading the 40-page loss as "too many slots" alone. The second matched pair the law names
(10 pages at rate 4 ≈ 2 396 slots vs 20 pages at the trained rate ≈ 2 460) cannot be filled: the 20-page read
of these models belongs to arm C, which has not run.

**Against the "good enough" bar.** The owner's bar is within 2 points of the uncompressed decoder on the same
questions. Nothing here comes close, and at 40 pages more slots move the wrong way: the gap to the uncompressed
decoder (.659 on those 1 407 questions) is −24.0 pt (seed 42) / −21.5 pt (seed 43) at the trained rate and
widens to **−28.9 / −26.2 pt** at twice the slots. On shorter documents extra slots close about a quarter of
the gap (house documents −17.4 → −13.7 pt; 10 pages −16.7 → −13.3 pt) and still leave 12–14 points.

## 5. What is still missing before the question is fully answered

1. **40 pages at 2 tokens per slot, both seeds** (jobs 199776 / 199777, running since 2026-12-16 07:30).
   They complete the rate ladder at the long end. Everything at 4 tokens per slot is now read at both seeds.
2. The side arms the owner asked to prepare — raw pages shrunk to the same token count, retrieval of the top
   pages, the missing control reads, slot-content recall by rate, 20 pages, position step 4, text at rate 4.
   They were priced at about 20 GPU-hours and sit past the 25 the owner released, so **one question reaches the
   owner before the first of them**. That question now has to carry a second number: preemption on the
   best-effort queue restarts a 40-page set from scratch, so the campaign has consumed **28.9 GPU-hours** of
   wall time (measured over every attempt, `sacct --duplicates`) against a 22.6-hour projection for the same
   cells — the seed-42 40-page cell alone took **12.1 hours** across six attempts for work priced at 3.9. With
   the two running cells it is on course for 38–42 hours before any side arm starts, against a 52-hour ceiling.
   The side arms no longer fit as planned; a cheaper subset must be offered.

**Known limitation, named in advance:** only the rate of the **image** slots can be changed at inference
(`eval_mm_4b.sh`'s `--image_compr_rate`). A text slot rate would need a change inside the evaluation or model
code, which this campaign is forbidden to touch; the text arm uses the config override instead and is reported
separately.

## 6. What this means, in plain words

The owner fixed three readings in advance. The numbers now point, at **both seeds**, at the **second** one:

> *a gain at 10 pages but a loss at 40 → the decoder must first be trained to read many slots.*

Giving a decoder trained at 8 tokens per slot twice as many slots, for free, at inference, makes it better on
pages it can still hold in its head (4 pages: +3.7 / +3.6 points; 10 pages: +3.4 / +2.2) and worse once the
prompt grows to roughly 9 600 slots (40 pages: −5.0 / −4.7). The two seeds agree in sign and in size at every
length, and the within-set length test — the same 1 407 questions read at 10 and at 40 pages — gives −8.4 and
−6.9 points. That is the signature of a decoder that was never trained to read that many slots, not of slots
that carry nothing: the same manoeuvre helps when there are fewer of them, and at an equal slot budget ten
pages read finely beat forty pages read coarsely (section 4.3). A chain **trained** at a lower rate is
therefore still an open question, and the honest version of it is "train the decoder to read many slots", not
"read more slots at inference".

Two cautions before this is treated as settled. The rate ladder is not finished: four times the slots on
40-page documents is still running at both seeds. And none of these reads comes near the owner's "good enough"
bar of within 2 points of the uncompressed decoder — the best of them is 12.7 points below it, and the 40-page
read is 28.9 points below it at seed 42 and 26.2 at seed 43.
