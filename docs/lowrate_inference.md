# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

Status 2026-12-16 00:40: **the first full-set accuracy reads have landed.** Reading at 4 tokens per slot
(twice the slots) beats the trained rate on 4-page house documents at both seeds (+3.7 / +3.6 pt, both CIs above
0, both clearing the owner's +3-pt bar) and on 10-page documents at both seeds (+3.4 pt, bar cleared, and +2.2 pt,
0.8 pt under the bar = PROMISING by the law, not a pass). Reading at 2 tokens per slot helps on house documents
and does nothing on 10 pages. The 40-page rows — the ones the owner's question turns on — are still running. Sections 1-3 are the engineering
checks; section 4 holds the accuracy tables, section 5 what is still missing.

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
| 4 | 215 | 858 | 43 | house documents | 4 | 1 500 | **.682** | .646 | **+3.6 [+1.9, +5.5]** | 122 / 68, p < .001 | .824 | −14.2 | 0.82 (×1.03) | ×1.9927 ✓ | gain |
| 2 | 429 | 1 716 | 42 | house documents | 4 | 1 500 | **.683** | .650 | **+3.3 [+1.4, +5.3]** | 135 / 85, p = .001 | .824 | −14.1 | 0.92 (×1.16) | ×3.9834 ✓ | gain |
| 4 | 240 | 2 396 | 42 | 10-page documents | 10 | 1 407 | **.539** | .505 | **+3.4 [+1.5, +5.5]** | 126 / 78, p = .001 | .672 | −13.3 | 2.64 (×1.10) | ×1.9954 ✓ | gain |
| 4 | 240 | 2 396 | 43 | 10-page documents | 10 | 1 407 | **.545** | .523 | **+2.2 [+0.3, +4.1]** | 114 / 83, p = .032 | .672 | −12.7 | 2.50 (×1.10) | ×1.9954 ✓ | promising (0.8 pt under the bar) |
| 2 | 479 | 4 787 | 42 | 10-page documents | 10 | 1 407 | .499 | .505 | −0.6 [−2.6, +1.4] | 101 / 110, p = .58 | .672 | −17.3 | 3.21 (×1.34) | ×3.9871 ✓ | no effect |
| 2 | 479 | 4 787 | 43 | 10-page documents | 10 | 1 407 | running (job 199563) | .523 | — | — | .672 | — | — | — | — |
| 4 | 240 | ≈ 9 580 | 42 | 40-page documents | 40 | 1 407 | running (job 199323) | .419 | — | — | .659 | — | — | — | — |
| 4 | 240 | ≈ 9 580 | 43 | 40-page documents | 40 | 1 407 | running (job 199324) | .444 | — | — | .659 | — | — | — | — |
| 2 | 479 | ≈ 19 140 | 42 / 43 | 40-page documents | 40 | 1 407 | not launched | .419 / .444 | — | — | .659 | — | — | — | — |

Health of every finished row: all 1 500 / 1 407 rows judged, `judge_unparseable` 0, **zero** prompts over the
decoder limit, longest prompt 1 060 of 2 048 (house, rate 4), 2 023 of 3 072 (house, rate 2), 2 786 of 3 328
(10 pages, rate 4), 5 196 of 6 144 (10 pages, rate 2). **Answers at the 512-token cap, measured on all ten files
(job 199566, the six low-rate rows and their four trained-rate twins):** 0.13 % and 0.07 % on house documents at
rate 4 / rate 2, 1.28 % and 2.06 % on 10 pages at rate 4 / rate 2, against 0.00 % and 1.14 % at the trained rate —
every row far under the law's 5 % bar, so no score here is distorted by the cap.

**Where the house-document gain comes from** (judge accuracy per source, 500 questions each, rate 4 vs the trained
rate, seed 42 / seed 43): InfographicVQA .548 / .552 vs .522 / .502, MP-DocVQA .780 / .774 vs .710 / .696,
SlideVQA .732 / .720 vs .718 / .740. The gain is in the dense printed pages; slides, which are already easy, do
not move.

**What the finished rows say.** More slots at inference help, and they help at both seeds. Giving the decoder
twice as many slots per page, with no training at all, is worth about **+3.6 pt on 4-page house documents** and
**+2.2 to +3.4 pt on 10-page documents**. Four times the slots (2 tokens per slot) buys nothing beyond that, and
on long documents it costs: read on the SAME model and the SAME questions (seed 42, jobs 199325 vs 199323),
rate 2 − rate 4 = **−0.3 pt [−1.9, +1.4]**, McNemar p = .76 on house documents (n 1 500 pairs) and **−4.1 pt
[−6.0, −2.1]**, 63 / 120 discordant, p < .001 on 10-page documents (n 1 407 pairs) — on top of a third more time
per question. Twice the slots is the better of the two low rates, and the price of rate 4 is small: 3 to 10 %
more model time per question.

**What they do not say.** Nothing here answers the owner's question yet, because the owner's question is about
**long** documents and the 40-page rows are still running. The campaign's own written prediction — a gain on
40 pages and little or nothing on 4-page house documents — is already **half wrong**: the house-document gain
is one of the clearest effects measured. That prediction is kept, marked, and not deleted.

**Against the "good enough" bar.** Even the best low-rate read stays **12.7 to 14.2 points** below the
uncompressed decoder on the same questions. Twice the slots closes roughly a quarter of that gap (house
documents: −17.4 → −13.7 pt; 10 pages: −16.7 → −13.3 pt). It is a real improvement and nowhere near the
owner's 2-point bar.

### 4.2 The length pattern — pending

The second table the campaign owes (Δ at 4 pages, Δ at 10, Δ at 40, and the difference of differences with its
interval, n 1 407) needs the 40-page rows. What exists so far, in points of judge accuracy against the trained
rate:

| tokens per slot | Δ, 4-page house documents | Δ, 10-page documents | Δ, 40-page documents | reading |
|---|---|---|---|---|
| 4 | +3.7 (s42) / +3.6 (s43) | +3.4 (s42) / +2.2 (s43) | running | nothing is measured yet about length |
| 2 | +3.3 (s42) | −0.6 (s42) | not launched | nothing is measured yet about length |

Read with care, and this is the correction the 2026-12-16 verifier pass forced: 4-page house documents are a
**different question set** from the 10-page documents, so the first two columns are two separate paired
differences — their intervals overlap ([+1.7, +5.5] against [+1.5, +5.5] at seed 42) and comparing them is not a
test. **No length trend has been measured in this campaign**, in either direction. The only length test the law
allows is 10 pages against 40 pages, which share the same 1 407 questions. The 40-page column uses the same 1 407 questions
as the 10-page column and will be read with `scripts/longdoc/length_effect.py --strip_bucket`.

## 5. What is still missing before the owner's question is answered

1. **40 pages at 4 tokens per slot, both seeds** (jobs 199323 / 199324, running, ≈ 3 h left each). This is the
   row the owner's three readings turn on.
2. **10 pages at 2 tokens per slot, seed 43** (job 199563, launched this wake) — completes both seeds for rate 2.
3. **40 pages at 2 tokens per slot**, both seeds — released by the feasibility trial, queued behind arm A.
4. The side arms the owner asked to prepare (raw pages shrunk to the same token count, retrieval of the top
   pages, the missing control reads, slot-content recall by rate, 20 pages, position step 4, text at rate 4).
   Together these cost about 20 GPU-hours and sit past the 25 the owner released, so **one question reaches the
   owner before the first of them**.

**Known limitation, named in advance:** only the rate of the **image** slots can be changed at inference
(`eval_mm_4b.sh`'s `--image_compr_rate`). A text slot rate would need a change inside the evaluation or model
code, which this campaign is forbidden to touch; the text arm uses the config override instead and is reported
separately.
