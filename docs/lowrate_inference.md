# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

**Status 2026-12-16 20:30 — every RATE measurement is finished; the equal-token raw-page check is half read, three
cells running (section 7).** More slots help on short and medium documents and **hurt on long ones, more the more you
add**. At 4 tokens per slot (twice the slots) the models read 4-page house documents **+3.7 / +3.6 points** better than
their own trained rate (seed 42 / seed 43), 10-page documents **+3.4 / +2.2** better, and 40-page documents **-5.0 /
-4.7 points WORSE**. At 2 tokens per slot (four times the slots) the 40-page loss doubles: **-11.1 / -12.1 points**
(n 1,407 questions per seed, every interval entirely below zero, p < .001). On the same 1,407 questions the swing from
10 pages to 40 pages is **-8.4 / -6.9 points** at 4 tokens per slot and **-10.5 / -12.2** at 2 — same sign at every
seed and rate, all far outside the +/-2.5-point noise of that contrast. The extra slots really do hold more of the page
(job 199782, section 5.1): page word recall rises from .697 at the trained rate to **.739 at 4 tokens per slot**
(+4.1 points, n 360 pages, interval above zero) and **stops rising there** (.734 at 2 tokens per slot). So the slots
are not empty; the decoder cannot use them once the prompt gets long.

**What is new on 2026-12-16 evening (job 199851, section 7):** the campaign now has the first half of the one check
that can veto a trained low-rate chain — the same questions answered by the plain uncompressed decoder from pages
**shrunk to the same number of tokens a page gets as slots**. Compression is worth a great deal at the rate the models
were trained at (**+24.7 points** on 4-page documents, **+15.3 / +17.1** on 10-page documents, over the raw page at the
same tokens) and **worth nothing extra at 4 tokens per slot on 10-page documents** (+0.4 / +0.9 points, interval across
zero) while still winning on 4-page documents (+8.0 points). The 40-page half is running (jobs 200117 / 200118) and the
4-page half is being re-read in the campaign's own answer-cap regime (job 200120). The other side arms (retrieval of
the top pages, the missing control reads) are **not** run — they no longer fit under the 52-hour ceiling. Sections 1-3
are the engineering checks; section 4 holds the accuracy tables, section 5 the slot-content result and what stays
missing, section 6 the reading for the owner, section 7 the equal-token check and the one decision left.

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

The **page-transcription** read (the one section 5.1 uses) was checked the same way and is even tighter — it is
bit-exact. The same stage-2 model transcribing the same 360 gold pages, recorded on 2026-12-02 (job 194828, one
node) and read again on 2026-12-14 (job 198524, another node, after the 2026-12-11 code merge), gives:

| page source | pages | word recall, 2026-12-02 ↑ | word recall, 2026-12-14 ↑ | difference (pt, 95 % CI) | pages that differ ↓ |
|---|---|---|---|---|---|
| InfographicVQA | 120 | .529 | .529 | +0.000 [+0.000, +0.000] | 0 |
| MP-DocVQA | 120 | .782 | .782 | +0.000 [+0.000, +0.000] | 0 |
| SlideVQA | 120 | .781 | .781 | +0.000 [+0.000, +0.000] | 0 |
| all | 360 | **.697** | **.697** | **+0.000 [+0.000, +0.000]** | **0 / 360** |

Word recall = the share of the uncompressed decoder's own transcription of that page whose words reappear in
the page rebuilt from the `<MEM>` slots. The read is greedy, so it repeats exactly; this costs no GPU time
(it pairs two finished files) and it turns the ±1-point known-positive bar of section 5.1 into "any deviation
at all means the rate knob changed the trained-rate path".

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
| 2 | 479 | 19 148 | 42 | **40-page documents** | 40 | 1 407 | **.309** | .419 | **−11.1 [−13.3, −8.9]** | 65 / 221, p < .001 | .659 | −35.0 | 8.10 (×1.33) | ×3.9871 ✓ | **LOSS** |
| 2 | 479 | 19 148 | 43 | **40-page documents** | 40 | 1 407 | **.323** | .444 | **−12.1 [−14.3, −9.8]** | 61 / 231, p < .001 | .659 | −33.5 | 7.70 (×1.27) | ×3.9871 ✓ | **LOSS** |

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
The two **40-page reads at 2 tokens per slot** (jobs 199776 / 199777, both COMPLETED exit 0 on the first
attempt, 4 h 04 m and 3 h 56 m) pass every bar that can be read from the files and the logs: slots ×3.98709
against the bar 3.99 ± .02 (26 941 595 slots against the trained rate's 6 757 206, 19 148 per question),
1 407 / 1 407 rows judged on both, `judge_unparseable` 0, **zero** prompts over the decoder limit (longest
19 962 of the 21 504 allowed), one attempt each. Their share of answers at the 512-token cap (job 199781, CPU,
exit 0) is **3.41 %** (seed 42) and **2.49 %** (seed 43), against **2.91 %** and **2.49 %** for the
trained-rate twins of the same set — all four under the law's 5 % bar and at most 0.5 points apart, so the
11- to 12-point accuracy loss is not an artefact of truncated answers.

**Which of the two low rates is better** (read on the SAME model and the SAME questions, so this is a real test,
not a subtraction of two differences):

| document set | model (seed) | n pairs | rate 2 − rate 4 (pt, 95 % CI) | McNemar (2 only / 4 only, p) | reading |
|---|---|---|---|---|---|
| house documents (4 pages) | 42 | 1 500 | −0.3 [−1.9, +1.4] | 80 / 85, p = .76 | no difference |
| house documents (4 pages) | 43 | 1 500 | **+2.1 [+0.4, +3.8]** | 99 / 67, p = .016 | rate 2 slightly ahead |
| 10-page documents | 42 | 1 407 | **−4.1 [−6.0, −2.1]** | 63 / 120, p < .001 | rate 4 clearly ahead |
| 10-page documents | 43 | 1 407 | **−2.1 [−3.9, −0.4]** | 74 / 104, p = .029 | rate 4 ahead |
| 40-page documents | 42 | 1 407 | **−6.1 [−7.9, −4.3]** | 46 / 132, p < .001 | rate 4 clearly ahead |
| 40-page documents | 43 | 1 407 | **−7.4 [−9.4, −5.5]** | 50 / 154, p < .001 | rate 4 clearly ahead |

On long documents four times the slots is **worse** than twice the slots, at both seeds and both lengths, and
the penalty grows with the document: −2 to −4 points at 10 pages, −6 to −7 points at 40. On short documents the
two seeds disagree in sign, so there is no consistent difference there. **Twice the slots (4 tokens per slot) is
the better of the two low rates.** At 40 pages the whole ladder runs one way — trained rate .419 / .444, twice
the slots .370 / .397, four times the slots .309 / .323 — so on long documents accuracy falls monotonically as
slots are added.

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
| 2, seed 42 | +3.3 [+1.4, +5.3] | −0.6 [−2.6, +1.4] | **−11.1 [−13.3, −8.9]** | **−10.5 [−13.2, −7.6]**, n 1 407, sign p 7.5e−13 | four times the slots: the reversal is bigger still |
| 2, seed 43 | +5.7 [+3.7, +7.8] | +0.1 [−2.1, +2.1] | **−12.1 [−14.3, −9.8]** | **−12.2 [−15.1, −9.2]**, n 1 407, sign p 7.2e−16 | same sign, same size — it replicates |

Only the **last column** is a length test. The first three columns are three separate question sets, so the
house-document figure can never be differenced against the others; the 10-page and 40-page sets share the same
1 407 questions, and only those two are compared, with `scripts/longdoc/length_effect.py --strip_bucket`.

**Both control checks this contrast must pass were re-run for every row above, at BOTH seeds, and passed.**
Campaign longdoc's recorded dilution effect comes back at **+2.84 pt** (seed 42) against a recorded +2.843 and
at **+3.34 pt** (seed 43) against a recorded +3.340 — bar ±0.1 pt, n 1 407 each — and a file paired against
itself gives exactly **+0.0000**, n 1 407, at both seeds and both rates. The uncompressed decoder beats the
trained-rate control by **+21.5 pt** [+18.6, +24.6] on the 40-page set, far past the ≥ +10 pt the law requires
before any pairing on that set counts.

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
decoder (.659 on those 1 407 questions) is −24.0 pt (seed 42) / −21.5 pt (seed 43) at the trained rate, widens
to **−28.9 / −26.2 pt** at twice the slots and to **−35.0 / −33.5 pt** at four times the slots. On shorter
documents extra slots close about a quarter of the gap (house documents −17.4 → −13.7 pt; 10 pages
−16.7 → −13.3 pt) and still leave 12–14 points.

## 5. What is finished, and what stays missing

1. **Every rate measurement has finished; three equal-token cells are running.** The twelve full-set accuracy
   reads (three document lengths x two low rates x two seeds, each paired against the same model read at its
   trained rate), their four health cells, the feasibility and same-code checks, the slot-content cell of
   section 5.1 and the 10-page equal-token raw-page cell of section 7 — all COMPLETED exit 0, every health bar read
   and passed. Launched 2026-12-16 20:30 and still running: **jobs 200117 / 200118** (the 40-page half of the
   equal-token check, one pixel budget each) and **job 200120** (its 4-page half, re-read at the campaign's own
   512-token answer cap). Together about 4.4 GPU-hours of the 10.2 left.

### 5.1 Do the extra slots actually HOLD more of the page? (job 199782, finished)

The accuracy tables say more slots help short documents and hurt long ones. They cannot say *why*. This cell
asks the slots directly: the same stage-2 model is made to **transcribe** each of the same 360 gold pages from
its slots alone, at 8, then 4, then 2 tokens per slot, in one job on one node (COMPLETED exit 0 on the first
attempt, 4 h 16 m, 4.28 GPU-hours against the 4.6 projected). The score is **word recall** = the share of the
uncompressed decoder's own transcription of that page whose words reappear in the page rebuilt from the slots.
Pages are paired one by one (`scripts/longdoc/recall_pair.py`), so each row is a test, not a subtraction.

| tokens per slot (compression) | slots per page ↑ (mean) | slots over the 360 pages ↑ | slots vs the trained rate (health bar) | pages | page word recall ↑ | Δ vs the trained rate (pt, 95 % CI) | pages better / worse, sign p | pages whose answer appears in the rebuild ↑ |
|---|---|---|---|---|---|---|---|---|
| 8 (trained) | 108.7 | 39 140 | 1.00 (reference) | 360 | **.697** | — (reference) | — | 198 / 360 |
| 4 | 216.7 | 77 994 | **×1.9927** (bar 2.00 ± .02 ✓) | 360 | **.739** | **+4.1 [+1.8, +6.3]** | 205 / 103, p 6.4e−09 | 207 / 360 |
| 2 | 433.1 | 155 910 | **×3.9834** (bar 3.99 ± .02 ✓) | 360 | **.734** | **+3.7 [+1.5, +5.9]** | 199 / 112, p 9.2e−07 | 204 / 360 |

Paired directly against each other on the same 360 pages, **4 tokens per slot and 2 tokens per slot hold the
same amount of page**: −0.4 points [−2.5, +1.6], 128 pages better / 166 worse — inside the campaign's
1.2-point noise band. Per page source, at 4 tokens per slot: **MP-DocVQA (dense printed pages) +7.1
[+3.6, +11.0]**, p 1.5e−10; SlideVQA +2.6 [−1.8, +6.7]; InfographicVQA +2.7 [−1.2, +6.6] — the same ordering
as the answer gains of section 4.1, where only dense printed pages replicate.

**The built-in check passed exactly.** The trained-rate pass reproduced the recorded transcription read
(section 3) on **360 / 360 pages** — +0.000 [+0.000, +0.000] word recall in every source, .529 / .782 / .781,
198 answers found, and 39 140 slots to the unit — so the new launcher and the rate knob leave the trained-rate
path untouched, and any deviation in the other two rows is the rate and nothing else.

**What it means.** Of the two readings fixed before the cell ran, the second is the one that happened:

| what came back | what it means |
|---|---|
| ~~recall flat across the three rates~~ | ruled out: recall rises by 4.1 points at twice the slots, interval above zero, 205 of 308 changed pages improving |
| **recall rises while the answers do not follow** | the slots **do** hold more and a decoder trained at 8 tokens per slot cannot turn it into answers once the document is long. This is the case for *training* a low-rate chain — it is **not** a prediction that training will pay (campaign firstshot settled on 2026-12-16, jobs 199747 / 199748, that better page rebuilding did **not** become better answers) |

A third thing the cell was not asked but answered: **the page content saturates at 4 tokens per slot.** Doubling
the slots again (rate 2) adds 78 000 more slots and no more page. That matches the accuracy side, where 2 tokens
per slot is never better than 4 on long documents, and it says a trained chain, if one is ever run, should be
trained at 4 tokens per slot and not finer.

**Scope, stated plainly.** This was measured on the **stage-2 model** (`expQ/rebuild/P/model` — page
transcription is a stage-2 task, the finetunes were not trained to transcribe) and on **single pages** from the
4-page house corpus, not on 10- or 40-page documents. It says what one page's slots contain; it does not say how
a decoder behaves with 19 000 of them.

2. **The other side arms will NOT run** — raw pages shrunk to the same token count, retrieval of the top pages,
   the missing control reads, 20 pages, position step 4, text at rate 4. They were priced at about 20
   GPU-hours and do not fit: preemption on the best-effort queue restarts a 40-page set from scratch, so the
   campaign has consumed **39.9 GPU-hours** of wall time (measured over every attempt of every cell,
   `sacct --duplicates`, 2026-12-16 17:30) against a 22.6-hour projection for the same cells — the seed-42
   40-page read at twice the slots alone took **12.1 hours** across six attempts for work priced at 3.9.
   **≈ 12.1 hours** remain under the 52-hour ceiling, so at most one of them could be started, and section 6
   says which one would be worth it.
3. **What no cell here can settle.** Whether a chain *trained* at 4 tokens per slot would hold up on long
   documents. This campaign changes the rate only at inference; training is out of its scope by law. **This is
   the one question left for the owner** and it is put once, at the close of the campaign, with the tables
   above beside it: is a chain trained at 4 tokens per slot worth about 60 GPU-hours?

**Known limitation, named in advance:** only the rate of the **image** slots can be changed at inference
(`eval_mm_4b.sh`'s `--image_compr_rate`). A text slot rate would need a change inside the evaluation or model
code, which this campaign is forbidden to touch; the text arm uses the config override instead and is reported
separately.

## 6. What this means, in plain words

The owner fixed three readings in advance. The numbers now point, at **both seeds and both low rates**, at the
**second** one:

> *a gain at 10 pages but a loss at 40 → the decoder must first be trained to read many slots.*

Giving a decoder trained at 8 tokens per slot more slots, for free, at inference, makes it better on pages it
can still hold in its head (4 pages: +3.7 / +3.6 points; 10 pages: +3.4 / +2.2 at twice the slots) and worse
once the prompt grows past roughly 9 600 slots (40 pages: −5.0 / −4.7 at twice the slots, −11.1 / −12.1 at four
times). **The more slots are added at 40 pages, the worse it gets** — .419 / .444 at the trained rate, .370 /
.397 at twice the slots, .309 / .323 at four times — and the within-set length test (the same 1 407 questions
read at 10 and at 40 pages) is negative in all four readings: −8.4 / −6.9 points at twice the slots, −10.5 /
−12.2 at four times.

That is the signature of a decoder that was never trained to read that many slots, not of slots that carry
nothing — and the last cell shows it directly rather than by inference. Made to transcribe a page from its
slots alone, the compressor recovers **.697 of the page at the trained rate and .739 at twice the slots**
(+4.1 points, n 360 pages, interval above zero, section 5.1). The extra slots are **not** empty. The same
manoeuvre helps when there are few of them, and at an equal slot budget ten pages read finely beat forty pages
read coarsely by about 8 points (section 4.3). So the bottleneck is the decoder, not the slot content, and a
chain **trained** at a lower rate is still an open question — the honest version of it being "train the
decoder to read many slots", not "read more slots at inference". It is an open route, not a promise: a sibling
campaign measured this month that better page rebuilding did not become better answers.

**And if such a chain is ever trained, train it at 4 tokens per slot, not finer.** Going from 4 to 2 adds
78 000 slots over those 360 pages and recovers no more of the page (−0.4 points [−2.5, +1.6]), while costing
accuracy on every long-document read. Four tokens per slot is where this compressor's page content runs out.

**One sentence the equal-token check adds (section 7).** On 10-page documents the whole gain of reading at 4 tokens
per slot is exactly what the plain decoder gets from a page shrunk to the same number of tokens (+0.4 / +0.9 points,
interval across zero) — so at that length the finer rate buys nothing a less aggressive image budget would not have
bought for free. Compression still earns its keep at the rate the models were trained at (+15.3 / +17.1 points over the
equal-token raw page at 10 pages, +24.7 at 4 pages) and at 4 pages at twice the slots (+8.0).

**The caution that has not moved.** None of these reads comes near the owner's "good enough" bar of within
2 points of the uncompressed decoder. The best of them is 12.7 points below it, and at 40 pages the reads are
28.9 / 26.2 points below it at twice the slots and 35.0 / 33.5 below it at four times.

## 7. The equal-token raw-page check, and the one decision left for the owner

Everything this campaign can measure about the *rate knob* is measured. One question remains and it is the owner's,
not the wake's (this campaign trains nothing, by law):

> **Is a chain *trained* at 4 tokens per slot worth about 60 GPU-hours** (a new chain from stage 1)?

Before that is funded, the law runs one cheap check that can veto it (arm E, owner-accepted 2026-12-16 17:48). It asks
the fairest hostile question: **instead of compressing a page into slots, just shrink the page image until it costs the
same number of tokens, and let the plain uncompressed decoder read it.** If plain shrinking matches compression, the
compressor is not earning its training.

| pixel budget per page | visual tokens per page (measured) | the equal-token twin of | status |
|---|---|---|---|
| 125,952 px | 111.8 (10 pages) · 109.7 (4 pages) | a page's slots at the **trained** rate (8 tokens per slot) | the calibration row the law requires FIRST |
| 251,904 px | 227.3 (10 pages) · 228.7 (4 pages) | a page's slots at **4 tokens per slot** | the row that can veto |

Measured tokens per page come out slightly **under** the slot counts they stand in for (111.8 against 123, 227.3
against 246), so every row below is conservative **in favour of** compression.

**Result so far** (judge = Qwen3-8B rubric, answers capped at 512 tokens, paired per question with
`scripts/paired_judge.py`; Δ is **compressed minus raw**, so positive = compression wins):

| document length | tokens per page both sides get | compressed read, judge accuracy ↑ (model) | raw shrunken page, plain decoder, judge accuracy ↑ | Δ compressed − raw (pt, 95 % CI) | McNemar (compressed-only / raw-only, p) | n pairs | job |
|---|---|---|---|---|---|---|---|
| 4 pages (house) | ≈ 110, the **trained** rate | **.650** (seed 42, trained rate 8) | .403 | **+24.7 [+22.2, +27.3]** | 440 / 70, p < .001 | 1,500 | 199851 reading, raw file 2026-10-20 |
| 10 pages | 111.8, the **trained** rate | **.505** (seed 42) · **.523** (seed 43) | .3525 | **+15.3 [+12.2, +18.1]** · **+17.1 [+14.2, +20.0]** | 334 / 119 · 346 / 106, p < .001 | 1,407 | 199851 |
| 40 pages | ≈ 112, the **trained** rate | .419 (seed 42) · .444 (seed 43) | running | running | — | 1,407 | **200117** |
| 4 pages (house) | ≈ 229, **4 tokens per slot** | **.687** (seed 42, rate 4) | .607 | **+8.0 [+5.5, +10.5]** | 245 / 125, p < .001 | 1,500 | 199851 reading, raw file 2026-10-20 |
| 10 pages | 227.3, **4 tokens per slot** | .539 (seed 42) · .545 (seed 43) | .5359 | **+0.4 [−2.5, +3.1]** · **+0.9 [−1.9, +3.7]** | 204 / 199, p = .84 · 200 / 187, p = .54 | 1,407 | 199851 |
| 40 pages | ≈ 227, **4 tokens per slot** | .369 (seed 42) · .397 (seed 43) | running | running | — | 1,407 | **200118** |

*Caveat on the two 4-page raw rows, and what is being done about it:* they come from base reads recorded on
2026-10-20, which were produced before this campaign's regime — their answer cap is not recorded (the evaluation
default is 32 tokens, which cuts long sentences) and their lower pixel bound was 32,768 instead of 65,536. Both would
push the raw score **down**, i.e. flatter the compressed side. The effect is small here (those answers average 3.9
words, only 1.4 % run past 25 words) and cannot turn +8.0 points into a loss, but **job 200120 re-reads both budgets at
the campaign's own 512-token cap** so the table needs no asterisk.

**How the table is read, fixed by the law before any cell ran** (`CAMPAIGN.md`, "Fixed reading of arms E, M and T"):

- **Calibration first.** If the raw page at the trained-rate budget already beat today's compressed read, arm E would
  say nothing about the rate and veto nothing (the two sides differ — plain backbone vs finetuned chain). It does not:
  compression wins that row by **+24.7** points at 4 pages and **+15.3 / +17.1** at 10 pages. **The veto branch is
  live** at both lengths read so far.
- **Then the veto.** If the compressed read at 4 tokens per slot does **not** beat the raw page at the same tokens on
  **10 AND 40 pages**, a model trained at that rate is not worth proposing, whatever sections 4 and 5 gained. At
  10 pages it does **not** beat it — a tie at both seeds. The 40-page row (job 200118) is the other half; until it
  lands the veto has not fired.

**What the finished half already says, in plain words.** The value of compressing a page, rather than simply shrinking
it, is large at the rate these models were trained at and shrinks as the pages get more slots and the document gets
longer: **+24.7 points at 4 pages and +15.3 / +17.1 at 10 pages at the trained rate, +8.0 at 4 pages and 0 at 10 pages
at twice the slots.** Spending the extra tokens on a finer compression rate buys, on 10-page documents, exactly what
spending them on a less shrunken image would have bought for free.

Cost and budget: job 199851 cost **1.88 GPU-hours** over three attempts (two gpu-be preemptions) against the 2.7
projected; the three cells launched on 2026-12-16 evening are priced at about **4.4 GPU-hours** (from job 192267's
measured 3 h 22 m full-resolution 40-page base pass x the measured 0.51 reduced-pixel factor, and job 199851's measured
42-minute pass for the 4-page cell) of the **10.2** left under the 52-hour ceiling.

**The 60-GPU-hour decision itself is not taken here.** It is a choice of direction, it belongs to the owner, and it is
with the pisco chats as hand-off `ac979a`. What argues for it: the slots hold 4.1 points more of the page at 4 tokens
per slot, and the free inference-time version already gains +3.7 / +3.6 points on 4-page documents and +3.4 / +2.2 on
10-page documents at both seeds. What argues against it: at 40 pages the same manoeuvre loses 5 points; on 10-page
documents the gain is exactly what plain image shrinking gives for free; the decoder is the part that would have to
change; and a sibling campaign has just shown that better page rebuilding does not automatically become better answers.
