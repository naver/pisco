# Reading today's models at a lower compression rate (campaign `lowrate`)

**Question (owner, 2026-12-14):** for long documents, do more `<MEM>` slots help? The models were trained at
8 tokens per slot. We re-read them, **without training anything**, at 4 and 2 tokens per slot — 2× and 4× more
slots for the same page — and watch what happens as the document gets longer.

**Status 2026-12-17 — CLOSED by the owner.** The campaign is measured out, its last check VETOED the idea it was
testing, and on 2026-12-17 the owner answered the one open question with **option A: close on these tables**. Nothing
further is funded: no chain is trained at 4 tokens per slot (≈ 60 GPU-hours not spent), the retrieval arm is not run,
and 6.7 of the 52 GPU-hours go back unused. 23 of 36 planned cells ran, **45.3 GPU-hours** measured over every
attempt, every cell COMPLETED exit 0. What fired the veto (section 7): at 40 pages, reading at 4 tokens per slot is
**13.6 / 10.9 points WORSE** than letting the plain decoder read the same pages shrunk to the same number of tokens.
The law fixed that reading before the first cell ran, and it says a chain **trained** at 4 tokens per slot is not
worth proposing for long documents.

More slots help on short and medium documents and **hurt on long ones, more the more you add**. At 4 tokens per slot
(twice the slots) the models read 4-page house documents **+3.7 / +3.6 points** better than their own trained rate
(seed 42 / seed 43), 10-page documents **+3.4 / +2.2** better, and 40-page documents **-5.0 / -4.7 points WORSE**. At
2 tokens per slot (four times the slots) the 40-page loss doubles: **-11.1 / -12.1 points** (n 1,407 questions per
seed, every interval entirely below zero, p < .001). On the same 1,407 questions the swing from 10 pages to 40 pages
is **-8.4 / -6.9 points** at 4 tokens per slot and **-10.5 / -12.2** at 2 — same sign at every seed and rate, all far
outside the +/-2.5-point noise of that contrast. The extra slots really do hold more of the page (job 199782,
section 5.1): page word recall rises from .697 at the trained rate to **.739 at 4 tokens per slot** (+4.1 points,
n 360 pages, interval above zero) and **stops rising there** (.734 at 2 tokens per slot). So the slots are not empty;
the decoder cannot use them once the prompt gets long.

**What the equal-token check adds (jobs 199851 / 200117 / 200118 / 200120, section 7).** Compression is worth a great
deal at the rate the models were trained at — **+23.4 / +23.0 points** on 4-page documents, **+15.3 / +17.1** on
10-page documents and **+9.2 / +11.7** on 40-page documents over a raw page shrunk to the same token count. Spend the
extra tokens on a finer rate instead, and that advantage disappears: **+6.6 / +6.1 points** at 4 pages, **a tie**
(+0.4 / +0.9) at 10 pages, and a **13.6 / 10.9-point loss** at 40 pages. The arms the owner also asked to prepare
(retrieval of the top pages, the missing control reads) are **not** run — 45.3 of the 52 GPU-hours are spent and they
no longer fit. Sections 1-3 are the engineering checks; section 4 holds the accuracy tables, section 5 the
slot-content result and what stays missing, section 6 the reading for the owner, section 7 the equal-token check and
section 8 the owner's decision.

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

**Where the "model time per question" column comes from** (the campaign's price check against the owner's
"no worse than 3×" rule): each evaluation json's `summary.time_compress_mean_s + summary.time_decode_mean_s`, i.e.
compressing the pages plus generating the answer, excluding data loading and judging. At 40 pages the three rates
read **6.09 → 6.81 → 8.10 s** per question at seed 42 (×1.12 and ×1.33 over the trained rate) and
**6.06 → 6.30 → 7.70 s** at seed 43 (×1.04, ×1.27) — the most expensive row of the whole campaign is 1.33× the
trained rate, well inside the bar. Trained-rate files: `expQ/longread/ctl_P_s42/eval/` and
`expQ/longread/ctl_P_s43_m2/eval/mm_docqa_pisco_k1000_px1003520_cml1024_mnt512_longdoc_pages_1500_p40.json`;
rate-4 and rate-2 files: the same name with the `_r4_` / `_r2_` infix under `expQ/lowrate/m_s42/eval/` and
`expQ/lowrate/m_s43/eval/`. Recorded as probes on jobs 199323 / 199324 (rate 4) and 199776 / 199777 (rate 2).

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

1. **Everything this campaign set out to measure has finished — nothing is running.** The twelve full-set
   accuracy reads (three document lengths x two low rates x two seeds, each paired against the same model read at
   its trained rate), their five health cells, the feasibility and same-code checks, the slot-content cell of
   section 5.1 and all four equal-token raw-page cells of section 7 (jobs 199851 / 200117 / 200118 / 200120) —
   all COMPLETED exit 0, every health bar read and passed. 45.3 of the 52 GPU-hours are spent, 23 of 36 cells used.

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

2. **One side arm ran, the rest will not.** The raw-page check (section 7) was the one the owner released, and
   it is the one that decided the campaign. The others — retrieval of the top pages, the missing control reads,
   20 pages, position step 4, text at rate 4 — were priced at about 20 GPU-hours and do not fit: preemption on
   the best-effort queue restarts a 40-page set from scratch, so the campaign has consumed **45.3 GPU-hours** of
   wall time (measured over every attempt of every cell, `sacct --duplicates -X`, 2026-12-16 22:45) against a
   22.6-hour projection for the same cells — the seed-42 40-page read at twice the slots alone took **12.1
   hours** across six attempts for work priced at 3.9. **≈ 6.7 hours** remain under the 52-hour ceiling: enough
   for retrieval (arm T) and nothing else. That was put to the owner as an option; the owner chose to close
   instead (section 8), so those hours go back unspent.
3. **What no cell here can settle, and what the last cell settled anyway.** No inference-time read can prove how
   a chain *trained* at 4 tokens per slot would behave; training is out of this campaign's scope by law. What
   the equal-token check does settle is whether such a chain is worth proposing for long documents, and the
   answer fixed in advance is **no**: at 40 pages the finer rate loses by 13.6 / 10.9 points to a plain page
   shrunk to the same token cost (section 7). The funding decision was the owner's, and it is **no** (section 8).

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
read coarsely by about 8 points (section 4.3). So the bottleneck is the decoder, not the slot content. The
honest version of a low-rate chain was therefore never "read more slots at inference" but "train the decoder to
read many slots" — and section 7 now says that even that is not worth funding for long documents: at 40 pages
the finer rate loses to plain image shrinking at the same token cost. It was an open route; the equal-token check
closed it. (A sibling campaign measured this month, in the same direction, that better page rebuilding does not
automatically become better answers.)

**And if such a chain is ever trained, train it at 4 tokens per slot, not finer.** Going from 4 to 2 adds
78 000 slots over those 360 pages and recovers no more of the page (−0.4 points [−2.5, +1.6]), while costing
accuracy on every long-document read. Four tokens per slot is where this compressor's page content runs out.

**What the equal-token check adds (section 7), and it is the sentence that matters.** The question behind the rate
knob is whether extra tokens are better spent on more slots or on a less shrunken image. Measured: at 10 pages the
whole gain of 4 tokens per slot is exactly what the plain decoder gets from a page shrunk to the same token count
(+0.4 / +0.9 points, interval across zero), and **at 40 pages the finer rate loses to plain shrinking by 13.6 / 10.9
points** (interval wholly below zero, p < .001, n 1,407). Compression still earns its keep at the rate the models were
trained at, at every length (+23.4 / +23.0 points at 4 pages, +15.3 / +17.1 at 10, +9.2 / +11.7 at 40) and at 4 pages
at twice the slots (+6.6 / +6.1). So the compressor is worth its training — at the rate it was trained at. Asking it
for more slots is not.

**The caution that has not moved.** None of these reads comes near the owner's "good enough" bar of within
2 points of the uncompressed decoder. The best of them is 12.7 points below it, and at 40 pages the reads are
28.9 / 26.2 points below it at twice the slots and 35.0 / 33.5 below it at four times.

## 7. The equal-token raw-page check: the veto FIRED

Everything this campaign can measure about the *rate knob* is measured. Before a chain **trained** at 4 tokens per
slot could be proposed, the law ran one hostile check (arm E, owner-accepted 2026-12-16 17:48): **instead of
compressing a page into slots, just shrink the page image until it costs the same number of tokens, and let the plain
uncompressed decoder read it.** If plain shrinking matches compression, the compressor is not earning the tokens.

| pixel budget per page | visual tokens per page (measured) | the equal-token twin of | role |
|---|---|---|---|
| 125,952 px | 111.8 (40 and 10 pages) · 109.7 (4 pages) | a page's slots at the **trained** rate (8 tokens per slot, ≈ 123 slots) | the calibration row the law requires FIRST |
| 251,904 px | 227.3 (40 and 10 pages) · 228.7 (4 pages) | a page's slots at **4 tokens per slot** (≈ 246 slots) | the row that can veto |

Measured tokens per page come out slightly **under** the slot counts they stand in for (111.8 against 123, 227.3
against 246), so every row below is conservative **in favour of** compression.

**Result, complete** (judge = Qwen3-8B rubric accuracy in [0, 1], 1 point = .01; answers capped at 512 tokens; both
sides answer the same questions and are paired per question by `scripts/paired_judge.py`; Δ is **compressed minus
raw**, so positive = compression wins; two seeds of the same finetune recipe):

| document length (pages) | tokens per page, both sides | compression (tokens per slot) | compressed read, judge accuracy ↑ (seed 42 / seed 43) | raw shrunken page, plain decoder, judge accuracy ↑ | Δ compressed − raw (points, 95 % CI) seed 42 | Δ seed 43 | McNemar compressed-only / raw-only (p) | n pairs | job |
|---|---|---|---|---|---|---|---|---|---|
| 4 (house) | ≈ 110 | 8 = trained | **.650 / .646** | .4160 | **+23.4 [+20.9, +26.0]** | **+23.0 [+20.3, +25.6]** | 424/73 · 427/82, p < .001 | 1,500 | 200120 |
| 10 | 111.8 | 8 = trained | **.505 / .523** | .3525 | **+15.3 [+12.2, +18.1]** | **+17.1 [+14.2, +20.0]** | 334/119 · 346/106, p < .001 | 1,407 | 199851 |
| 40 | 111.8 | 8 = trained | **.419 / .444** | .3269 | **+9.2 [+6.5, +11.9]** | **+11.7 [+8.9, +14.5]** | 276/146 · 302/137, p < .001 | 1,407 | 200117 |
| 4 (house) | ≈ 229 | 4 | **.687 / .682** | .6207 | **+6.6 [+4.2, +9.1]** | **+6.1 [+3.8, +8.6]** | 232/133 · 216/124, p < .001 | 1,500 | 200120 |
| 10 | 227.3 | 4 | .539 / .545 | .5359 | **+0.4 [−2.5, +3.1]** (tie) | **+0.9 [−1.9, +3.7]** (tie) | 204/199 p = .84 · 200/187 p = .54 | 1,407 | 199851 |
| 40 | 227.3 | 4 | .370 / .397 | .5060 | **−13.6 [−16.7, −10.7]** | **−10.9 [−13.8, −8.0]** | 147/339 · 167/320, p < .001 | 1,407 | 200118 |

The two 4-page raw rows no longer carry the 2026-10-20 caveat: job 200120 re-read both budgets in this campaign's own
regime (512-token answer cap, lower pixel bound 65,536). As predicted, the old files were slightly handicapped — the
raw score rises from .4033 to .4160 and from .6067 to .6207 — so the house margin at 4 tokens per slot is **+6.6 /
+6.1 points, not +8.0**. Same sign, same reading, no asterisk.

**How the table is read, fixed by the law before any cell ran** (`CAMPAIGN.md`, "Fixed reading of arms E, M and T"):

- **Calibration first.** If the raw page at the trained-rate budget already beat today's compressed read, arm E would
  say nothing about the rate and veto nothing (the two sides differ — plain backbone vs finetuned chain). It does not,
  at any length: compression wins that row by **+23.4 / +23.0** points at 4 pages, **+15.3 / +17.1** at 10 and
  **+9.2 / +11.7** at 40. **The veto branch is live at all three lengths.**
- **Then the veto.** If the compressed read at 4 tokens per slot does **not** beat the raw page at the same tokens on
  **10 AND 40 pages**, a model trained at that rate is not worth proposing, whatever sections 4 and 5 gained. At
  10 pages it does not beat it (a tie at both seeds); at 40 pages it **loses by 13.6 / 10.9 points**, every interval
  wholly below zero, p < .001. **The veto has fired.**

**One operating point the table makes visible** (reported, decides no gate — it is **not** an equal-token comparison:
the raw side gets 2.0× the tokens of a rate-8 slot budget). At 40 pages, 227 tokens per page of shrunken raw image
scores .5060, against .419 / .444 for the finetuned chain at its trained rate: **+8.7 [+5.8, +11.6]** and
**+6.2 [+3.3, +9.2]** points for the raw page, McNemar 288/166 and 274/187, p < .001, n 1,407. For a 40-page document
today, spending about 9,100 prompt tokens on shrunken page images beats spending about 4,900 on slots — and also
beats spending 9,800 on twice as many slots. Compression's win at 40 pages is a win **per token**, not a win in
absolute accuracy at a comparable prompt size.

**Health of the four arm-E cells** (job 200344, CPU): 1,407/1,407 and 1,500/1,500 rows judged, `judge_unparseable` 0
everywhere, answers at the 512-token cap 3.27 % and 1.99 % at 40 pages, 0.40 % and 0.20 % on house documents — all
under the law's 5 % bar and within 0.5 points of the compressed twins (3.27 % / 1.85 % at 4 tokens per slot), so no
row of this table is an output-truncation artefact. Longest decoder prompt 10,077 tokens. All three evaluation jobs
COMPLETED exit 0 on the first attempt with the campaign's pinned code (`eval_mm_4b.sh` b46cb720,
`scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007,
`pisco/mm_collator.py` 5a8bb256, `scripts/paired_judge.py` b1b5135d).

**Not run, with the reason.** The third budget the arm lists (501,760 px ≈ 490 tokens per page, the twin of 2 tokens
per slot) was dropped: reading at 2 tokens per slot already loses 11.1 / 12.1 points to the trained rate at 40 pages
and is flat at 10, so its equal-token row cannot change any decision. It saves about 2.5 GPU-hours.

## 8. The decision, taken by the owner on 2026-12-17: close

> **Was a chain *trained* at 4 tokens per slot worth about 60 GPU-hours?** **No — not now.** The owner answered the
> campaign's question with **option A: close on these tables.** No training round is funded at a lower compression
> rate, the retrieval arm below is **not** run, and the 6.7 GPU-hours still unspent go back.

The campaign trains nothing, by law; it reported, and its own recommendation was the same no, for long documents,
because of the pre-registered veto in section 7 — a reading fixed before the first cell, not a judgement made after
seeing the numbers.

**What argued against funding it**
- At 40 pages, 4 tokens per slot loses **13.6 / 10.9 points** to a plain shrunken page at the same token cost, and
  loses **5.0 / 4.7 points** to the model's own trained rate.
- At 10 pages the gain over the trained rate (+3.4 / +2.2) is **exactly** what shrinking the image less buys for free
  (+0.4 / +0.9 against the raw page, interval across zero).
- No read in this campaign comes near the owner's "good enough" bar of within 2 points of the uncompressed decoder:
  the best 40-page read is 21.5 points below it, the rate-4 read 26.2-28.9 points below.

**What argued for it, and is kept as a finding**
- The slots do hold more of the page at 4 tokens per slot (+4.1 points of page word recall, n 360, interval above
  zero), so the loss at 40 pages is a decoder that was never trained to read 9,600 slots, not empty slots. Scope:
  that measurement is on the stage-2 model and on single pages, never on the finetunes and never at 40 pages.
- On short documents the free inference-time version already gains **+3.7 / +3.6 points** (4 pages) at both seeds,
  and still beats the equal-token raw page there by +6.6 / +6.1.

**What carries forward** (hand-off `ac979a` to the pisco chats, for `docs/training_plan.md`)
1. Compression earns its keep **at the rate it was trained at**: +23.4 / +23.0, +15.3 / +17.1 and +9.2 / +11.7 points
   over an equal-token shrunken page at 4, 10 and 40 pages. Asking it for more slots is what does not pay.
2. If a low-rate chain is ever trained: **4 tokens per slot, never 2** (going to 2 adds 78,000 slots over 360 pages
   and recovers no more of the page, −0.4 points [−2.5, +1.6]), and **the decoder is the part that must change**.
3. Reading an existing checkpoint at 4 tokens per slot is a free gain on **short** documents (+3.7 / +3.6) and a loss
   on long ones — it is an inference-time switch, not a default.

**Not run, and why.** Arm T (retrieval: ColQwen2 ranks a question's own pages, keep the top 4 or top 8 and read them
as slots at the trained rate, nothing raw) was prepared and costed at ≈ 6.7 GPU-hours — the whole remainder. The law
required an owner checkpoint before its first cell, because it sits close to the standing "no picked-page tricks"
rule of 2026-11-18. The owner chose A, so the checkpoint was never passed and no cell of arm T ran. The tool trial
(job 198682) that proved the ranking path works is on disk if the arm is ever revived. Arm C (two missing control
reads) and the 20-page / position-step variants did not fit the budget and were closed unrun.
