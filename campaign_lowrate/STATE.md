# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 5 — 2026-12-16 00:45, woken by the verifier's ALERT, not by a job. **Nothing was launched** (the three GPU
cells allowed at once are already running). The wake's whole work was the correction the verifier asked for:
three claims the previous wake wrote are now either measured properly or withdrawn, and the health number that
was missing is in. The science is unchanged: reading today's models with TWICE the slots, at inference only,
beats their trained rate on 4-page and 10-page documents. The 40-page rows the owner's question turns on are
still running, so **no gate is decided**.

## Corrections made this wake (the ALERT's three items, each against the files)
1. **"Four times the slots is 1.5 pt below twice the slots on 10 pages" was wrong, and was not a test.** It
   subtracted two differences. Measured properly — the two rate files PAIRED against each other, same model
   (seed 42), same questions, `scripts/paired_judge.py` — rate 2 − rate 4 is **−4.1 pt [−6.0, −2.1]**, McNemar
   63 / 120 discordant, p < .001 on 10-page documents (n 1,407 pairs) and **−0.3 pt [−1.9, +1.4]**, p = .76 on
   house documents (n 1,500 pairs). Twice the slots is the better low rate, and on long documents the difference
   is real, not a tie.
2. **"The gain shrinks with length" is WITHDRAWN.** 4-page house documents are a different question set from
   the 10-page documents, so their two Δ cannot be differenced; their intervals overlap ([+1.7, +5.5] against
   [+1.5, +5.5] at seed 42). The law already forbade that reading (G2); the previous wake wrote it anyway. **No
   length trend is measured in this campaign, in either direction**, until the 40-page rows pair against the
   10-page rows on the same 1,407 questions.
3. **The dead-end citation in the law was wrong and is corrected (the close itself is unchanged).** Job 172296
   (.466 vs .488 judge, 500 questions, EXPERIMENTS.md:190, 194) is the chain **TRAINED** at rate 2 — not a rate
   changed at inference. The only inference-time rate change on record went the COARSER way (rate 16 read on a
   rate-8 model, −.070 judge; the slot-dropping curve, EXPERIMENTS.md:478-479). So the finer direction at
   inference was never measured on house documents: this campaign's +3.3 to +3.7 pt there **fills a gap in the
   record, it does not contradict a measured loss**. Campaign spread's dead end stays closed, no house-document
   arm is opened, and `CAMPAIGN.md` now says exactly this (prediction block and hard rule 7).
4. Also fixed: the headline no longer says "+3.5 pt at both seeds" as if one number held everywhere. Each seed
   is written with its own interval and whether it clears the owner's +3-pt bar (below).

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ paired per question against the SAME model read at its trained rate of 8 tokens per slot;
judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval + exact McNemar)
- **Twice the slots (4 tokens per slot) is a gain on 4-page house documents at both seeds**: **.687 vs .650 =
  +3.7 pt [+1.7, +5.5]**, 133 / 78, p < .001 (seed 42, job 199323) and **.682 vs .646 = +3.6 pt [+1.9, +5.5]**,
  122 / 68, p < .001 (seed 43, job 199324), n 1,500 pairs each. Both clear the owner's +3-pt bar.
- **Twice the slots on 10-page documents: a gain at seed 42, PROMISING at seed 43** — **.539 vs .505 = +3.4 pt
  [+1.5, +5.5]**, 126 / 78, p = .001 (seed 42) and **.545 vs .523 = +2.2 pt [+0.3, +4.1]**, 114 / 83, p = .032
  (seed 43, paired with the post-merge twin `ctl_P_s43_m2`), n 1,407 pairs each. Seed 43 misses the bar by
  0.8 pt, which the law calls PROMISING, not a fail — so **G1 is not yet a GAIN at 10 pages**, and nothing is
  decided until the 40-page rows land.
- **Four times the slots (2 tokens per slot) is not better, and on long documents it is worse** (arm B, seed 42,
  job 199325, COMPLETED 0:0). Against the trained rate: house **.683 vs .650 = +3.3 pt [+1.4, +5.3]**, p = .001;
  10 pages **.499 vs .505 = −0.6 pt [−2.6, +1.4]**, p = .58. Against twice the slots, paired on the same
  questions: **−0.3 pt** p = .76 on house documents, **−4.1 pt [−6.0, −2.1]** p < .001 on 10 pages.
- **The price of the extra slots is small.** Model time per question (compress + decode, judging excluded):
  house documents 0.79 s at the trained rate → 0.85 s at rate 4 (×1.08) → 0.92 s at rate 2 (×1.16); 10 pages
  2.40 → 2.64 (×1.10) → 3.21 (×1.34). The owner's bar was "no worse than 3×".
- **Where the house gain comes from** (judge accuracy per source, 500 questions each, rate 4 vs trained rate,
  seed 42 / seed 43, job 199566): InfographicVQA .548 / .552 vs .522 / .502; MP-DocVQA .780 / .774 vs
  .710 / .696; SlideVQA .732 / .720 vs .718 / .740. Dense printed pages move; slides do not.
- **It is still far from "good enough".** Against the uncompressed decoder on the SAME questions: rate 4 is
  **−13.7 pt [−15.9, −11.5]** on house documents (n 1,500) and **−13.3 pt [−16.2, −10.4]** on 10 pages
  (n 1,407); rate 2 on 10 pages is −17.3 pt. Twice the slots closes about a quarter of the gap the trained rate
  leaves (−17.4 → −13.7 house; −16.7 → −13.3 at 10 pages). The owner's bar is 2 pt.
- **Health passed on every finished row, and the last missing bar is now measured** (job 199566, CPU, ten files
  through `scripts/longdoc/cell_health.py`): answers at the 512-token cap **0.13 % / 0.07 %** on house documents
  at rate 4 / rate 2 and **1.28 % / 2.06 %** on 10 pages at rate 4 / rate 2, against 0.00 % / 1.14 % at the
  trained rate — all far under the law's 5 % bar. Slots per question vs the trained-rate twin ×1.9927 / ×1.9954
  at rate 4 and ×3.9834 / ×3.9871 at rate 2 (bars 2.00 ± .02, 3.99 ± .02); 1,500 of 1,500 and 1,407 of 1,407
  rows judged in every file; `judge_unparseable` 0 in all six; **zero** `exceeds --decoder_max_length` in all
  three job logs; longest decoder prompt 1,060 of 2,048 / 2,023 of 3,072 / 2,786 of 3,328 / 5,196 of 6,144.
- **The campaign's own prediction is half wrong, marked, and kept** (law, "the wake owns the science"): it said
  rate 4 would gain on 40 pages and "little or nothing" on 4-page house documents. House documents gained
  clearly (+3.7 / +3.6, n 1,500). Its second clause (Δ_len_rate positive) is neither confirmed nor refuted —
  that needs the 40-page rows.

**Carried from earlier wakes, unchanged** (full evidence in `docs/lowrate_inference.md` sections 1–3)
- Arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`): the rate knob reaches the model at every
  length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789 against bars 2.00 ± .02 and 3.99 ± .02,
  n 20 per cell), nothing over the decoder limit, affordable. provisional: "157,440 positions at the worst cell
  vs a 262,144 limit" is the trial's own maximum prompt-token count, read from the 40-page rate-2 trial row.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts, on BOTH long sets, so every seed-42 long-set cell pairs with
  the recorded file. provisional: arm S covered the two long sets only; the house set was not re-checked, and
  both arm-A jobs pair their house rows against that same pre-merge reference.
- Both known-positive controls the gates need PASS on recorded files: the length contrast recovers campaign
  longdoc's arm-U dilution at +2.84 / +3.34 pt and gives exactly +0.0000 for a file paired with itself; the
  uncompressed decoder beats the trained-rate control by +16.7 / +24.0 / +17.4 pt at seed 42.
- provisional: seed 43's trained-rate twin is the POST-merge `expQ/longread/ctl_P_s43_m2/eval/` (10 pages .5231,
  40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442). Provisional because those numbers live
  in campaign longread's files; this campaign's grid does not re-derive them. It is the conservative choice (it
  makes the measured seed-43 gain smaller: +2.2 instead of ≈ +3.1 at 10 pages).

**Open, and running** — three GPU cells (the cap), nothing queued
- **199323 — arm A, rate 4, seed 42, set 3 of 3 (40 pages).** 520 of 1,407 questions at 9.2 s each; ≈ 2.3 h of
  generation left plus ~20 min judging. Three benign gpu-be preemptions, each resumed from the per-set markers.
  Carries gates G1 and G2.
- **199324 — arm A, rate 4, seed 43, set 3 of 3 (40 pages).** 380 of 1,407 at 8.8 s; ≈ 2.5 h left plus judging.
- **199563 — arm B, rate 2, seed 43.** House set 1,080 of 1,500 at 1.1 s; ≈ 8 min left, then its judge pass,
  then the 10-page set (≈ 1.3 h). Completes both seeds for rate 2 on the two shorter sets.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | RUNNING | 1:20 (attempt 4) | set 3/3, 520 of 1,407 | ≈ 2.3 h | house + 10 pages read |
| 199324 | A (rate 4, s43) | RUNNING | 0:56 (attempt 3) | set 3/3, 380 of 1,407 | ≈ 2.5 h | house + 10 pages read |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32 (+32 min attempt 1) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | RUNNING | 0:20 | set 1/2, 1,080 of 1,500 | ≈ 1.5 h | cell 9 of 36 |
| 199566 | H (health, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar, now measured |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:30 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings firstshot (199247, 199248) and qmem (199517), to the
  expmon daemon (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on 100 recorded questions | **DONE — PASSED 100/100** | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | house + 10 pages read at both seeds; 40 pages running | G1 and G2 when 199323 / 199324 finish set 3 |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | seed 42 house + 10 pages done; seed 43 running | then the two 40-page rate-2 cells, last in the order of spend |
| H health | nothing | **DONE — 199566, all ten files** | one more health cell once the 40-page rows land |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | past the 25 GPU-h line → ONE owner question first |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same owner question |
| C missing control reads (2) | new sets for the fp32 control | not launched | same owner question |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A decides |

## Law amended this wake (corrections only; no rule relaxed, no cap raised, no arm opened)
- The marked prediction now says what is measured: the house-document half is wrong; the length half has **no
  measured sign** until the 40-page rows pair with the 10-page rows. The rate-2-vs-rate-4 clause now carries the
  paired numbers instead of a subtraction.
- Hard rule 7's first dead end keeps its close and loses its wrong citation: job 172296 backs the TRAINED rate-2
  half only; the inference-time half rests on the coarser-direction reads (EXPERIMENTS.md:478-479).
- `known_issues.md`: four new rows — a job id quoted from another campaign's prose dead-end list; "at both
  seeds" written over a seed that misses the bar; two rates compared by subtracting their Δ instead of pairing
  them; different question sets lined up as a length trend.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **0 of 3 allowed** — the campaign already has its 3 GPU cells in flight, and no cell of arms A or
  B can start before one of them ends. Cells used: **10 of 36**.
- GPU-hours: **4.2 measured on finished cells** (F 0.72 + S 0.30 + B seed 42 2.1 + the ranking trial 0.04 +
  199566 ≈ 0); the three cells in flight are worth ≈ 11 more by the law's measured rule. The whole rate question
  still fits inside the 25 the owner released, so no owner checkpoint is due before arms E / T / C.
- Capacity: 4 GPUs free in `gpu-be`, 5.2 TB free under the project root (floor 200 GB).
- Every finished cell: exit 0, zero prompts over the decoder limit, zero unparseable judgements, every row
  judged, answers at the cap ≤ 2.06 %. Preemptions on `gpu-be` (199323 ×3, 199324 ×2, 199325 ×1) all resumed
  from the per-set done markers — the benign path in `known_issues.md`, no relaunch and no lost work.
- `expmon display --exp lowrate` refreshed; its results table is still empty because this campaign's numbers
  live in probe lines, not in a results file (standing expmon defect 43db294f, already a +1, not re-filed).
- Gripes this wake: none new. The STATE.md fraction-scraper defect was filed last wake.

## Blockers / needs the owner
- none. The next owner question comes before arms E, T or C (≈ 20 GPU-h, past the 25 released), not before any
  remaining cell of arms A and B.
