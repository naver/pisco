# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 — 2026-12-16 00:05. **The first full-set accuracy reads landed, and they are positive.** Re-reading a
model trained at 8 tokens per slot with TWICE the slots (4 tokens per slot), at inference only with nothing
trained, beats the trained rate on 4-page house documents at both seeds and on 10-page documents at both seeds.
FOUR times the slots (2 tokens per slot) adds nothing beyond that. The owner's question is about 40-page
documents and those rows are still running, so **no gate is decided yet**.

## TL;DR — where this leaves the question (readable as an email)

**Settled this wake** (every number paired per question against the SAME model read at its trained rate;
judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval + exact McNemar)
- **Twice the slots is worth about +3.5 points of judge accuracy, at both seeds, on both lengths read so far.**
  - 4-page house documents, n 1,500 pairs: **.687 vs .650 = +3.7 pt [+1.7, +5.5]**, McNemar 133/78, p < .001
    (seed 42, job 199323) and **.682 vs .646 = +3.6 pt [+1.9, +5.5]**, 122/68, p < .001 (seed 43, job 199324).
  - 10-page documents, n 1,407 pairs: **.539 vs .505 = +3.4 pt [+1.5, +5.5]**, 126/78, p = .001 (seed 42) and
    **.545 vs .523 = +2.2 pt [+0.3, +4.1]**, 114/83, p = .032 (seed 43, paired with the post-merge twin
    `ctl_P_s43_m2`). Seed 43 misses the owner's +3-pt bar by 0.8 pt, which the law calls PROMISING, not a fail.
- **Four times the slots buys nothing more and costs more time** (arm B, seed 42, job 199325, COMPLETED 0:0):
  house documents **.683 vs .650 = +3.3 pt [+1.4, +5.3]**, p = .001 (n 1,500) — the same as rate 4 inside the
  interval; 10-page documents **.499 vs .505 = −0.6 pt [−2.6, +1.4]**, p = .58 (n 1,407) — no effect, and
  1.5 pt below the rate-4 read of the same model and set.
- **The price of the extra slots is small.** Model time per question (compress + decode, judging excluded):
  house documents 0.79 s at the trained rate → 0.85 s at rate 4 (×1.08) → 0.92 s at rate 2 (×1.16); 10 pages
  2.40 s → 2.64 s (×1.10) → 3.21 s (×1.34). The owner's bar was "no worse than 3×".
- **It is still far from "good enough".** Against the uncompressed decoder on the SAME questions (paired):
  rate 4 is **−13.7 pt [−15.9, −11.5]** on house documents (n 1,500) and **−13.3 pt [−16.2, −10.4]** on 10 pages
  (n 1,407); rate 2 on 10 pages is **−17.3 pt**. Twice the slots closes about a quarter of the gap the trained
  rate leaves (−17.4 → −13.7 house, −16.7 → −13.3 at 10 pages). The owner's bar is 2 pt.
- **Health passed on every finished row** (the law's bars, computed from the result files this wake): slots per
  question vs the trained-rate twin **×1.9927 / ×1.9954** at rate 4 and **×3.9834 / ×3.9871** at rate 2 (bars
  2.00 ± .02 and 3.99 ± .02); every row judged (1,500 of 1,500 and 1,407 of 1,407 per file); `judge_unparseable`
  0 in all six files; **zero** `exceeds --decoder_max_length` in all three job logs; longest decoder prompt
  1 060 of 2 048 (house rate 4), 2 023 of 3 072 (house rate 2), 2 786 of 3 328 (10 pages rate 4), 5 196 of 6 144
  (10 pages rate 2). The share of answers at the 512-token cap is the one bar the login node cannot compute
  (it needs the tokenizer): job 199566 measures it on all ten files.
- **The campaign's own prediction is half wrong and is marked, not deleted** (law, "the wake owns the science"):
  it said rate 4 would gain on 40 pages and "little or nothing" on 4-page house documents. House documents gave
  the single clearest gain, and over the two lengths read so far the gain SHRINKS with length (+3.7/+3.6 at
  4 pages, +3.4/+2.2 at 10). The 40-page rows decide whether that continues.
- **A closed dead end is contradicted by today's models, and stays closed here.** Campaign spread closed
  "change the rate at inference on 4-page house documents" as a LOSS (job 172296, .466 vs .488). On the fp32
  rebuild-P finetunes the same manoeuvre GAINS +3.3 to +3.7 pt at both seeds and both low rates. Different
  checkpoints; recorded as an observation and handed to the pisco chats, no new arm here.

**Carried from earlier wakes, unchanged** (full evidence in `docs/lowrate_inference.md` sections 1–3)
- Arm F (feasibility, jobs 198703 / 198725 / 198726): the rate knob reaches the model at every length, nothing
  over the decoder limit, affordable, 157 440 positions at the worst cell vs a 262 144 limit — no cell dropped.
- Arm S (job 198727): today's code reproduces the pre-merge seed-42 reference exactly, 100 of 100 predictions,
  judge verdicts and slot counts on BOTH long sets, so every seed-42 cell pairs with the recorded file. Arm R
  closed unused.
- Both known-positive controls the gates need PASS on recorded files: the length contrast recovers campaign
  longdoc's arm-U dilution at +2.84 / +3.34 pt and gives exactly +0.0000 for a file paired with itself; the
  uncompressed decoder beats the trained-rate control by +16.7 / +24.0 / +17.4 pt at seed 42.
- provisional: seed 43's trained-rate twin is the POST-merge `expQ/longread/ctl_P_s43_m2/eval/` (10 pages .5231,
  40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442). Provisional because the backing numbers
  live in campaign longread's files; this campaign's own grid does not re-derive them. Every seed-43 row above
  uses the post-merge file, which is the conservative choice (it makes the measured gain smaller).

**Open, and running** — three GPU cells (the cap) + one CPU cell
- **199323 — arm A, rate 4, seed 42, set 3 of 3 (40 pages).** 350 of 1,407 questions at ~8.9 s each when read;
  ≈ 2.6 h of generation left plus ~20 min of judging. Three benign gpu-be preemptions so far, each resumed from
  the per-set done markers. Carries gates G1 and G2.
- **199324 — arm A, rate 4, seed 43, set 3 of 3 (40 pages).** 190 of 1,407; ≈ 3.0 h left plus judging.
- **199563 — arm B, rate 2, seed 43** (launched this wake): house documents then 10 pages, the twin of 199325
  with the seed as its only difference. `--time 6:15:00` = 199325's measured 2:05 × 3; `--mem 16G`.
- **199566 — health cell (CPU, `--gres=gpu:0`, new launcher `scripts/lowrate/health.sbatch`).** Runs the shared
  `scripts/longdoc/cell_health.py` over the six landed cells and their four trained-rate twins for the one bar
  the wake cannot compute itself: the share of answers at the 512-token cap. Held until the tick commits
  (`--after-commit`), as the law requires for a job running code written this wake.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | RUNNING | 1:01 (attempt 4) | set 3/3, 350 of 1,407 | ≈ 3 h | house + 10 pages DONE and read |
| 199324 | A (rate 4, s43) | RUNNING | 0:37 (attempt 3) | set 3/3, 190 of 1,407 | ≈ 3.3 h | house + 10 pages DONE and read |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32 (+ 32 min attempt 1) | 2/2 sets | — | MaxRSS 6.0 GB, 1 benign preemption |
| 199563 | B (rate 2, s43) | RUNNING | 0:01 | set 1/2 | ≈ 2 h | launched this wake, cell 9 of 36 |
| 199566 | H (health, CPU) | PENDING (JobHeldUser) | — | — | minutes | released by the tick after it commits |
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
| A rate 4 (2 cells) | 8 → 4 tokens per slot | house + 10 pages READ at both seeds (gains); 40 pages running | G1 and G2 when 199323 / 199324 finish their third set |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | seed 42 house + 10 pages DONE (job 199325); seed 43 running (199563) | then the two 40-page rate-2 cells, last in the order of spend |
| H health (new) | nothing | 199566 pending | the cap share for the six landed rows; a second health cell for the 40-page rows |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | past the 25 GPU-h line → ONE owner question first |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same owner question |
| C missing control reads (2) | new sets for the fp32 control | not launched | same owner question |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A decides |

## Law amended this wake (marking and clarification only; no rule relaxed, no cap raised)
- The pre-registered prediction is marked **WRONG on its first half** with the measured numbers beside it, and
  kept. The second half (rate 2 flat or worse than rate 4) is marked on track.
- The contradiction with campaign spread's closed house-document dead end is written into the law as an
  observation that opens no arm.
- `known_issues.md`: one new row — a campaign point scraped as `407/1` from the thousands separator in
  "(n 1 407 / 1 407 / 1 500)"; closed, replaced by a real point, gripe filed.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **2 of 3 allowed** (199563, 199566). Cells used: **10 of 36**. GPU cells in flight: **3 of 3**.
- GPU-hours spent: **4.2 of 52** — the four finished trials 1.02 + arm B seed 42 2.1 + the ranking trial 0.04;
  the three cells in flight are worth ≈ 11 more. The whole rate question still measures inside the 25 the owner
  released, so no owner checkpoint is due before arms E / T / C.
- Capacity at launch: 15 GPUs free in `gpu-be`, 5.2 TB free under the project root (floor 200 GB).
- Every finished cell: exit 0, zero prompts over the decoder limit, zero unparseable judgements, every row
  judged. Preemptions on `gpu-be` (199323 ×3, 199324 ×2, 199325 ×1) all resumed from the per-set done markers —
  the benign path already in `known_issues.md`, no relaunch and no lost work.
- `expmon display --exp lowrate` now writes 10 run rows (it wrote 0 last wake); the results table is still
  empty because the campaign's numbers live in probe lines, not in a results file — the standing expmon defect
  43db294f, already a +1, not re-filed.
- One gripe filed this wake (defect): the STATE.md fraction scraper that creates campaign points reads a
  thousands separator as a fraction.

## Blockers / needs the owner
- none. The next owner question comes before arms E, T or C (≈ 20 GPU-h, past the 25 released), not before any
  remaining cell of arms A and B.
