# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 — 2026-12-16 05:50. **The first 40-page row landed and it reverses the headline.** Reading a model
trained at 8 tokens per slot with TWICE the slots, at inference only, helps on 4-page and 10-page documents and
**hurts on 40-page documents**: seed 43 reads .3973 against its trained rate's .4442 = **−4.7 pt [−6.8, −2.6]**,
McNemar 79 / 145, p < .001, n 1,407 (job 199324, COMPLETED 0:0). The one within-set length test the law allows
(10 vs 40 pages, the same n 1,407 questions) gives **Δ_len_rate = −6.9 pt [−9.6, −4.2]**, sign p 4.7e−07 — a
measured sign at last, and it is negative. Three cells launched this wake (the submission cap): the two 40-page
rate-2 cells and a second health read. The seed-42 40-page row is still running, so the gate is read at ONE
seed and nothing is closed.

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ paired per question against the SAME model read at its trained rate of 8 tokens per slot;
judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval + exact McNemar;
`scripts/paired_judge.py`, md5 b1b5135d, verified clean in git this wake)

- **Twice the slots LOSES on 40-page documents, at the one seed read so far.** Seed 43: judge **.3973 vs .4442
  = −4.7 pt [−6.8, −2.6]**, McNemar 79 / 145, p < .001, n 1,407 pairs (job 199324, verdict `best`, COMPLETED
  0:0; twin `expQ/longread/ctl_P_s43_m2/eval/…_p40.json`). The interval is wholly below 0, which the law calls a
  LOSS. Seed 42 (job 199323) is still running, so G1 at 40 pages is not closed.
- **The length pattern now has a measured sign, and it is negative** (gate G2, the only length test the law
  allows: 10 pages vs 40 pages, the SAME 1,407 questions, `scripts/longdoc/length_effect.py --strip_bucket`).
  Seed 43 at rate 4: **Δ_len_rate = −6.9 pt [−9.6, −4.2]**, n 1,407, non-zero +116 / −207, sign p 4.7e−07.
  Both controls re-run this wake PASS: campaign longdoc's arm-U dilution recovers at **+3.34 pt** against the
  recorded +3.34 (bar ±0.1, n 1,407) and a file paired with itself gives exactly **+0.0000**, n 1,407.
- **Four times the slots (2 tokens per slot) is worse than twice the slots on long documents at BOTH seeds**,
  paired on the same model and questions: 10 pages **−4.1 pt [−6.0, −2.1]**, 63 / 120, p < .001 (seed 42,
  n 1,407) and **−2.1 pt [−3.9, −0.4]**, 74 / 104, p = .029 (seed 43, n 1,407, job 199563 verdict `best`).
  On 4-page house documents the two seeds disagree in sign (−0.3 pt [−1.9, +1.4] p = .76 at seed 42; +2.1 pt
  [+0.4, +3.8] p = .016 at seed 43, n 1,500 each), so there is no consistent short-document difference.
  **Twice the slots is the better low rate.**
- **Rate 2 against the trained rate, seed 43** (job 199563, COMPLETED 0:0, one attempt): house documents
  **.7033 vs .6460 = +5.7 pt [+3.7, +7.8]**, 162 / 76, p < .001 (n 1,500); 10 pages **.5238 vs .5231 = +0.1 pt
  [−2.1, +2.1]**, 118 / 117, p = 1.0 (n 1,407) — flat, as at seed 42.
- **Twice the slots gains on the two shorter sets, carried unchanged.** House documents +3.7 pt [+1.7, +5.5]
  (seed 42) and +3.6 pt [+1.9, +5.5] (seed 43), n 1,500 each — both clear the owner's +3-pt bar. 10 pages
  +3.4 pt [+1.5, +5.5] (seed 42, clears the bar) and +2.2 pt [+0.3, +4.1] (seed 43, 0.8 pt under it =
  PROMISING by the law, never a pass and never a fail), n 1,407 each.
- **Where the short-document gain lives** (seed 43, rate 4 vs trained rate, paired, 500 questions per source):
  MP-DocVQA +7.8 pt [+4.6, +11.2] p < .001, InfographicVQA +5.0 pt [+2.0, +8.2] p = .004, SlideVQA −2.0 pt
  [−4.6, +0.8] p = .18. Dense printed pages move; slides do not.
- **The 40-page loss is not a truncation artefact.** Health round 2 (job 199744, CPU, 0:02, exit 0): answers at
  the 512-token cap **1.85 %** at rate 4 on 40 pages against **2.49 %** at the trained rate — the lower rate
  truncates LESS, and both are far under the law's 5 % bar. Also 0.00 % (seed 43 rate 2, house) and 1.42 %
  (seed 43 rate 2, 10 pages).
- **Health passes on every landed row.** Slots per question vs the trained-rate twin ×1.9953 / ×1.9954 at
  rate 4 and ×3.9834 / ×3.9871 at rate 2 (law bars 2.00 ± .02, 3.99 ± .02); 1,407 / 1,407 and 1,500 / 1,500
  rows judged in every file; `judge_unparseable` 0 everywhere; **zero** `exceeds --decoder_max_length` in both
  new job logs; longest decoder prompt 10,196 of DML 11,264 (40 pages, rate 4), 2,023 of 3,072 and 5,196 of
  6,144 (seed 43, rate 2).
- **The price of the extra slots stays small, even at 40 pages.** Model time per question (compress + decode,
  judging excluded): 40 pages 6.06 s at the trained rate → **6.30 s at rate 4 (×1.04)**; 10 pages 2.27 → 2.50
  (×1.10) → 2.90 (×1.28); house documents 0.80 → 0.82 (×1.02) → 0.91 (×1.14). The owner's bar was "no worse
  than 3×".
- **Still far from "good enough".** Against the uncompressed decoder on the SAME questions: at 40 pages the gap
  is −21.5 pt at the trained rate and **−26.2 pt [−29.1, −23.2]** at rate 4 — more slots move AWAY from the
  owner's 2-pt bar there. On the shorter sets rate 4 closes about a quarter of the gap (house −17.4 → −13.7;
  10 pages −16.7 → −13.3) and still leaves 12.7–14.2 pt. Known-positive for the pairing on the 40-page set:
  the uncompressed decoder beats the trained-rate control by **+21.5 pt [+18.6, +24.6]**, past the ≥ +10 pt the
  law requires.
- **The campaign's pre-registered prediction is now wrong on both halves of its first clause, marked and kept**
  (law, "the wake owns the science"). It predicted a gain at 40 pages and Δ_len_rate POSITIVE; both measured the
  other way at seed 43. Its second clause ("rate 2 flat or worse than rate 4 everywhere") holds on long
  documents at both seeds and fails on house documents at seed 43.

**Carried from earlier wakes, unchanged**
- Arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`): the rate knob reaches the model at every
  length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789 against bars 2.00 ± .02 and 3.99 ± .02,
  n 20 per cell), nothing over the decoder limit, affordable. provisional: "157,440 positions at the worst cell
  vs a 262,144 limit" is the trial's own maximum prompt-token count, read from the 40-page rate-2 trial row —
  and it is now confirmed independently from the finished rate-4 40-page file (max 19,680 slots × stride 8).
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts, on BOTH long sets, so every seed-42 long-set cell pairs with
  the recorded file. provisional: arm S covered the two long sets only; the house set was not re-checked, and
  both arm-A jobs pair their house rows against that same pre-merge reference.
- provisional: seed 43's trained-rate twin is the POST-merge `expQ/longread/ctl_P_s43_m2/eval/` (10 pages .5231,
  40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442). Provisional because the pre-merge
  numbers live in campaign longread's files; the post-merge twin's own .4442 / .5231 / .6460 were re-derived
  from its JSONs this wake by two independent programs (`paired_judge.py` and `cell_health.py`, job 199744).

**Open, and running** — three GPU cells (the cap), one of them in the queue twice over
- **199323 — arm A, rate 4, seed 42, set 3 of 3 (40 pages).** RUNNING on homer-020, attempt 6 (restart 5),
  550 of 1,407 questions at 9.1 s each ⇒ ≈ 2.2 h of generation left plus ~20 min judging. Five preemptions so
  far; each throws away the attempt's work on this set (the done markers are per SET). Carries G1 and G2 at
  seed 42.
- **199742 — arm B, rate 2, seed 42, 40 pages.** PENDING (Resources), launched this wake. DML 21,504.
- **199743 — arm B, rate 2, seed 43, 40 pages.** PENDING (Priority), launched this wake. DML 21,504.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | RUNNING | 1:26 (attempt 6) | set 3/3, 550 of 1,407 | ≈ 2.4 h | 9.95 GPU-h burned, 5 preemptions |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (+5:10 over 3 earlier attempts) | 3/3 sets | — | the 40-page LOSS, −4.7 pt |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32:48 (+1:57:22) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | COMPLETED 0:0, `best` | 1:58:01 | 2/2 sets | — | one attempt, no preemption |
| 199566 | H (health round 1, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar |
| 199742 | B (rate 2, s42, 40 pages) | PENDING (Resources) | — | 0/1 set | ≈ 4 h once it starts | cell 11 of 36 |
| 199743 | B (rate 2, s43, 40 pages) | PENDING (Priority) | — | 0/1 set | ≈ 4 h once it starts | cell 12 of 36 |
| 199744 | H (health round 2, CPU) | COMPLETED 0:0, `best` | 0:02 | 4/4 files | — | cap share 1.85 % at 40 pages |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings firstshot (199247, 199248) and qmem (199517), to the
  expmon daemon (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on 100 recorded questions | **DONE — PASSED 100/100** | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | seed 43 complete (3/3 sets, 40-page LOSS); seed 42 on its last set | G1 and G2 at seed 42 when 199323 lands |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | both seeds done on house + 10 pages; both 40-page cells queued | G1 at 40 pages when 199742 / 199743 land |
| H health | nothing | **DONE for every landed row** (199566, 199744) | one more read once the three 40-page rows land |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | past the released 25 GPU-h → ONE owner question first, now with the preemption-tax number |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same owner question |
| C missing control reads (2) | new sets for the fp32 control | not launched | same owner question |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A and B decide |

## Law amended this wake (corrections and one clarification; no rule relaxed, no cap raised, no arm opened)
- The pre-registered prediction is marked WRONG on both halves of its first clause, with the measured numbers
  and job ids, and its second clause is marked HALF WRONG. Nothing deleted.
- "Budget and caps": the `(owner)` marker on the last cell of the order-of-spend line is annotated STALE — the
  law's own recomputed owner-checkpoint line (2026-12-15) says in its own words that no checkpoint is due for
  that cell and puts the checkpoint before arms E / T / C. Both 40-page rate-2 cells were launched under that
  by-name authorisation.
- "Budget and caps": a new paragraph records the **gpu-be preemption tax** measured this wake (below) and says
  the owner question already scheduled before arms E / T / C must carry it and offer a cheaper subset.
- `known_issues.md`: three new rows — the brief's "new result files" blind spot; the preemption tax and how to
  measure real spend; the stale `(owner)` marker.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **3 of 3 allowed** (199742, 199743, 199744). Cells used: **13 of 36**. GPU cells in flight:
  **3 of 3 allowed** (199323 running, 199742 / 199743 pending).
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates`, 1 A100 per cell): finished cells **15.5**
  (F 0.72, S 0.67, A seed 43 8.56, B seed 42 3.50, B seed 43 1.99, rank trial 0.04, health ≈ 0) plus **9.95
  already burned by the still-running 199323** = **25.4 consumed**, against the law's 22.6 projection for the
  same work and a 52 GPU-h ceiling. The gap is preemption: `eval_mm_4b.sh`'s done markers are per SET, so a
  preempted 40-page set is redone from zero. No rule is breached (all four B cells are authorised by name and
  52 is the binding cap), but arms E / T / C (≈ 20 h) no longer fit — that goes into the owner question.
- Capacity at the launch: 13 GPUs free in `gpu-be`, 5.1 TB free under the project root (floor 200 GB).
- Pinned code md5s verified BY HAND this wake, all six, with `git status --porcelain` clean on each:
  `paired_judge.py` b1b5135d, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `eval_mm_4b.sh`
  b46cb720, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256. `scripts/lowrate/` clean (committed).
  **No code was written or changed this wake**, so no cell is owed `--after-commit`.
- Every finished cell: exit 0, zero prompts over the decoder limit, zero unparseable judgements, every row
  judged, answers at the cap ≤ 2.49 %.
- `expmon display --exp lowrate` refreshed (13 runs). Its results table is still empty because this campaign's
  numbers live in probe lines, not in a results file (standing expmon defect 43db294f, already a +1).
- Gripes this wake: **one new (gap)** — the brief's "new result files of THIS campaign" printed `(none)` while
  four of this campaign's own result files had just landed, because they live under `expQ/lowrate/m_s4X/eval/`
  and not under `expQ/<jobid>/`.
- Campaign point updated: `rate-reads-landed` 6/12 → **9/12** full-set rate reads.

## The ALERT that woke this wake
The watchdog's ALERT of 2026-12-16 00:34 quotes the verifier pass of 2026-12-15 23:48 ("1 claim not backed").
The LATER verifier pass, `VERIFY.md` of 2026-12-16 00:18, reads **16 claims: 9 supported, 7 provisional, 0
unsupported**, and wake 5 (00:45) already rewrote or withdrew the three it named. This wake re-derived the
provisional accuracy rows from the files with two independent programs (`paired_judge.py` and job 199744's
`cell_health.py`) and promoted them, so every number in the Settled block above now carries its own CI,
McNemar counts and n from a run made this wake. The two claims that genuinely cannot be re-derived here stay
prefixed `provisional:` (arm S's house-set coverage; the pre-merge seed-43 figures that live in campaign
longread's files). Nothing is left for the owner to clear.

## Blockers / needs the owner
- none yet. The next owner question comes before arms E, T or C and must now carry two things: the three
  readings of the rate result, and the fact that the preemption tax leaves no room for the ≈ 20 GPU-h those
  arms were priced at. It is NOT due while arms A and B still have cells running.
