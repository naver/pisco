# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 — 2026-12-16 07:18. **Both 40-page rate-2 cells died in seconds on a launch typo and are relaunched;
no science changed.** Jobs 199742 / 199743 were submitted with the set as a bare name
(`longdoc_pages_1500_p40`) instead of the absolute path, so `datasets.load_from_disk` raised
`FileNotFoundError` at `scripts/eval_mm_docqa.py:665` before a single question ran — **zero GPU-hours burned**,
no code fault, no node fault. Relaunched this wake as **199776** (seed 42) and **199777** (seed 43) with the
path corrected and every other argument identical. Two of the verifier's provisional flags were then settled
from finished files at **0 GPU-h** (below). The seed-42 40-page rate-4 row (199323) is at 1,100 of 1,407
questions; until it lands, G1 and G2 at 40 pages are read at one seed and nothing is closed.

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ paired per question against the SAME model read at its trained rate of 8 tokens per slot;
judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval + exact McNemar;
`scripts/paired_judge.py`, md5 b1b5135d, verified clean in git this wake)

- **Twice the slots LOSES on 40-page documents, at the one seed read so far.** Seed 43: judge **.3973 vs .4442
  = −4.7 pt [−6.8, −2.6]**, McNemar 79 / 145, p < .001, n 1,407 pairs (job 199324, verdict `best`, COMPLETED
  0:0; twin `expQ/longread/ctl_P_s43_m2/eval/…_p40.json`). The interval is wholly below 0, which the law calls a
  LOSS. Seed 42 (job 199323) is still running, so G1 at 40 pages is not closed.
- **provisional: the length pattern has a measured sign and it is negative** (gate G2, the only length test the
  law allows: 10 pages vs 40 pages, the SAME 1,407 questions, `scripts/longdoc/length_effect.py --strip_bucket`).
  Seed 43 at rate 4: **Δ_len_rate = −6.9 pt [−9.6, −4.2]**, n 1,407, non-zero +116 / −207, sign p 4.7e−07.
  Both controls PASS: campaign longdoc's arm-U dilution recovers at **+3.34 pt** against the recorded +3.34
  (bar ±0.1, n 1,407) and a file paired with itself gives exactly **+0.0000**, n 1,407. **Provisional because it
  is ONE seed with no repeat** — the seed-42 half is job 199323, still running. A one-seed G2 reading closes
  nothing.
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
- **Where the short-document gain lives — now read at BOTH seeds** (rate 4 vs trained rate, paired,
  500 questions per source, `paired_judge.py`'s own per-source split, run this wake on the finished files):

  | source (4-page house documents) | seed 42: judge Δ (pt) vs trained rate, 95 % CI, p | seed 43: judge Δ (pt) vs trained rate, 95 % CI, p |
  |---|---|---|
  | MP-DocVQA (dense printed pages), n 500 | **+7.0 [+3.4, +10.6]** p < .001 | **+7.8 [+4.6, +11.2]** p < .001 |
  | InfographicVQA, n 500 | +2.6 [−0.6, +5.8] p = .165 | **+5.0 [+2.0, +8.2]** p = .004 |
  | SlideVQA (slides), n 500 | +1.4 [−1.4, +4.2] p = .392 | −2.0 [−4.6, +0.8] p = .184 |

  **Only MP-DocVQA replicates**: ≈ +7 pt with the CI above 0 at both seeds. **Slides never move** — the CI
  spans 0 at both seeds and the two signs disagree. Infographics are mixed (one seed clears, one does not).
  This REPLACES the earlier one-seed line "dense printed pages move; slides do not", which the verifier rightly
  flagged: its "SlideVQA −2.0" was seed 43 only, and seed 42 reads +1.4.
- **The seed-42 house rows are safe against either reference, and arm S now covers the house set too.** The
  pre-merge `ctl_P_s42/eval/` and post-merge `ctl_P_s42_m2/eval/` house reads are **identical answer for
  answer**: +0.000 pt [+0.000, +0.000], 0 A-only, 0 B-only, n 1,500, in every source — and the same holds at
  seed 43 (`ctl_P_s43` vs `ctl_P_s43_m2`, n 1,500, all zeros). So pairing a house row against the pre-merge
  file gives exactly the number the post-merge file gives. This **closes** the caveat carried since arm S, which
  had tested only the two long sets (0 GPU-h, two `paired_judge.py` runs on recorded files).
- **The 40-page loss is not a truncation artefact.** Health round 2 (job 199744, CPU, 0:02, exit 0): answers at
  the 512-token cap **1.85 %** at rate 4 on 40 pages against **2.49 %** at the trained rate — the lower rate
  truncates LESS, and both are far under the law's 5 % bar. Also 0.00 % (seed 43 rate 2, house) and 1.42 %
  (seed 43 rate 2, 10 pages). This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slots per question vs the trained-rate twin ×1.9953 / ×1.9954 at
  rate 4 and ×3.9834 / ×3.9871 at rate 2 (law bars 2.00 ± .02, 3.99 ± .02); 1,407 / 1,407 and 1,500 / 1,500
  rows judged in every file; `judge_unparseable` 0 everywhere; **zero** `exceeds --decoder_max_length` in every
  job log; longest decoder prompt 10,196 of DML 11,264 (40 pages, rate 4), 2,023 of 3,072 and 5,196 of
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
- **The campaign's pre-registered prediction is wrong on both halves of its first clause, marked and kept**
  (law, "the wake owns the science"). It predicted a gain at 40 pages and Δ_len_rate POSITIVE; both measured the
  other way at seed 43. Its second clause ("rate 2 flat or worse than rate 4 everywhere") holds on long
  documents at both seeds and fails on house documents at seed 43.

**Carried from earlier wakes**
- Arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`): the rate knob reaches the model at every
  length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789 against bars 2.00 ± .02 and 3.99 ± .02,
  n 20 per cell), nothing over the decoder limit, affordable. **Wording corrected this wake** (verifier): the
  figure **157,440 is a POSITION-ID count, not a prompt-token count** — max slots × stride 8, measured on the
  20-row rate-2 trial (probe `maxpos_r2=157440`, job 198725) and projected to the full set from the finished
  rate-4 40-page file (19,680 slots × 8). It sits under the decoder's 262,144 limit. The largest *prompt* ever
  measured is 10,196 tokens.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts, on BOTH long sets, so every seed-42 long-set cell pairs with
  the recorded file. Its one gap, the house set, is **closed this wake** by the n 1,500 identity above.
- Seed 43's trained-rate twin on the LONG sets is the POST-merge `expQ/longread/ctl_P_s43_m2/eval/` (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442). The choice still matters on 10
  pages (it moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, i.e. across the owner's +3-pt bar); every
  seed-43 long row names its file. On 40 pages and on house documents the two files are identical, so the
  choice is immaterial there.

**Open, and running** — three GPU cells, the cap
- **199323 — arm A, rate 4, seed 42, set 3 of 3 (40 pages).** RUNNING on homer-020, attempt 6 (restart 5),
  **1,100 of 1,407** questions at ≈ 9.1 s each ⇒ ≈ 50 min of generation left plus ~20 min judging. Five
  preemptions so far; each throws away that attempt's work on this set (the done markers are per SET). Carries
  G1 and G2 at seed 42 — the repeat that both currently-provisional headline claims need.
- **199776 — arm B, rate 2, seed 42, 40 pages.** PENDING (Resources), launched this wake, DML 21,504. The
  corrected relaunch of 199742.
- **199777 — arm B, rate 2, seed 43, 40 pages.** PENDING (Priority), launched this wake, DML 21,504. The
  corrected relaunch of 199743.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | RUNNING | 2:48 (attempt 6) | set 3/3, 1,100 of 1,407 | ≈ 1.2 h | 9.95+ GPU-h burned, 5 preemptions |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (+5:10 over 3 earlier attempts) | 3/3 sets | — | the 40-page LOSS, −4.7 pt |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32:48 (+1:57:22) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | COMPLETED 0:0, `best` | 1:58:01 | 2/2 sets | — | one attempt, no preemption |
| 199566 | H (health round 1, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar |
| 199742 | B (rate 2, s42, 40 pages) | FAILED 1:0, `closed` | 0:07 | 0/1 set | — | launch typo, bare set name; 0 GPU-h |
| 199743 | B (rate 2, s43, 40 pages) | FAILED 1:0, `closed` | 0:07 | 0/1 set | — | same typo; 0 GPU-h |
| 199744 | H (health round 2, CPU) | COMPLETED 0:0, `best` | 0:02 | 4/4 files | — | cap share 1.85 % at 40 pages |
| 199776 | B (rate 2, s42, 40 pages) | PENDING (Resources) | — | 0/1 set | ≈ 4 h once it starts | relaunch of 199742, cell 14 of 36 |
| 199777 | B (rate 2, s43, 40 pages) | PENDING (Priority) | — | 0/1 set | ≈ 4 h once it starts | relaunch of 199743, cell 15 of 36 |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings firstshot (199747, 199748) and qmem (199517), to the
  expmon daemon (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED**, now incl. the house set (n 1,500 identical) | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | seed 43 complete (3/3 sets, 40-page LOSS); seed 42 on its last set, 1,100/1,407 | G1 and G2 at seed 42 when 199323 lands |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | both seeds done on house + 10 pages; both 40-page cells relaunched after a typo | G1 at 40 pages when 199776 / 199777 land |
| H health | nothing | **DONE for every landed row** (199566, 199744) | one more read once the three 40-page rows land |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | past the released 25 GPU-h → ONE owner question first, now with the preemption-tax number |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same owner question |
| C missing control reads (2) | new sets for the fp32 control | not launched | same owner question |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A and B decide |

## Law amended this wake
- Nothing. No rule tightened, none relaxed, no cap touched, no arm opened. The clarifications made on
  2026-12-16 (the stale `(owner)` marker, the preemption-tax paragraph) stand as written and were the
  authority under which 199776 / 199777 were launched, exactly as 199742 / 199743 had been.
- `known_issues.md`: **two new rows** — the bare-set-name launch failure and how to avoid it; the pre- vs
  post-merge twin identity on the house set at both seeds.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **2 of 3 allowed** (199776, 199777). Cells used: **15 of 36**. GPU cells in flight: **3 of 3
  allowed** (199323 running, 199776 / 199777 pending).
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates`, 1 A100 per cell): **25.4 consumed** at the
  last count (finished cells 15.5 + 9.95 already burned by 199323), against a 52 GPU-h ceiling. The two failed
  cells cost **0.0** — they died at dataset load, before the model ran. Unchanged conclusion: the preemption
  tax (per-SET done markers) means arms E / T / C (≈ 20 h) no longer fit, which goes into the owner question.
- Capacity at the launch: 4 GPUs free in `gpu-be`, 5.0 TB free under the project root (floor 200 GB).
- Pinned code md5s verified BY HAND this wake, all seven, `git status --porcelain` clean on each:
  `paired_judge.py` b1b5135d, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `eval_mm_4b.sh`
  b46cb720, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/lowrate/eval_rate.sbatch`
  45f94e82. **No code was written or changed this wake**, so no cell is owed `--after-commit`.
- Diagnosis of the two failures used the log, the state and the exit code together, plus the launcher source
  and the `=== eval_rate set N:` line of three cells that worked. No web search was needed: the cause is
  visible in one line of our own launcher and is not a library behaviour.
- Verifier flags from `VERIFY.md` of 2026-12-16 05:48 (17 claims: 12 supported, 5 provisional, 0 unsupported):
  **two settled with measurements this wake** (the per-source reading, now at both seeds; the arm-S house
  caveat, now an n 1,500 identity), **one wording corrected** (arm F's 157,440 = position ids, not prompt
  tokens), **two kept `provisional:` on purpose** (G2's one seed — its repeat is 199323, still running; the
  seed-43 10-page twin choice, which genuinely changes a number).

## Blockers / needs the owner
- none. The next owner question comes before arms E, T or C and must carry two things: the three readings of
  the rate result, and the fact that the preemption tax leaves no room for the ≈ 20 GPU-h those arms were
  priced at. It is NOT due while arms A and B still have cells running.
