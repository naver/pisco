# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 — 2026-12-16 08:18. **The 40-page loss replicates at the second seed: arm A (4 tokens per slot) is
decided, and gates G1 and G2 are closed on that rate.** Job 199323 landed COMPLETED 0:0 at 08:09 on its sixth
attempt (five `gpu-be` preemptions) and reads **−5.0 pt** against its own trained rate on 40-page documents,
beside seed 43's −4.7 pt. The within-set length test is negative at both seeds (−8.4 / −6.9 pt) with all four
of its known-positive controls passing. Launched 1 of 3 allowed: the CPU health cell for the new pair (199778,
done, exit 0). Arm B's two 40-page cells at 2 tokens per slot (199776 / 199777) are running; nothing else is
open inside the released budget.

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ paired per question against the SAME model read at its trained rate of 8 tokens per slot;
judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval + exact McNemar;
`scripts/paired_judge.py`, md5 b1b5135d, verified clean in git this wake)

- **Twice the slots LOSES on 40-page documents, at BOTH seeds.** Seed 42: judge **.3696 vs .4193 = −5.0 pt
  [−7.1, −2.9]**, McNemar 81 / 151, p < .001, n 1,407 (job 199323, verdict `best`, COMPLETED 0:0; twin
  `expQ/longread/ctl_P_s42/eval/…_p40.json`, pre-merge, licensed by arm S). Seed 43: **.3973 vs .4442 =
  −4.7 pt [−6.8, −2.6]**, McNemar 79 / 145, p < .001, n 1,407 (job 199324, twin `ctl_P_s43_m2`). Both
  intervals wholly below 0 = the law's LOSS. **Gate G1 at 40 pages is closed for rate 4.**
- **The length pattern is measured, negative and replicated** (gate G2, the only length test the law allows:
  10 pages vs 40 pages, the SAME 1,407 questions, `scripts/longdoc/length_effect.py --strip_bucket`). Rate 4:
  **Δ_len_rate = −8.4 pt [−11.1, −5.7]**, non-zero +117 / −227, sign p 3.1e−09 (seed 42, probe 199323) and
  **−6.9 pt [−9.6, −4.2]**, +116 / −207, sign p 4.7e−07 (seed 43, probe 199324), n 1,407 each. Both are far
  outside the ±2.5 pt half-width the law records for this contrast. **All four controls pass:** campaign
  longdoc's arm-U dilution recovers **+0.0284** against the recorded +0.02843 (seed 42) and **+0.0334**
  against +0.03340 (seed 43), bar ±0.1 pt, n 1,407 each; a file paired with itself gives exactly **+0.0000**
  at both seeds. **Gate G2 is closed for rate 4.**
- **Arm A, the whole ladder of lengths at 4 tokens per slot** (rate 4 − rate 8, seed 42 / seed 43):
  4-page house documents **+3.7 [+1.7, +5.5]** / **+3.6 [+1.9, +5.5]**, n 1,500 — both clear the owner's
  +3-pt bar; 10-page documents **+3.4 [+1.5, +5.5]** (clears) / **+2.2 [+0.3, +4.1]** (0.8 pt under the bar =
  PROMISING by the law, never a pass and never a fail), n 1,407; 40-page documents **−5.0** / **−4.7** (LOSS).
- **Four times the slots (2 tokens per slot) is worse than twice the slots on long documents at BOTH seeds**,
  paired on the same model and questions: 10 pages **−4.1 pt [−6.0, −2.1]**, 63 / 120, p < .001 (seed 42) and
  **−2.1 pt [−3.9, −0.4]**, 74 / 104, p = .029 (seed 43), n 1,407 each. On 4-page house documents the two seeds
  disagree in sign (−0.3 [−1.9, +1.4] p = .76 at seed 42; +2.1 [+0.4, +3.8] p = .016 at seed 43, n 1,500), so
  there is no consistent short-document difference. **Twice the slots is the better low rate** — on the two
  shorter sets; the 40-page comparison is the pair still running.
- **Rate 2 against the trained rate** (jobs 199325 / 199563, both COMPLETED 0:0): house documents +3.3 pt
  [+1.4, +5.3] (seed 42) and +5.7 pt [+3.7, +7.8] (seed 43), n 1,500; 10 pages −0.6 pt [−2.6, +1.4] (seed 42)
  and +0.1 pt [−2.1, +2.1] (seed 43), n 1,407 — flat at both seeds.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, `paired_judge.py`'s own per-source split):

  | source (4-page house documents) | seed 42: judge Δ (pt, 95 % CI, p) | seed 43: judge Δ (pt, 95 % CI, p) |
  |---|---|---|
  | MP-DocVQA (dense printed pages), n 500 | **+7.0 [+3.4, +10.6]** p < .001 | **+7.8 [+4.6, +11.2]** p < .001 |
  | InfographicVQA, n 500 | +2.6 [−0.6, +5.8] p = .17 | **+5.0 [+2.0, +8.2]** p = .004 |
  | SlideVQA (slides), n 500 | +1.4 [−1.4, +4.2] p = .39 | −2.0 [−4.6, +0.8] p = .18 |

  **Only MP-DocVQA replicates**: ≈ +7 pt with the CI above 0 at both seeds. Slides never move (CI spans 0 at
  both seeds, signs disagree). Infographics are mixed.
- **Same slots, different length — the loss is not slot count alone** (no cell; read off finished files, so
  reported side by side, never paired, as the law requires). At an equal budget of ≈ 4,800 slots per question:
  10 pages at rate 2 (4,787 slots/q) reads **.499** (seed 42) / **.524** (seed 43) against 40 pages at the
  trained rate (4,803 slots/q) **.419** / **.444**, n 1,407 each — ten pages read finely beat forty pages read
  coarsely by ≈ 8 pt at both seeds. The law's second matched pair (10 pages at rate 4 ≈ 2,396 slots vs 20 pages
  at rate 8 ≈ 2,460) cannot be filled: the 20-page read belongs to arm C, which has not run.
- **The 40-page loss is not a truncation artefact, at either seed.** Answers at the 512-token cap (jobs 199744
  and 199778, CPU, `scripts/longdoc/cell_health.py`): seed 42 **3.27 %** at rate 4 against **2.91 %** at the
  trained rate; seed 43 **1.85 %** against **2.49 %**. All four far under the law's 5 % bar, and 0.4 pt of cap
  share cannot make a 5-pt accuracy loss. This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slots per question vs the trained-rate twin ×1.9953 / ×1.9954 at
  rate 4 and ×3.9834 / ×3.9871 at rate 2 (law bars 2.00 ± .02, 3.99 ± .02); 1,407 / 1,407 and 1,500 / 1,500
  rows judged everywhere; `judge_unparseable` 0 everywhere; **zero** `exceeds --decoder_max_length` in every
  job log (positive control on 199323's log: the same search finds its 6 `eval_rate set` lines); longest
  decoder prompt 10,196 of DML 11,264 (40 pages, rate 4).
- **The price of the extra slots stays small, even at 40 pages.** Model time per question (compress + decode,
  judging excluded) at 40 pages: 6.09 s at the trained rate → **6.81 s at rate 4 (×1.12)** at seed 42, and
  6.06 → 6.30 (×1.04) at seed 43; 10 pages 2.27 → 2.50 → 2.90; house documents 0.80 → 0.82 → 0.91. The owner's
  bar was "no worse than 3×".
- **Still far from "good enough".** Against the uncompressed decoder (.659 on the same 1,407 questions), at
  40 pages the gap is −24.0 pt (seed 42) / −21.5 pt (seed 43) at the trained rate and widens to **−28.9 pt /
  −26.2 pt** at rate 4 — more slots move AWAY from the owner's 2-pt bar there. On the shorter sets rate 4
  closes about a quarter of the gap (house −17.4 → −13.7; 10 pages −16.7 → −13.3) and still leaves
  12.7–14.2 pt. Known-positive for the pairing on the 40-page set: the uncompressed decoder beats the
  trained-rate control by **+21.5 pt [+18.6, +24.6]** at seed 43 and +24.0 pt at seed 42, past the ≥ +10 pt
  the law requires.
- **The owner's SECOND pre-registered reading is the one the evidence supports, now at both seeds**: *a gain at
  10 pages but a loss at 40 → the decoder must first be trained to read many slots.* The campaign's own
  pre-registered prediction said the opposite on 40 pages; it is marked WRONG in the law and kept, not deleted.

**Carried from earlier wakes**
- **provisional: arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`)** — the rate knob reaches
  the model at every length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789 against bars
  2.00 ± .02 and 3.99 ± .02), nothing over the decoder limit, affordable. Provisional because every cell is
  **n 20**: it shows the knob works and nothing more; the full-set health rows above are what back the science.
  The figure **157,440 is a POSITION-ID count, not a prompt-token count** (max slots × stride 8, probe
  `maxpos_r2=157440`), under the decoder's 262,144 limit; the largest *prompt* ever measured is 10,196 tokens.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts, on BOTH long sets, so every seed-42 long-set cell pairs with
  the recorded file. The house set is covered at full n by the identity below.
- The pre-merge and post-merge **house** reads are identical answer for answer at both seeds (+0.000
  [+0.000, +0.000], 0 A-only, 0 B-only, n 1,500), so a house row pairs the same against either file.
- **provisional: seed 43's trained-rate twin on the LONG sets is the POST-merge `ctl_P_s43_m2`** (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43` (.5139 / .4442). The choice still matters on 10 pages —
  it moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, i.e. across the owner's +3-pt bar; every seed-43
  long row names its file. On 40 pages and on house documents the two files are identical.

**Open, and running** — two GPU cells of the three allowed
- **199776 — arm B, rate 2, seed 42, 40 pages.** RUNNING 51 min on `gpu-be`, DML 21,504, one set, ≈ 4 h of
  model time expected plus judging; the corrected relaunch of 199742.
- **199777 — arm B, rate 2, seed 43, 40 pages.** RUNNING 29 min, same regime, the one difference being the
  model. Together they close G1 at 40 pages for rate 2 and complete the rate ladder.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | COMPLETED 0:0, `best` | 3:33:53 (12.13 h over 6 attempts) | 3/3 sets | — | the 40-page LOSS replicates, −5.0 pt |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (+5:10) | 3/3 sets | — | the first 40-page LOSS, −4.7 pt |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32:48 (+1:57:22) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | COMPLETED 0:0, `best` | 1:58:01 | 2/2 sets | — | one attempt, no preemption |
| 199566 | H (health round 1, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar |
| 199742 | B (rate 2, s42, 40 pages) | FAILED 1:0, `closed` | 0:07 | 0/1 set | — | launch typo, bare set name; 0 GPU-h |
| 199743 | B (rate 2, s43, 40 pages) | FAILED 1:0, `closed` | 0:07 | 0/1 set | — | same typo; 0 GPU-h |
| 199744 | H (health round 2, CPU) | COMPLETED 0:0, `best` | 0:02 | 4/4 files | — | cap share 1.85 % at 40 pages, s43 |
| 199776 | B (rate 2, s42, 40 pages) | RUNNING | 51 min | 0/1 set | ≈ 4 h | relaunch of 199742, cell 14 of 36 |
| 199777 | B (rate 2, s43, 40 pages) | RUNNING | 29 min | 0/1 set | ≈ 4 h | relaunch of 199743, cell 15 of 36 |
| 199778 | H (health round 3, CPU) | COMPLETED 0:0, `best` | 0:02 | 2/2 files | — | cap share 3.27 % vs 2.91 %, s42 |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings firstshot (199747, 199748) and qmem (199517), to the
  expmon daemon (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED**, house set included | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 and 10 pages, LOSS on 40; G1 and G2 closed for this rate | nothing |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | house + 10 pages done at both seeds; both 40-page cells running | G1 at 40 pages when 199776 / 199777 land |
| H health | nothing | **DONE for every landed row** (199566, 199744, 199778) | one more read when the two 40-page rate-2 rows land |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | past the released 25 GPU-h → ONE owner question first, carrying the 28.9-h measured spend |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same owner question |
| C missing control reads (2) | new sets for the fp32 control | not launched | same owner question |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | behind the same owner question |

## Law amended this wake
- `CAMPAIGN.md`, the pre-registered-prediction block only: the WRONG mark now records the second seed
  (job 199323, −5.0 pt and Δ_len_rate −8.4 pt with its two controls) and states that G1 at 40 pages and G2 are
  closed for rate 4. Nothing deleted, no rule tightened or relaxed, no cap touched, no arm opened.
- `known_issues.md`: no new row — no new symptom appeared this wake. Every ✗ in the brief was a RUNNING-OK line.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **1 of 3 allowed** (199778, CPU). Cells used: **16 of 36**. GPU cells in flight: **2 of 3**.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates` summed across the campaign's 16 job ids,
  1 A100 per cell): **28.9 consumed** of the 52 ceiling. Job 199323 alone took **12.13 h over six attempts**
  for work the law priced at 3.9 h — the per-SET done markers mean each preemption throws the attempt away.
  With 199776 / 199777 still to finish the campaign is on course for ≈ 38–42 h, so arms E / T / C (≈ 20 h) no
  longer fit; the owner question already scheduled before them must carry this number and a cheaper subset.
- Capacity at the launch: 23 GPUs free in `gpu-be`, 5.0 TB free under the project root (floor 200 GB).
- Pinned code md5s verified BY HAND this wake, `git status --porcelain` clean on each: `paired_judge.py`
  b1b5135d, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `eval_mm_4b.sh` b46cb720,
  `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256; also `eval_rate.sbatch` 45f94e82 (printed by
  199323's own log), `health.sbatch` 5d648624, `cell_health.py` 981c0764, `length_effect.py` 2ef82f2c.
  **No code was written or changed this wake**, so no cell is owed `--after-commit`.
- Verifier flags from `VERIFY.md` of 2026-12-16 07:18 (18 claims: 15 supported, 3 provisional, 0 unsupported):
  **one settled with a measurement this wake** (G2's one seed — the repeat landed and agrees in sign and size,
  so that claim is no longer `provisional:`), **two kept `provisional:` on purpose and re-worded** (arm F, an
  n 20 trial; the seed-43 10-page twin choice, which genuinely moves a number across the owner's bar). The
  standing ALERT quotes the older 2026-12-15 23:48 pass; the 07:18 pass that replaced it has no unsupported
  claim.

## Blockers / needs the owner
- none yet. The next owner question comes before the first cell of arms E, T or C and must carry: the three
  readings of the rate result (the second one is the one the numbers support), and the fact that the measured
  28.9 GPU-h — against a 22.6 projection for the same cells — leaves ≈ 12 h under the 52 ceiling, not the
  ≈ 20 h those arms were priced at. It is NOT due while arm B's two 40-page cells are running.
