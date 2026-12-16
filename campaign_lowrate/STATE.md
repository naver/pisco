# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 9 — 2026-12-16 12:18. **The rate ladder is COMPLETE at both seeds and the campaign's question is
answered.** The last two cells (199776 seed 42 / 199777 seed 43, 4 tokens → 2 tokens per slot on 40-page
documents) landed COMPLETED 0:0 on their FIRST attempt and both read a large LOSS: −11.1 and −12.1 pt against
their own trained rate, n 1,407 paired each. At 40 pages accuracy now falls monotonically as slots are added
(.419 / .444 → .370 / .397 → .309 / .323). Launched 1 of 3 allowed: the CPU health cell 199781 (done, exit 0,
0 GPU-h) — its cap shares rule out truncation. Nothing else may be launched without the owner: the remaining
arms sit past the released budget, so `BLOCKED.md` carries the ONE question the law schedules.

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ is the SAME model and the SAME questions read at a lower rate minus its own trained rate
of 8 tokens per slot; judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval +
exact McNemar; `scripts/paired_judge.py`, md5 b1b5135d, verified clean in git this wake)

- **Four times the slots (2 tokens per slot) LOSES heavily on 40-page documents, at BOTH seeds.** Seed 42:
  judge **.3085 vs .4193 = −11.1 pt [−13.3, −8.9]**, McNemar 65 / 221, p < .001, n 1,407 (job 199776, verdict
  `best`, COMPLETED 0:0 first attempt, 4:04:24; twin `expQ/longread/ctl_P_s42/eval/…_p40.json`, pre-merge,
  licensed by arm S). Seed 43: **.3234 vs .4442 = −12.1 pt [−14.3, −9.8]**, McNemar 61 / 231, p < .001,
  n 1,407 (job 199777, COMPLETED 0:0, 3:56:11; twin `ctl_P_s43_m2`). **Gate G1 at 40 pages is now closed for
  BOTH low rates.**
- **At 40 pages the ladder is monotone DOWN** — paired on the same model and the same 1,407 questions, so
  these are tests, not subtractions: rate 2 − rate 4 = **−6.1 pt [−7.9, −4.3]**, McNemar 46 / 132, p < .001
  (seed 42) and **−7.4 pt [−9.4, −5.5]**, 50 / 154, p < .001 (seed 43). Judge accuracy: trained rate
  .419 / .444 → twice the slots .370 / .397 → four times the slots .309 / .323.
- **Gate G2 (the length pattern) is negative in all FOUR readings.** Rate 4: Δ_len_rate = −8.4 pt
  [−11.1, −5.7], sign p 3.1e−09 (seed 42) and −6.9 pt [−9.6, −4.2], p 4.7e−07 (seed 43). Rate 2:
  **−10.5 pt [−13.2, −7.6]**, non-zero +120 / −259, sign p 7.5e−13 (seed 42) and **−12.2 pt [−15.1, −9.2]**,
  +112 / −268, sign p 7.2e−16 (seed 43), n 1,407 each, `scripts/longdoc/length_effect.py` (md5 2ef82f2c)
  `--strip_bucket`, outputs in `expQ/lowrate/length/`. **Both known-positive controls were re-run this wake
  and pass at both seeds:** campaign longdoc's arm-U dilution recovers **+0.0284** (recorded +0.02843) and
  **+0.0334** (recorded +0.03340), bar ±0.1 pt; a file paired with itself gives exactly **+0.0000**.
  **G2 is closed for both rates.**
- **Arm A, rate 4, the whole ladder** (rate 4 − rate 8, seed 42 / seed 43): 4-page house documents
  **+3.7 [+1.7, +5.5]** / **+3.6 [+1.9, +5.5]**, n 1,500 — both clear the owner's +3-pt bar; 10-page documents
  **+3.4 [+1.5, +5.5]** (clears) / **+2.2 [+0.3, +4.1]** (0.8 pt under the bar = PROMISING by the law, never a
  pass and never a fail), n 1,407; 40-page documents **−5.0** / **−4.7** (LOSS).
- **Arm B, rate 2, the whole ladder** (jobs 199325 / 199563 / 199776 / 199777, all COMPLETED 0:0): house
  documents **+3.3 [+1.4, +5.3]** / **+5.7 [+3.7, +7.8]**, n 1,500; 10 pages −0.6 [−2.6, +1.4] / +0.1
  [−2.1, +2.1], n 1,407 (flat at both seeds); 40 pages **−11.1** / **−12.1** (LOSS).
- **Twice the slots is the better low rate on long documents, at both seeds and both lengths**, paired on the
  same model and questions: rate 2 − rate 4 = −4.1 pt [−6.0, −2.1] p < .001 and −2.1 pt [−3.9, −0.4] p = .029
  at 10 pages; −6.1 and −7.4 pt at 40 pages (above). On 4-page house documents the two seeds disagree in sign
  (−0.3 [−1.9, +1.4] p = .76 at seed 42; +2.1 [+0.4, +3.8] p = .016 at seed 43, n 1,500), so there is no
  consistent short-document difference.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, `paired_judge.py`'s own per-source split, probes on 199323 / 199324): MP-DocVQA (dense printed
  pages) **+7.0** (seed 42) / **+7.8** (seed 43); InfographicVQA +2.6 / +5.0; SlideVQA +1.4 / −2.0. Only
  MP-DocVQA replicates with the interval above 0 at both seeds; slides never move.
- **The 40-page loss is not a truncation artefact at any rate or seed.** Answers at the 512-token cap
  (`scripts/longdoc/cell_health.py` through jobs 199744 / 199778 / 199781, CPU): rate 2 **3.41 %** (seed 42)
  and **2.49 %** (seed 43) against the trained-rate twins' **2.91 %** / **2.49 %**; rate 4 3.27 % / 1.85 %
  against the same twins. All under the law's 5 % bar and at most 0.5 pt apart — nowhere near enough to make
  an 11-pt accuracy loss. This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slots per question against the trained-rate twin ×1.9953 / ×1.9954 at
  rate 4 and ×3.9834 / ×3.9871 at rate 2 (law bars 2.00 ± .02 and 3.99 ± .02; the 40-page rate-2 rows read
  26,941,595 slots against the twin's 6,757,206 = 19,148 per question); 1,407 / 1,407 and 1,500 / 1,500 rows
  judged everywhere; `judge_unparseable` 0 everywhere; **zero** `exceeds --decoder_max_length` in every job
  log (positive control on 199776's log: the same search finds its 2 `eval_rate set` lines); longest decoder
  prompt of the whole campaign 19,962 of DML 21,504 (40 pages, rate 2).
- **The price of the extra slots stays inside the owner's 3× bar even at the extreme.** Model time per
  question (compress + decode, judging excluded) at 40 pages: 6.09 s at the trained rate → 6.81 s at rate 4
  (×1.12) → **8.10 s at rate 2 (×1.33)** at seed 42, and 6.06 → 6.30 → 7.70 (×1.27) at seed 43.
- **Still far from "good enough".** Against the uncompressed decoder (.659 on the same 1,407 questions), the
  40-page gap is −24.0 / −21.5 pt at the trained rate, −28.9 / −26.2 at rate 4 and **−35.0 / −33.5 at rate 2**
  — more slots move AWAY from the owner's 2-pt bar there. Known-positive for the pairing on that set: the
  uncompressed decoder beats the trained-rate control by +24.0 (seed 42) / +21.5 pt (seed 43), past the
  ≥ +10 pt the law requires.
- **Same slots, different length — the loss is not slot count alone** (no cell; read off finished files, so
  reported side by side, never paired, as the law requires). At ≈ 4,800 slots per question: 10 pages at rate 2
  (4,787 slots/q) reads **.499** / **.524** against 40 pages at the trained rate (4,803 slots/q) **.419** /
  **.444**, n 1,407 each. The law's second matched pair (10 pages at rate 4 ≈ 2,396 slots vs 20 pages at
  rate 8 ≈ 2,460) cannot be filled: the 20-page read belongs to arm C, which has not run.
- **The owner's SECOND pre-registered reading is the one the evidence supports, at both seeds and both rates**:
  *a gain at 10 pages but a loss at 40 → the decoder must first be trained to read many slots.* The campaign's
  own pre-registered prediction said the opposite on 40 pages; it is marked WRONG in the law and kept.

**Carried from earlier wakes**
- **provisional: arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`)** — the rate knob reaches
  the model at every length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789 against bars
  2.00 ± .02 and 3.99 ± .02), nothing over the decoder limit, affordable. Provisional because every cell is
  **n 20**: it shows the knob works and nothing more; the full-set health rows above are what back the science.
  Its figure **157,440 is a POSITION-ID count, not a prompt-token count** (max slots × stride 8, probe
  `maxpos_r2=157440`), under the decoder's 262,144; the largest *prompt* measured is 19,962 tokens.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts, on BOTH long sets, so every seed-42 long-set cell pairs
  with the recorded file. The pre- and post-merge **house** reads are identical answer for answer at both
  seeds (+0.000 [+0.000, +0.000], 0 A-only, 0 B-only, n 1,500), so a house row pairs the same against either.
- **provisional: seed 43's trained-rate twin on the LONG sets is the POST-merge `ctl_P_s43_m2`** (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43` (.5139 / .4442). The choice matters only on 10 pages —
  it moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, i.e. across the owner's +3-pt bar; every seed-43
  long row names its file. On 40 pages and on house documents the two files are identical.

**Open, and running** — nothing. No GPU cell of this campaign is queued or running; 0 of the 3 allowed in
flight. Every cell inside the budget the owner released is finished.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | COMPLETED 0:0, `best` | 3:33:53 (12.13 h over 6 attempts) | 3/3 sets | — | 40-page LOSS −5.0 pt |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (8.56 h over 5) | 3/3 sets | — | 40-page LOSS −4.7 pt |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32:48 (+1:57:22) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | COMPLETED 0:0, `best` | 1:58:01 (+0:01:36) | 2/2 sets | — | house + 10 pages |
| 199566 | H (health round 1, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar |
| 199742 | B (rate 2, s42, 40 pages) | FAILED 1:0, `closed` | 0:51 | 0/1 set | — | launch typo, bare set name; 0.01 GPU-h |
| 199743 | B (rate 2, s43, 40 pages) | FAILED 1:0, `closed` | 0:51 | 0/1 set | — | same typo |
| 199744 | H (health round 2, CPU) | COMPLETED 0:0, `best` | 0:02 | 4/4 files | — | cap share 1.85 % at 40 pages, s43 |
| 199776 | B (rate 2, s42, 40 pages) | COMPLETED 0:0, `best` | 4:04:24 | 1/1 set | — | −11.1 pt, ONE attempt, homer-020 |
| 199777 | B (rate 2, s43, 40 pages) | COMPLETED 0:0, `best` | 3:56:11 | 1/1 set | — | −12.1 pt, ONE attempt, homer-018 |
| 199778 | H (health round 3, CPU) | COMPLETED 0:0, `best` | 0:02 | 2/2 files | — | cap share 3.27 % vs 2.91 %, s42 |
| 199781 | H (health round 4, CPU) | COMPLETED 0:0, `best` | 0:02 | 2/2 files | — | cap share 3.41 % / 2.49 %, rate 2 |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings firstshot and qmem (199780, an `eval_qr` cell), to the
  expmon daemon (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED**, house set included | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 and 10 pages, LOSS on 40 | nothing |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 pages, flat on 10, heavy LOSS on 40 | nothing |
| H health (4 cells) | nothing | **DONE for every landed row** (199566, 199744, 199778, 199781) | nothing |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | the ONE owner question (BLOCKED.md): ≈ 6 GPU-h, offered as option C |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | same question: ≈ 6 GPU-h, option B |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | same question: ≈ 2.5 GPU-h, **the recommended option A** |
| C missing control reads (2) | new sets for the fp32 control | not launched | not offered (≈ 8 GPU-h does not fit) |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | not offered (≈ 5 GPU-h does not fit) |

## Law amended this wake
- `CAMPAIGN.md`, Decision gates: **G1b added** — the rate-vs-rate pairing (rate R against rate R' of the SAME
  model on the SAME set) is now declared in the law as a REPORTED contrast that decides no arm and no gate,
  with its n, its control (self-pair +0.000 at both seeds) and the ban on computing it by subtracting two
  Δ-against-the-trained-rate numbers. This closes the verifier's flag that the comparison was not in the Arms
  table. Nothing relaxed: no cap, no bar, no gate changed, and no arm opened.
- No change to the pre-registered-prediction block: the rate-2 40-page cells confirmed the direction it was
  already marked WRONG about.
- `known_issues.md` gains one row: the `gpu-be` preemption tax is VARIANCE, not a multiplier (199776 / 199777
  cost ×1.04 of their projection on one attempt each, where 199323 cost ×3.1 over six) — price from the
  single-attempt wall, track the consumed total separately.
- Every number the verifier could not find in the grid is now recorded as a probe: the rate-vs-rate contrasts
  with their intervals and McNemar p on 199325 / 199563 / 199776 / 199777, and the per-source intervals on
  199323 / 199324.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **1 of 3 allowed** (199781, CPU, 0 GPU-h). Cells used: **17 of 36**. GPU cells in flight: **0**.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates` summed across the campaign's 17 job ids,
  1 A100 per cell): **35.66 consumed** of the 52 ceiling, so **≈ 16.3 h remain**. The two cells that finished
  this wake cost 4.07 + 3.94 = 8.01 h, both on the first attempt. The overspend against the 22.6-h projection
  is entirely the `gpu-be` preemption tax on earlier cells (199323 alone 12.13 h over six attempts for work
  priced at 3.9). Arms E + T + C (≈ 20 h) no longer fit; BLOCKED.md offers a subset.
- Capacity: 52 GPUs free in `gpu-be`, 4.8 TB free under the project root (floor 200 GB).
- Pinned code md5s verified BY HAND this wake, `git status --porcelain` clean on each: `paired_judge.py`
  b1b5135d, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `eval_mm_4b.sh` b46cb720,
  `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256; also `eval_rate.sbatch` 45f94e82 (printed by
  199776's and 199777's own logs), `health.sbatch` 5d648624, `cell_health.py` 981c0764, `length_effect.py`
  2ef82f2c. **No code was written or changed this wake**, so no cell is owed `--after-commit`.
- Verifier flags: the standing ALERT quotes the 2026-12-15 23:48 pass. Of the six claims it listed,
  **four are settled by measurement this wake and are written above without the `provisional:` prefix** (the
  rate-2-vs-rate-4 comparison now has its own paired test at every length; the per-source gains are recorded
  as probes on 199323 / 199324 with their CIs printed by `paired_judge.py` this wake and the previous one; the
  equal-slot side-by-side is stated as a side-by-side, never as a paired test; the owner's second reading is
  now backed at both seeds AND both rates). **Two stay `provisional:` on purpose** and are re-worded above:
  arm F (an n 20 trial) and the seed-43 10-page twin choice (which genuinely moves a number across the
  owner's +3-pt bar). The two structural objections it raised are now fixed rather than argued: the
  rate-vs-rate comparison is declared in the law (G1b, reported, never a gate) and every interval it
  mentioned is a probe on the grid.
- Deliverable `docs/lowrate_inference.md` rewritten wholesale with the complete ladder (both tables, the
  cap shares, the plain-words reading). `expmon display --exp lowrate` refreshed (17 rows). One line of news
  posted to the sibling campaigns (`expmon handoff tell`, id ncade58).

## Blockers / needs the owner
- **`BLOCKED.md` written this wake — ONE question, exactly where the law schedules it** (before the first cell
  of arms E / T / C): which side measurements should the last ≈ 16 GPU-h buy, given that the seven prepared
  arms were priced at ≈ 20 h. It carries the settled table, the measured 35.66 GPU-h against the 22.6
  projection, four options, and ONE recommendation — **option A, the single arm-M cell at ≈ 2.5 GPU-h**
  (does page-transcription recall rise with the rate?), which is under `CAMP_AUTO_ACCEPT_GPU_H` (5), weakens
  no judge, guard or rule, and can simply be dropped. It also puts the non-blocking training question to the
  owner ("is a chain TRAINED at 4 tokens per slot worth ≈ 60 GPU-h?"), which this campaign may never answer
  itself (hard rule 8).
- Recorded with that recommendation, so it is not read too strongly later: sibling campaign firstshot settled
  this morning (jobs 199747 / 199748) that page word recall and answer accuracy come apart — a recall gain is
  NOT an expected answer gain. Arm M's "recall up" branch will therefore be reported as "the slots hold more",
  never as "training will pay".
