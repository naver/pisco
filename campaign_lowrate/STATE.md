# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 13 — 2026-12-16 20:30. **The raw-page veto check landed half-read, and its other half is now running.**
Job 199851 (arm E, 10-page documents, two pixel budgets) COMPLETED 0:0 after two gpu-be preemptions — **1.88
GPU-h over three attempts**, final 1:24:47 on homer-020, 0 judge_unparseable, n 1,407 on both budgets. Read as
the law fixes it, it says compression is worth **+15.3 / +17.1 pt** over an equal-token shrunken page at the
TRAINED rate but **+0.4 / +0.9 pt (a tie)** at 4 tokens per slot. Three cells launched this wake complete the
check: **200117 / 200118** (the 40-page half, one pixel budget each) and **200120** (the 4-page half re-read in
this campaign's own 512-token answer cap). The owner REQUEST of 20:15 was a duplicate of the one already
executed on 17:48 and was recorded as a no-op and deleted. 22 of 36 cells; **41.82 of 52 GPU-hours** measured
over every attempt (`sacct --duplicates`), ≈ 10.2 left, ≈ 4.4 committed to the three running cells.

## TL;DR — Settled / Open (readable as an email)

**Settled** (unless a row says otherwise, every Δ is the SAME model and the SAME questions read at a lower rate
minus its own trained rate of 8 tokens per slot; judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 %
paired bootstrap interval + exact McNemar; `scripts/paired_judge.py`, md5 b1b5135d)

- **NEW — the equal-token raw-page check, 10-page documents (arm E, job 199851, verdict `best`).** Measured
  visual tokens per page: **111.8** at PX=125,952 and **227.3** at PX=251,904 — slightly UNDER the 123 / 246
  slots a page gets at rate 8 / rate 4, so every row below is conservative in favour of compression.
  **Calibration first, as the law requires:** the raw page shrunk to the rate-8 budget scores **.3525** against
  the compressed rate-8 read **.505** (seed 42) and **.523** (seed 43) — compression ahead by **+15.3 pt
  [+12.2, +18.1]** (McNemar 334 / 119) and **+17.1 pt [+14.2, +20.0]** (346 / 106), p < .001, n 1,407. The raw
  page does NOT beat compressed at the trained rate, so **the veto branch is LIVE**. **The veto row:** compressed
  at rate 4 **.539** (seed 42) / **.545** (seed 43) against the raw page at the rate-4 budget **.5359** =
  **+0.4 pt [−2.5, +3.1]**, 204 / 199, p = .84 and **+0.9 pt [−1.9, +3.7]**, 200 / 187, p = .54 — **a TIE at
  both seeds.** At 10 pages, reading at 4 tokens per slot buys exactly what shrinking the page image to the same
  token count buys for free. Probes on 199851; files
  `expQ/base_qwen35_4b/eval/mm_docqa_base_k1000_px{125952,251904}_minpx65536_cml1024_mnt512_longdoc_pages_1500_p10.json`.
- **NEW — the same check on 4-page house documents: compression still wins at rate 4, +8.0 pt [+5.5, +10.5]**,
  McNemar 245 / 125, p < .001, n 1,500 (compressed rate 4 .687 vs raw at the rate-4 budget .607); at the trained
  rate the margin is **+24.7 pt [+22.2, +27.3]**, 440 / 70 (.650 vs .403). **Caveat, named:** the two raw files
  are recorded base reads of 2026-10-20 whose summary carries no `max_new_tokens` (the eval default is 32) and
  `image_min_pixels` 32768, not this campaign's 512 / 65536. Both differences push the RAW score down, so they
  cannot turn +8.0 into a loss (those predictions average 3.9 words; 1.4 % exceed 25 words), but job **200120**
  re-reads both budgets in the campaign's regime so the row needs no asterisk.
- **Arm A, rate 4, the whole ladder — backed in the grid, interval by interval** (rate 4 − rate 8, seed 42 /
  seed 43; probes on 199323 / 199324). 4-page house documents **+3.7 [+1.7, +5.5]**, McNemar 133 / 78, p < .001
  / **+3.6 [+1.9, +5.5]**, 122 / 68, p < .001, n 1,500 — both clear the owner's +3-pt bar. 10-page documents
  **+3.4 [+1.5, +5.5]**, 126 / 78, p = .001 (clears) / **+2.2 [+0.3, +4.1]**, 114 / 83, p = .032 (0.8 pt under
  the bar = PROMISING by the law, never a pass and never a fail), n 1,407. 40-page documents **−5.0 [−7.1, −2.9]**
  / **−4.7 [−6.8, −2.6]** (LOSS). Files paired: `expQ/lowrate/m_s4X/eval/…_r4_…` against
  `expQ/longread/ctl_P_s42/eval/…` (pre-merge, licensed by arm S) and `ctl_P_s43_m2/eval/…` (post-merge).
- **Four times the slots (2 tokens per slot) LOSES heavily on 40-page documents, at BOTH seeds.** Seed 42:
  **.3085 vs .4193 = −11.1 pt [−13.3, −8.9]**, McNemar 65 / 221, p < .001, n 1,407 (job 199776, verdict `best`,
  COMPLETED 0:0 first attempt, 4:04:24). Seed 43: **.3234 vs .4442 = −12.1 pt [−14.3, −9.8]**, 61 / 231,
  p < .001 (job 199777, COMPLETED 0:0, 3:56:11; twin `ctl_P_s43_m2`). **Gate G1 at 40 pages is closed for BOTH
  low rates.**
- **At 40 pages the ladder is monotone DOWN**, paired on the same model and the same 1,407 questions: rate 2 −
  rate 4 = **−6.1 pt [−7.9, −4.3]** (seed 42) and **−7.4 pt [−9.4, −5.5]** (seed 43), both p < .001. Judge
  accuracy: trained rate .419 / .444 → twice the slots .370 / .397 → four times the slots .309 / .323.
  (Reported contrast G1b of the law: it decides no arm, no gate.)
- **Gate G2 (the length pattern) is negative in all FOUR readings.** Rate 4: Δ_len_rate = −8.4 pt [−11.1, −5.7],
  sign p 3.1e−09 (seed 42) and −6.9 pt [−9.6, −4.2], p 4.7e−07 (seed 43). Rate 2: **−10.5 pt [−13.2, −7.6]**,
  +120 / −259, p 7.5e−13 (seed 42) and **−12.2 pt [−15.1, −9.2]**, +112 / −268, p 7.2e−16 (seed 43), n 1,407
  each, `scripts/longdoc/length_effect.py` (md5 2ef82f2c) `--strip_bucket`, outputs in `expQ/lowrate/length/`.
  **Both known-positive controls pass at both seeds:** campaign longdoc's arm-U dilution recovers **+0.0284**
  and **+0.0334** (bar ±0.1 pt); a file paired with itself gives exactly **+0.0000**. **G2 is closed for both
  rates.**
- **Arm B, rate 2, the whole ladder** (jobs 199325 / 199563 / 199776 / 199777, all COMPLETED 0:0): house
  documents **+3.3 [+1.4, +5.3]** / **+5.7 [+3.7, +7.8]**, n 1,500; 10 pages −0.6 [−2.6, +1.4] / +0.1
  [−2.1, +2.1], n 1,407 (flat at both seeds); 40 pages **−11.1** / **−12.1** (LOSS).
- **Twice the slots is the better low rate on LONG documents**: rate 2 − rate 4 = −6.1 and −7.4 pt at 40 pages
  (both seeds, CI wholly below 0). At 10 pages the same contrast reads −4.1 [−6.0, −2.1] (seed 42) and
  *provisional:* −2.1 [−3.9, −0.4] (seed 43) — the seed-43 figure sits inside the law's own 10-page
  read-to-read envelope (+0.9 pt [−0.3, +2.2]) with a CI bound of −0.4, so only the 40-page half is settled.
  On 4-page house documents the two seeds disagree in sign (−0.3 [−1.9, +1.4] p = .76 at seed 42; +2.1
  [+0.4, +3.8] p = .016 at seed 43, n 1,500) — no consistent short-document difference.
- **The extra slots DO hold more of the page.** Arm M, job 199782, verdict `best`, n **360 pages** paired one by
  one (`scripts/longdoc/recall_pair.py`, md5 ea4a6bcd): page word recall **.697** at the trained rate → **.739
  at rate 4 = +4.1 pt [+1.8, +6.3]**, 205 up / 103 down, sign p 6.4e−09; **.734 at rate 2 = +3.7 pt
  [+1.5, +5.9]**, 199 / 112, p 9.2e−07. Per source at rate 4: MP-DocVQA **+7.1 [+3.6, +11.0]** p 1.5e−10,
  SlideVQA +2.6 [−1.8, +6.7], InfographicVQA +2.7 [−1.2, +6.6]. **Known positive EXACT:** the rate-8 pass
  reproduced the recorded `expQ/rebuild/recall/p_docqa.json` (job 194828) on **360 / 360 pages**, +0.000
  [+0.000, +0.000] in every source, .529 / .782 / .781, 198 answers found, 39,140 slots to the unit. Health:
  slots 39,140 → 77,994 (**×1.9927**) → 155,910 (**×3.9834**), bars 2.00 ± .02 and 3.99 ± .02. **Scope:**
  measured on the STAGE-2 model `expQ/rebuild/P/model` and on single 4-page-corpus gold pages — not on the
  finetunes and not on 40-page documents.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, probes on 199323 / 199324): MP-DocVQA (dense printed pages) **+7.0** / **+7.8**; InfographicVQA
  +2.6 / +5.0; SlideVQA +1.4 / −2.0. Only MP-DocVQA replicates with the interval above 0 at both seeds.
- **The 40-page loss is not a truncation artefact at any rate or seed.** Answers at the 512-token cap
  (`scripts/longdoc/cell_health.py`, jobs 199744 / 199778 / 199781, CPU): rate 2 **3.41 %** (seed 42) and
  **2.49 %** (seed 43) against the trained-rate twins' **2.91 %** / **2.49 %**; rate 4 3.27 % / 1.85 %. All
  under the law's 5 % bar and at most 0.5 pt apart. This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slot ratios ×1.9953 / ×1.9954 at rate 4 and ×3.9834 / ×3.9871 at rate 2
  on the answer cells (law bars 2.00 ± .02 and 3.99 ± .02; the 40-page rate-2 rows read 26,941,595 slots against
  the twin's 6,757,206 = 19,148 per question); 1,407 / 1,407 and 1,500 / 1,500 rows judged everywhere;
  `judge_unparseable` 0 everywhere, including both arm-E budgets; **zero** `exceeds --decoder_max_length` in
  every job log; longest decoder prompt of the campaign 19,962 of DML 21,504.
- **The price of the extra slots stays inside the owner's 3× bar even at the extreme.** Model time per question
  at 40 pages: 6.09 s at the trained rate → 6.81 s at rate 4 (×1.12) → **8.10 s at rate 2 (×1.33)** at seed 42,
  and 6.06 → 6.30 → 7.70 (×1.27) at seed 43.
- **Still far from "good enough".** Against the uncompressed decoder at FULL resolution (.659 on the same 1,407
  questions), the 40-page gap is −24.0 / −21.5 pt at the trained rate, −28.9 / −26.2 at rate 4 and **−35.0 /
  −33.5 at rate 2**. Known-positive for the pairing on that set: uncompressed − trained-rate control = +24.0 /
  +21.5 pt, past the ≥ +10 pt the law requires.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts on BOTH long sets. The pre- and post-merge **house** reads are
  identical answer for answer at both seeds (+0.000, n 1,500), so a house row pairs the same against either.

**Marked provisional (the verifier's four, carried with the marking it asked for)**
- **provisional: the page content "saturates" at 4 tokens per slot.** Rate 2 − rate 4 on page word recall is
  −0.4 pt [−2.5, +1.6], 128 pages up / 166 down (arm M, n 360). It is a post-hoc null whose interval is wider
  than the law's 1.2-pt noise band, so it bounds the extra content rather than showing there is none. The
  recall-UP half of the same cell is fully backed (above). Reading kept: if a low-rate chain is ever trained,
  4 tokens per slot and not finer.
- **provisional: "the decoder, not the compressor, is the bottleneck".** The ANSWER pattern is settled (gain on
  4- and 10-page sets at rate 4, LOSS at 40 pages at both seeds), and the owner's SECOND pre-registered reading
  — *a gain at 10 pages but a loss at 40 → the decoder must first be trained to read many slots* — is the one
  the evidence supports. The causal half leans on arm M, which measured a DIFFERENT model (the stage-2
  `expQ/rebuild/P/model`) on DIFFERENT items (single gold pages of the 4-page corpus), never on the finetunes
  and never at 40 pages. The campaign's own pre-registered prediction said the opposite on 40 pages; it is
  marked WRONG in the law and kept.
- **provisional: arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`)** — the rate knob reaches
  the model at every length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789), nothing over the
  decoder limit, affordable. Provisional because every cell is **n 20**. Its 157,440 is a POSITION-ID count
  (max slots × stride 8), under the decoder's 262,144; the largest *prompt* measured is 19,962 tokens.
- **provisional: seed 43's trained-rate twin on the LONG sets is the POST-merge `ctl_P_s43_m2`** (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43` (.5139 / .4442). It matters only on 10 pages, where it
  moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, across the owner's +3-pt bar. Every seed-43 long row
  names its file.

**Open, and running — THREE cells, all arm E, all launched this wake.**
- **job 200117** — the equal-token **calibration** row at **40 pages**, PX=125,952 MINPX=65,536 (≈ 112 visual
  tokens per page = a page's slots at the trained rate). RUNNING on homer-010. Why it is not skipped: the
  calibration can differ by length — at 40 pages the compressed rate-8 read is much weaker (.419 / .444), so
  the raw page could win that row and arm E would then veto nothing at that length.
- **job 200118** — the equal-token **veto** row at **40 pages**, PX=251,904 MINPX=65,536 (≈ 227 tokens per page
  = a page's slots at rate 4), read against arm A's rate-4 answer (.369 seed 42 / .397 seed 43). RUNNING on
  homer-010. The law's veto needs 10 **AND** 40 pages; 10 pages came back a tie, so this row decides whether it
  fires.
- **job 200120** — the **4-page house** row at both budgets in the campaign's own regime (MNT=512,
  MINPX=65,536), one job, two sets. PENDING (Resources). It removes the 2026-10-20 regime caveat above.
- All three: `scripts/lowrate/eval_rate.sbatch`, MODE=base, model `expQ/lowrate/m_s42/model`, `--mem 16G`,
  `--exclude=homer-[005-009],homer-[011-014],homer-017,homer-019`; `--time 5:15:00` for the two 40-page cells
  (job 192267's measured 3:22:07 full-resolution 40-page base pass × the measured 0.51 reduced-pixel factor =
  1.7 h projected, × 3) and `3:00:00` for the house cell (job 199851's measured 42-minute reduced pass × 2
  sets, × 3). Outputs are NEW names under `expQ/base_qwen35_4b/eval/`; nothing recorded is touched.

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
| 199782 | M (slot content by rate) | COMPLETED 0:0, `best` | 4:16:38 | 3/3 passes | — | recall +4.1 pt at rate 4; ONE attempt |
| 199851 | E (equal-token raw pages, 10 pages) | COMPLETED 0:0, `best` | 1:24:47 (1.88 h over 3 attempts) | 2/2 budgets | — | 2 gpu-be preemptions; calibration +15.3/+17.1, veto row a TIE |
| **200117** | **E (equal-token, 40 pages, rate-8 budget)** | **RUNNING** homer-010 | 4 min at 20:34 | 0/1 set | ≈ 1.7 h | launched this wake |
| **200118** | **E (equal-token, 40 pages, rate-4 budget)** | **RUNNING** homer-010 | 2 min at 20:34 | 0/1 set | ≈ 1.7 h | the row that decides the veto |
| **200120** | **E (equal-token, 4 pages, both budgets, MNT=512)** | **PENDING** (Resources) | — | 0/2 sets | ≈ 1.0 h | removes the 2026-10-20 regime caveat |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings and other chats (199950 a `nested` NLL probe, 199964 the
  `qv` stage-2 finetune, 200057-200067 `mm_rrk_data`, 200090-200098 `mm_bench`, 198427 a Reranking chat) and to
  the expmon daemon (195708) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED** | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 and 10 pages, LOSS on 40 | nothing |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 pages, flat on 10, heavy LOSS on 40 | nothing |
| H health (4 cells) | nothing | **DONE for every landed row** | nothing |
| M slot-content recall by rate (1) | the rate, on page transcription | **DONE — DECIDED**: recall +4.1 pt at rate 4 | nothing |
| E equal-token raw baseline (4 cells) | the pixel budget of a raw page | **10 pages DONE (tie at rate 4, compression +15.3/+17.1 at rate 8); 3 cells RUNNING** | when 200117 / 200118 land: calibrate on the 40-page rate-8 row FIRST, then read the veto; then the law's close-out question to the owner, ONCE, with the complete tables |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | **NOT RUN — does not fit** (tool trial 198682 done) | a separate campaign if the owner wants it |
| C missing control reads (2) | new sets for the fp32 control | **NOT RUN — does not fit** | same |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | **NOT RUN — does not fit** | same |

## Law amended this wake (recorded facts only; nothing relaxed)
- Nothing in `CAMPAIGN.md`: no cap raised, no bar moved, no gate changed, no arm opened. Two rows were added to
  `known_issues.md`: (1) a duplicate owner REQUEST answering an already-closed question is a no-op, never a
  second launch; (2) before pairing with a recorded baseline file you did not launch, diff its `summary`
  settings (`max_new_tokens`, `image_min_pixels`, `topk_docs`) against your own — `paired_judge.py` guards only
  the judge fields.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **3 of 3 allowed** (200117, 200118, 200120). Cells used: **22 of 36**. Campaign GPU cells in
  flight: **3 of the 3 the law allows**. Free GPUs at launch: 13; disk 4.5 T free against the 200 G floor.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates`): **41.82 consumed** of the 52 ceiling
  (39.94 before this wake + 1.88 for job 199851 over its three attempts), **≈ 10.2 left**, of which ≈ 4.4 is
  committed to the three cells now running, leaving ≈ 5.8. Arms T and C (≈ 14 h) still do not fit and stay
  closed.
- **Authority for the three launches, checked before submitting.** The law's one owner checkpoint for arms
  E / T / C is "before the first cell of arms E, T or C"; it was taken and answered on 2026-12-16 17:48
  (job 199851). These are further cells of the SAME listed arm E ("house + p10 + p40", 3 cells in the Arms
  table, ≈ 6 GPU-h budgeted, 1.88 spent), so they fall under the pre-authorised row "a grid cell of a listed
  arm is missing → `expmon launch --exp lowrate …`, within CAMP_MAX_SUBMIT_PER_WAKE". Nothing was relaxed, no
  cap raised: 3 of 3 submissions, 3 of 3 concurrent GPU cells, 22 of 36 cells, 46.2 of 52 GPU-h if all three
  run to their projection.
- **Why the 40-page half, which the last wake recorded as "not funded", is funded now.** That line was written
  when 199851 was projected at 2.7 GPU-h of 12.1 left (≈ 9.4 after it). It cost **1.88**, so ≈ 10.2 remain and
  the ≈ 3.4 GPU-h of the two 40-page rows fit. The reason to spend it rather than close: the law's veto needs
  10 **AND** 40 pages, the 10-page row came back a TIE, and the owner is being asked to fund ≈ 60 GPU-h on this
  reading — 3.4 hours to complete the pre-registered test is the cheapest evidence this campaign can still buy.
- **The owner REQUEST of 2026-12-16 20:15 was a DUPLICATE and was executed as a no-op.** Same question title,
  same answer "A" as the REQUEST of 17:48; `BLOCKED.md` has held no open question since 17:56 and option A was
  already carried by job 199851, now COMPLETED. Re-running it would have duplicated a finished cell. Recorded in
  the ledger, `REQUEST` deleted. The empty `GATE` file of the same minute carries no instruction and was left
  alone.
- **Verifier.** The four claims the last pass marked `provisional:` are carried above with that marking,
  unchanged; the verifier's own note says each "stays provisional as marked". The `ALERT` on disk quotes the
  older pass of 2026-12-15 23:48 ("1 claim not backed"); that claim is among the four. Nothing was downgraded or
  promoted this wake.
- **No code was written or changed this wake**, so no `--after-commit` was owed and no new `CODEREVIEW.md` is
  due; the standing one (2026-12-15_2348, `scripts/lowrate/health.sbatch`) reports 0 findings. Pinned md5s as
  printed by job 199851's own log: `eval_rate.sbatch` 45f94e82, `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py`
  ef3c2b35, `judge_mm_docqa.py` 02bc8748, `model.py` 2a1cc007, `mm_collator.py` 5a8bb256; `paired_judge.py`
  b1b5135d.
- **Where arm E's results land.** `eval_mm_4b.sh` sends every `MODE=base` result to the shared
  `expQ/base_qwen35_4b/eval/`, not to `expQ/lowrate/**` — the launcher's own behaviour (a "never" path). Every
  new file carries the `_minpx65536_…_mnt512_` infixes, which no recorded file of that directory uses, so the
  2026-10-20 house baselines and the full-resolution references are not overwritten.
- **The previous wake (session 60fc1532, 20:18) hit the account's 5-hour usage limit after 16 turns and
  recorded nothing** — it had reached the same paired-judge numbers. Everything it computed is recorded here.
- Deliverable `docs/lowrate_inference.md` rewritten (not appended): new status paragraph, section 5 item 1, a
  new section 7 built around the equal-token table, and one new paragraph in section 6.
  `expmon display --exp lowrate` refreshed (22 rows).
- Journal: one `+1` on gripe 88d92467 (every paired-judge number is retyped by hand into probe, verdict, STATE
  and the deliverable; suggestion: `expmon probe --from-stdout` / a `--probe-line` flag on `paired_judge.py`).

## Blockers / needs the owner
- **None right now.** `BLOCKED.md` holds no open question.
- **Next time the owner is needed:** when 200117 / 200118 / 200120 land, the law's close-out question goes to
  the owner ONCE, with the complete tables — *is a chain TRAINED at 4 tokens per slot worth ≈ 60 GPU-h?* That
  half is a choice of direction, is NOT auto-acceptable, and is already with the pisco chats as hand-off
  `ac979a`.
