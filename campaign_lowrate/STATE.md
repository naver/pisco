# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 — 2026-12-16 22:48. **The campaign is measured out and its pre-registered veto FIRED.** The last three
cells (200117 / 200118 / 200120) all COMPLETED 0:0 on the FIRST attempt — 1:16:43 + 1:33:18 + 0:37:46 = **3.46
GPU-h** — and completed the equal-token raw-page check. Reading it as the law fixes it: compression beats a raw
page shrunk to the same visual-token count at the TRAINED rate 8 at every length (+23.4 / +23.0 pt on 4-page
house documents, +15.3 / +17.1 at 10 pages, +9.2 / +11.7 at 40), but at 4 tokens per slot it is +6.6 / +6.1
(4 pages), a TIE (10 pages) and **−13.6 / −10.9 (40 pages)**. The law: *compressed at rate 4 must beat the
equal-token raw page on 10 AND 40 pages, else a model trained at that rate is not worth proposing.* It does not.
**23 of 36 cells; 45.28 of 52 GPU-hours** measured over every attempt (`sacct --duplicates -X`, every campaign
job id), ≈ 6.7 left, **nothing running**. One owner question is open in `BLOCKED.md`; NEXT is `waiting-owner`.

## TL;DR — Settled / Open (readable as an email)

**Settled** (unless a row says otherwise, every Δ is the SAME questions answered two ways; judge = Qwen3-8B
rubric accuracy in [0, 1], 1 pt = .01, answers capped at 512 tokens; 95 % paired bootstrap + exact McNemar;
`scripts/paired_judge.py`, md5 b1b5135d)

- **NEW — THE VETO FIRED: at 40 pages, 4 tokens per slot loses to a plain shrunken page at the same token cost**
  (arm E, job 200118, verdict `best`, COMPLETED 0:0 one attempt, 1.56 GPU-h). Raw page at **227.3 measured
  visual tokens/page** (a page's slots at rate 4 would be ≈ 246, so the raw side is given FEWER tokens) scores
  judge **.5060**, n 1,407, 0 unparseable, against the compressed rate-4 read **.3696** (seed 42) / **.3973**
  (seed 43) = **−13.6 pt [−16.7, −10.7]** (McNemar 147 compressed-only / 339 raw-only) and **−10.9 pt
  [−13.8, −8.0]** (167 / 320), p < .001 both. File
  `expQ/base_qwen35_4b/eval/mm_docqa_base_k1000_px251904_minpx65536_cml1024_mnt512_longdoc_pages_1500_p40.json`.
- **NEW — the calibration the law requires FIRST passes at 40 pages too** (job 200117, verdict `best`,
  COMPLETED 0:0, 1.28 GPU-h). Raw page at **111.8** visual tokens/page (≈ 123 slots at the trained rate) scores
  **.3269** against the compressed trained-rate read .4193 / .4442 = **+9.2 pt [+6.5, +11.9]** (276 / 146) and
  **+11.7 pt [+8.9, +14.5]** (302 / 137), p < .001, n 1,407. The raw page does not beat compressed at the
  trained rate at any length, so the veto branch was live everywhere and the veto reading is admissible.
- **NEW — the house-document rows re-read in the campaign's own regime, caveat REMOVED** (job 200120, verdict
  `best`, COMPLETED 0:0, 0.63 GPU-h, MNT=512 MINPX=65536, two budgets in one job, n 1,500). Raw **.4160** at
  109.7 tokens/page and **.6207** at 228.7. Compression ahead by **+23.4 pt [+20.9, +26.0]** / **+23.0
  [+20.3, +25.6]** at the trained rate (424 / 73 · 427 / 82) and **+6.6 pt [+4.2, +9.1]** / **+6.1
  [+3.8, +8.6]** at rate 4 (232 / 133 · 216 / 124), p < .001. The 2026-10-20 raw files were handicapped exactly
  as predicted (.4033 → .4160 and .6067 → .6207), so the rate-4 house margin is **+6.6 / +6.1, not +8.0** —
  same sign, same reading, no asterisk left in the deliverable.
- **NEW — one operating point, REPORTED, decides no gate (not an equal-token comparison: the raw side gets
  2.0× the tokens of a rate-8 slot budget).** At 40 pages the raw page at 227.3 tokens/page (.5060) beats the
  finetuned chain at its own trained rate (.419 / .444) by **+8.7 pt [+5.8, +11.6]** (288 / 166) and **+6.2
  [+3.3, +9.2]** (274 / 187), p < .001, n 1,407. Compression's win at 40 pages is a win **per token**, not at a
  comparable prompt size.
- **The 10-page half of the same check (job 199851, verdict `best`).** Calibration: raw .3525 vs compressed
  trained-rate .505 / .523 = **+15.3 pt [+12.2, +18.1]** (334 / 119) and **+17.1 pt [+14.2, +20.0]**
  (346 / 106). Veto row: compressed rate 4 .539 / .545 vs raw .5359 = **+0.4 pt [−2.5, +3.1]** p = .84 and
  **+0.9 pt [−1.9, +3.7]** p = .54 — a TIE at both seeds, n 1,407.
- **Arm A, rate 4, the whole ladder** (rate 4 − rate 8, seed 42 / seed 43; probes on 199323 / 199324). 4-page
  house documents **+3.7 [+1.7, +5.5]** (133 / 78) / **+3.6 [+1.9, +5.5]** (122 / 68), n 1,500 — both clear the
  owner's +3-pt bar. 10 pages **+3.4 [+1.5, +5.5]** p = .001 (clears) / **+2.2 [+0.3, +4.1]** p = .032 (0.8 pt
  under the bar = PROMISING by the law, never a pass and never a fail), n 1,407. 40 pages **−5.0 [−7.1, −2.9]**
  / **−4.7 [−6.8, −2.6]** (LOSS).
- **Arm B, rate 2, the whole ladder** (jobs 199325 / 199563 / 199776 / 199777, all COMPLETED 0:0): house
  **+3.3 [+1.4, +5.3]** / **+5.7 [+3.7, +7.8]**, n 1,500; 10 pages −0.6 [−2.6, +1.4] / +0.1 [−2.1, +2.1]
  (flat at both seeds); 40 pages **−11.1 [−13.3, −8.9]** (65 / 221) / **−12.1 [−14.3, −9.8]** (61 / 231),
  n 1,407. **Gate G1 at 40 pages is closed for BOTH low rates.**
- **At 40 pages the ladder is monotone DOWN**, paired on the same model and the same 1,407 questions: rate 2 −
  rate 4 = **−6.1 pt [−7.9, −4.3]** (seed 42) and **−7.4 pt [−9.4, −5.5]** (seed 43), p < .001. Judge accuracy
  .419 / .444 → .370 / .397 → .309 / .323. (Reported contrast G1b: it decides no arm, no gate.)
- **Gate G2 (the length pattern) is negative in all FOUR readings.** Rate 4: Δ_len_rate = −8.4 pt [−11.1, −5.7]
  p 3.1e−09 (s42) and −6.9 pt [−9.6, −4.2] p 4.7e−07 (s43). Rate 2: −10.5 pt [−13.2, −7.6] (+120 / −259)
  p 7.5e−13 (s42) and −12.2 pt [−15.1, −9.2] (+112 / −268) p 7.2e−16 (s43), n 1,407 each,
  `scripts/longdoc/length_effect.py` (md5 2ef82f2c) `--strip_bucket`, outputs in `expQ/lowrate/length/`.
  **Both known positives pass at both seeds:** campaign longdoc's arm-U dilution recovers +0.0284 and +0.0334
  (bar ±0.1 pt); a file paired with itself gives exactly +0.0000. **G2 is closed for both rates.**
- **The extra slots DO hold more of the page.** Arm M, job 199782, verdict `best`, n **360 pages** paired one by
  one (`scripts/longdoc/recall_pair.py`, md5 ea4a6bcd): page word recall **.697** at the trained rate → **.739
  at rate 4 = +4.1 pt [+1.8, +6.3]** (205 up / 103 down, sign p 6.4e−09); **.734 at rate 2 = +3.7 pt
  [+1.5, +5.9]**. Per source at rate 4: MP-DocVQA **+7.1 [+3.6, +11.0]**, SlideVQA +2.6 [−1.8, +6.7],
  InfographicVQA +2.7 [−1.2, +6.6]. **Known positive EXACT:** the rate-8 pass reproduced the recorded
  `expQ/rebuild/recall/p_docqa.json` on **360 / 360 pages**, +0.000 in every source, 39,140 slots to the unit.
  Health: slots ×1.9927 and ×3.9834 (bars 2.00 ± .02, 3.99 ± .02). **Scope:** the STAGE-2 model
  `expQ/rebuild/P/model` on single 4-page-corpus gold pages — not the finetunes, not 40 pages.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, probes on 199323 / 199324): MP-DocVQA **+7.0** / **+7.8**; InfographicVQA +2.6 / +5.0; SlideVQA
  +1.4 / −2.0. Only MP-DocVQA replicates with the interval above 0 at both seeds.
- **No row of this campaign is an output-truncation artefact.** Answers at the 512-token cap
  (`scripts/longdoc/cell_health.py`, jobs 199744 / 199778 / 199781 / **200344**, CPU): compressed rate 2 3.41 %
  / 2.49 %, rate 4 3.27 % / 1.85 %, trained rate 2.91 % / 2.49 %; the four new raw-page files 3.27 % and 1.99 %
  at 40 pages, 0.40 % and 0.20 % on house documents. All under the law's 5 % bar, at most 0.5 pt apart.
- **Health passes on every landed row.** Slot ratios ×1.9953 / ×1.9954 at rate 4 and ×3.9834 / ×3.9871 at rate 2
  on the answer cells; 1,407 / 1,407 and 1,500 / 1,500 rows judged everywhere; `judge_unparseable` **0**
  everywhere including all four arm-E budgets; **zero** `exceeds --decoder_max_length` in every job log;
  longest decoder prompt of the campaign 19,962 of DML 21,504 (10,077 on the arm-E rows).
- **The price of the extra slots stays inside the owner's 3× bar even at the extreme.** Model time per question
  at 40 pages: 6.09 s at the trained rate → 6.81 s at rate 4 (×1.12) → **8.10 s at rate 2 (×1.33)** at seed 42;
  6.06 → 6.30 → 7.70 (×1.27) at seed 43.
- **Still far from "good enough".** Against the uncompressed decoder at FULL resolution (.824 house / .672 at
  10 pages / .659 at 40), the gap at rate 4 is −13.7 / −14.2 (house), −13.3 / −12.7 (10 pages) and −28.9 /
  −26.2 (40 pages); at rate 2 at 40 pages −35.0 / −33.5. Known positive for that pairing: uncompressed −
  trained-rate control = +24.0 / +21.5 pt at 40 pages, past the ≥ +10 pt the law requires.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts on BOTH long sets. The pre- and post-merge **house** reads are
  identical answer for answer at both seeds (+0.000, n 1,500).
- **One cell of arm E was dropped with its reason:** the third pixel budget the law lists (501,760 px ≈ 490
  tokens/page, the equal-token twin of rate 2) was not run — rate 2 already loses 11.1 / 12.1 pt to the trained
  rate at 40 pages and is flat at 10, so its raw twin cannot change any decision. Saves ≈ 2.5 GPU-h.

**Marked provisional (carried unchanged with the marking the verifier asked for)**
- **provisional: the page content "saturates" at 4 tokens per slot.** Rate 2 − rate 4 on page word recall is
  −0.4 pt [−2.5, +1.6], 128 pages up / 166 down (arm M, n 360). A post-hoc null whose interval is wider than the
  law's 1.2-pt noise band: it bounds the extra content rather than showing there is none. Reading kept: if a
  low-rate chain is ever trained, 4 tokens per slot and not finer.
- **provisional: "the decoder, not the compressor, is the bottleneck".** The ANSWER pattern is settled (gain at
  4 and 10 pages at rate 4, LOSS at 40 at both seeds), and the owner's SECOND pre-registered reading — *a gain
  at 10 pages but a loss at 40 → the decoder must first be trained to read many slots* — is the one the evidence
  supports. The causal half leans on arm M, measured on a DIFFERENT model (`expQ/rebuild/P/model`) and DIFFERENT
  items (single gold pages), never on the finetunes and never at 40 pages.
- **provisional: arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`)** — the rate knob reaches
  the model at every length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789), nothing over the
  decoder limit, affordable. Provisional because every cell is **n 20**. Its 157,440 is a POSITION-ID count
  (max slots × stride 8), under the decoder's 262,144; the largest *prompt* measured is 19,962 tokens.
- **provisional: seed 43's trained-rate twin on the LONG sets is the POST-merge `ctl_P_s43_m2`** (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43` (.5139 / .4442). It matters only on 10 pages, where it
  moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, across the owner's +3-pt bar. Every seed-43 long row
  names its file. (`docs/longread.md:28` records the pre-merge .514; `length_effect` used `ctl_P_s43_m2`.)

**Open — one owner question, nothing running, nothing left to launch under this law.**
- `BLOCKED.md`, one section: *the rate question is answered and the veto fired — what, if anything, gets funded
  next?* Options: **A (recommended, 0 GPU-h)** close the campaign on the tables; **B (≈ 6.7 GPU-h, the whole
  remainder)** run arm T (retrieval: ColQwen2 picks the top 4 / 8 pages, read as slots at the trained rate,
  nothing raw) — the law requires an owner checkpoint before its first cell, and it sits close to the standing
  "no picked-page tricks" rule of 2026-11-18, which is why it is asked and not launched; **C (≈ 60 GPU-h,
  outside this campaign)** train the rate-4 chain anyway for short documents. The ~60 GPU-h half is a choice of
  direction, is NOT auto-acceptable, and is already with the pisco chats as hand-off `ac979a` (updated this wake
  with the veto numbers).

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
| 199851 | E (equal-token, 10 pages) | COMPLETED 0:0, `best` | 1:24:47 (1.88 h over 3) | 2/2 budgets | — | calibration +15.3/+17.1; veto row a TIE |
| 200117 | E (equal-token, 40 pages, rate-8 budget) | COMPLETED 0:0, `best` | 1:16:43 | 1/1 set | — | raw .3269; compression +9.2/+11.7 |
| 200118 | E (equal-token, 40 pages, rate-4 budget) | COMPLETED 0:0, `best` | 1:33:18 | 1/1 set | — | raw .5060; **the veto FIRES**, −13.6/−10.9 |
| 200120 | E (equal-token, 4 pages, both budgets) | COMPLETED 0:0, `best` | 0:37:46 | 2/2 sets | — | homer-016; removes the 2026-10-20 caveat |
| 200344 | H (health round 5, CPU) | COMPLETED 0:0, `best` | 0:03 | 4/4 files | — | at-cap 3.27 / 1.99 / 0.40 / 0.20 % |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings and other chats (199964 the `qv` stage-2 finetune,
  200214-200260 `mm_bench` / `mm_rrk_data`, 200334-200342 the `nested` evals, 198427 a Reranking chat) and to
  the expmon daemon (195708) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED** | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 and 10 pages, LOSS on 40 | nothing |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 pages, flat on 10, heavy LOSS on 40 | nothing |
| H health (5 cells) | nothing | **DONE for every landed row** | nothing |
| M slot-content recall by rate (1) | the rate, on page transcription | **DONE — DECIDED**: recall +4.1 pt at rate 4 | nothing |
| E equal-token raw baseline (4 cells) | the pixel budget of a raw page | **DONE — THE VETO FIRED**: compression wins at the trained rate at every length (+23.4/+23.0, +15.3/+17.1, +9.2/+11.7) and at rate 4 it is +6.6/+6.1, a tie, and −13.6/−10.9 | nothing; the owner question is in `BLOCKED.md` |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | **NOT RUN — owner checkpoint due, ≈ 6.7 GPU-h left** (tool trial 198682 done) | option B of `BLOCKED.md` |
| C missing control reads (2) | new sets for the fp32 control | **NOT RUN — does not fit** | a separate campaign if the owner wants it |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | **NOT RUN — does not fit** | same |

## Law amended this wake (recorded facts only; nothing relaxed)
- Nothing in `CAMPAIGN.md`: no cap raised, no bar moved, no gate changed, no arm opened. The pre-registered
  prediction's two WRONG clauses stay marked in the law as the previous wakes wrote them.
- No new row in `known_issues.md`: no new symptom appeared — all four cells of this wake COMPLETED 0:0 on the
  first attempt with the pinned md5s.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **1 of 3 allowed** (200344, a CPU health cell, 0 GPU-h). Cells used: **23 of 36**. Campaign GPU
  cells in flight: **0**. Disk 4.4 T free against the 200 G floor.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates -X` over all 23 campaign job ids, re-derived
  this wake, not carried): **45.28 consumed** of the 52 ceiling, **≈ 6.7 left**, none committed. The three cells
  of this wake cost 3.46 GPU-h against the 4.4 projected (all three landed on the FIRST attempt — no gpu-be
  preemption for the first time in the campaign).
- **Authority for the one launch.** A CPU health cell of the listed arm H, under the pre-authorised row "a grid
  cell of a listed arm is missing". No GPU, no owner checkpoint owed.
- **No code was written or changed this wake**, so no `--after-commit` was owed and no new `CODEREVIEW.md` is
  due. md5s as printed by the three jobs' own logs, identical to the campaign pin: `eval_rate.sbatch` 45f94e82,
  `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `model.py` 2a1cc007,
  `mm_collator.py` 5a8bb256; `paired_judge.py` b1b5135d, `cell_health.py` 981c0764.
- **Verifier.** The four claims the last pass marked `provisional:` are carried above with that marking. One of
  them — the +8.0 pt house row whose raw file carried no `max_new_tokens` — is now **retired**: job 200120
  re-read both house budgets in the campaign's own MNT=512 / MINPX=65536 regime, giving +6.6 / +6.1 pt, so the
  claim no longer rests on a 2026-10-20 file. The `ALERT` on disk quotes that older pass.
- **Where arm E's results land.** `eval_mm_4b.sh` sends every `MODE=base` result to the shared
  `expQ/base_qwen35_4b/eval/` (a "never" path, its own behaviour). All four new files carry the
  `_minpx65536_…_mnt512_` infixes, which no recorded file of that directory uses, so nothing recorded was
  overwritten. Side effect, gripe `e2119a5d` (+1 this wake): the brief's "new result files of THIS campaign"
  printed `(none)` because the job-id filter only looks under the run's outdir.
- Deliverable `docs/lowrate_inference.md` rewritten (not appended): new status, section 5 item 1, the
  equal-token paragraph of section 6, a complete section 7 (the veto) and a new section 8 (the one decision
  left). `expmon display --exp lowrate` refreshed (23 rows).
- Journal: +1 on `e2119a5d` (brief misses result files written outside the run's outdir) and on `af99bb93`
  (10 `paired_judge.py` runs by hand this wake, ~40 numbers retyped into probes, verdicts, STATE and tables;
  ask: `expmon pair <jidA> <jidB> --metric judge`).
- News posted to the project's other campaigns (`n777b13`): compression beats an equal-token shrunken page only
  at the trained rate.

## Blockers / needs the owner
- **One open question, `BLOCKED.md`:** what, if anything, gets funded next — A close (recommended, 0 GPU-h),
  B arm T retrieval (≈ 6.7 GPU-h, needs the law's owner checkpoint), C the ≈ 60 GPU-h rate-4 chain. Until it is
  answered, `NEXT` is `waiting-owner`: nothing else in this law is left to launch or decide.
