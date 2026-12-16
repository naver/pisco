# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 — 2026-12-16 17:56. **The owner's REQUEST was executed and the last cell is running.** The REQUEST of
17:48 (standing auto-accept of this wake's own recommendation, option A of `BLOCKED.md`) returned the cheap
raw-page check: it was launched as **job 199851**, RUNNING on homer-010 since 17:54, one job, two pixel
budgets, ≈ 2.7 GPU-h projected. `REQUEST` deleted, the question removed from `BLOCKED.md`, which now holds no
open question. Also this wake, 0 GPU-h: the four confidence intervals the verifier could not find in the grid
were recomputed from the finished files and recorded as probes, so arm A's ladder is now fully backed.
19 of 36 cells; **39.94 of 52 GPU-hours** measured over every attempt (29 attempts, `sacct --duplicates`).

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ is the SAME model and the SAME questions read at a lower rate minus its own trained rate
of 8 tokens per slot; judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval +
exact McNemar; `scripts/paired_judge.py`, md5 b1b5135d)

- **Arm A, rate 4, the whole ladder — now backed in the grid, interval by interval** (rate 4 − rate 8, seed 42
  / seed 43). 4-page house documents **+3.7 [+1.7, +5.5]**, McNemar 133 / 78, p < .001 / **+3.6 [+1.9, +5.5]**,
  122 / 68, p < .001, n 1,500 — both clear the owner's +3-pt bar. 10-page documents **+3.4 [+1.5, +5.5]**,
  126 / 78, p = .001 (clears) / **+2.2 [+0.3, +4.1]**, 114 / 83, p = .032 (0.8 pt under the bar = PROMISING by
  the law, never a pass and never a fail), n 1,407. 40-page documents **−5.0 [−7.1, −2.9]** / **−4.7
  [−6.8, −2.6]** (LOSS). The four house / 10-page intervals were recomputed this wake with
  `python3 scripts/paired_judge.py` on the finished files (login-node stdlib, hard rule 10) and recorded as
  probes `d_house_lo/hi`, `d_p10_lo/hi`, `d_*_mcn_p/a/b`, `n_house`, `n_p10` on jobs **199323 / 199324**; they
  reproduce the point values already in the grid exactly. Files paired: `expQ/lowrate/m_s4X/eval/…_r4_…` against
  `expQ/longread/ctl_P_s42/eval/…` (pre-merge, licensed by arm S) and `ctl_P_s43_m2/eval/…` (post-merge).
- **Four times the slots (2 tokens per slot) LOSES heavily on 40-page documents, at BOTH seeds.** Seed 42:
  judge **.3085 vs .4193 = −11.1 pt [−13.3, −8.9]**, McNemar 65 / 221, p < .001, n 1,407 (job 199776, verdict
  `best`, COMPLETED 0:0 first attempt, 4:04:24). Seed 43: **.3234 vs .4442 = −12.1 pt [−14.3, −9.8]**,
  McNemar 61 / 231, p < .001, n 1,407 (job 199777, COMPLETED 0:0, 3:56:11; twin `ctl_P_s43_m2`). **Gate G1 at
  40 pages is closed for BOTH low rates.**
- **At 40 pages the ladder is monotone DOWN** — paired on the same model and the same 1,407 questions, so
  these are tests, not subtractions: rate 2 − rate 4 = **−6.1 pt [−7.9, −4.3]** (seed 42) and **−7.4 pt
  [−9.4, −5.5]** (seed 43), both p < .001. Judge accuracy: trained rate .419 / .444 → twice the slots
  .370 / .397 → four times the slots .309 / .323. (Reported contrast G1b of the law: it decides no arm, no gate.)
- **Gate G2 (the length pattern) is negative in all FOUR readings.** Rate 4: Δ_len_rate = −8.4 pt
  [−11.1, −5.7], sign p 3.1e−09 (seed 42) and −6.9 pt [−9.6, −4.2], p 4.7e−07 (seed 43). Rate 2:
  **−10.5 pt [−13.2, −7.6]**, non-zero +120 / −259, sign p 7.5e−13 (seed 42) and **−12.2 pt [−15.1, −9.2]**,
  +112 / −268, sign p 7.2e−16 (seed 43), n 1,407 each, `scripts/longdoc/length_effect.py` (md5 2ef82f2c)
  `--strip_bucket`, outputs in `expQ/lowrate/length/`. **Both known-positive controls pass at both seeds:**
  campaign longdoc's arm-U dilution recovers **+0.0284** (recorded +0.02843) and **+0.0334** (recorded
  +0.03340), bar ±0.1 pt; a file paired with itself gives exactly **+0.0000**. **G2 is closed for both rates.**
- **Arm B, rate 2, the whole ladder** (jobs 199325 / 199563 / 199776 / 199777, all COMPLETED 0:0): house
  documents **+3.3 [+1.4, +5.3]** / **+5.7 [+3.7, +7.8]**, n 1,500; 10 pages −0.6 [−2.6, +1.4] / +0.1
  [−2.1, +2.1], n 1,407 (flat at both seeds); 40 pages **−11.1** / **−12.1** (LOSS).
- **Twice the slots is the better low rate on LONG documents**: rate 2 − rate 4 = −6.1 and −7.4 pt at 40 pages
  (both seeds, CI wholly below 0). At 10 pages the same contrast reads −4.1 [−6.0, −2.1] (seed 42) and
  *provisional:* −2.1 [−3.9, −0.4] (seed 43) — the seed-43 figure sits inside the law's own 10-page
  read-to-read envelope (+0.9 pt [−0.3, +2.2]) with a CI bound of −0.4, so only the 40-page half is settled.
  On 4-page house documents the two seeds disagree in sign (−0.3 [−1.9, +1.4] p = .76 at seed 42; +2.1
  [+0.4, +3.8] p = .016 at seed 43, n 1,500) — no consistent short-document difference.
- **The extra slots DO hold more of the page.** Arm M, job 199782, verdict `best`, n **360 pages** paired one
  by one (`scripts/longdoc/recall_pair.py`, md5 ea4a6bcd): page word recall **.697** at the trained rate →
  **.739 at rate 4 = +4.1 pt [+1.8, +6.3]**, 205 pages better / 103 worse, sign p 6.4e−09; **.734 at rate 2 =
  +3.7 pt [+1.5, +5.9]**, 199 / 112, p 9.2e−07. Per source at rate 4: MP-DocVQA **+7.1 [+3.6, +11.0]**
  p 1.5e−10, SlideVQA +2.6 [−1.8, +6.7], InfographicVQA +2.7 [−1.2, +6.6] — the same ordering as the answer
  gains. **Known positive EXACT:** the rate-8 pass reproduced the recorded `expQ/rebuild/recall/p_docqa.json`
  (job 194828, 2026-12-02, other node, pre-merge code) on **360 / 360 pages**, +0.000 [+0.000, +0.000] in every
  source, .529 / .782 / .781, 198 answers found, 39,140 slots to the unit. Health: slots 39,140 → 77,994
  (**×1.9927**) → 155,910 (**×3.9834**), bars 2.00 ± .02 and 3.99 ± .02; 360 / 360 pages rebuilt at every rate.
  **Scope:** measured on the STAGE-2 model `expQ/rebuild/P/model` (page transcription is a stage-2 task) and on
  single 4-page-corpus gold pages — not on the finetunes and not on 40-page documents.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, probes on 199323 / 199324): MP-DocVQA (dense printed pages) **+7.0** / **+7.8**; InfographicVQA
  +2.6 / +5.0; SlideVQA +1.4 / −2.0. Only MP-DocVQA replicates with the interval above 0 at both seeds.
- **The 40-page loss is not a truncation artefact at any rate or seed.** Answers at the 512-token cap
  (`scripts/longdoc/cell_health.py`, jobs 199744 / 199778 / 199781, CPU): rate 2 **3.41 %** (seed 42) and
  **2.49 %** (seed 43) against the trained-rate twins' **2.91 %** / **2.49 %**; rate 4 3.27 % / 1.85 %. All
  under the law's 5 % bar and at most 0.5 pt apart. This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slot ratios ×1.9953 / ×1.9954 at rate 4 and ×3.9834 / ×3.9871 at
  rate 2 on the answer cells (law bars 2.00 ± .02 and 3.99 ± .02; the 40-page rate-2 rows read 26,941,595 slots
  against the twin's 6,757,206 = 19,148 per question); 1,407 / 1,407 and 1,500 / 1,500 rows judged everywhere;
  `judge_unparseable` 0 everywhere; **zero** `exceeds --decoder_max_length` in every job log (positive control
  on 199776's log); longest decoder prompt of the campaign 19,962 of DML 21,504.
- **The price of the extra slots stays inside the owner's 3× bar even at the extreme.** Model time per
  question at 40 pages: 6.09 s at the trained rate → 6.81 s at rate 4 (×1.12) → **8.10 s at rate 2 (×1.33)**
  at seed 42, and 6.06 → 6.30 → 7.70 (×1.27) at seed 43.
- **Still far from "good enough".** Against the uncompressed decoder (.659 on the same 1,407 questions), the
  40-page gap is −24.0 / −21.5 pt at the trained rate, −28.9 / −26.2 at rate 4 and **−35.0 / −33.5 at rate 2**.
  Known-positive for the pairing on that set: uncompressed − trained-rate control = +24.0 / +21.5 pt, past the
  ≥ +10 pt the law requires.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts on BOTH long sets. The pre- and post-merge **house** reads
  are identical answer for answer at both seeds (+0.000, n 1,500), so a house row pairs the same against either.

**Marked provisional (the verifier's four, carried with the marking it asked for)**
- **provisional: the page content "saturates" at 4 tokens per slot.** Rate 2 − rate 4 on page word recall is
  −0.4 pt [−2.5, +1.6], 128 pages up / 166 down (arm M, n 360). It is a post-hoc null whose interval is wider
  than the law's 1.2-pt noise band, so it bounds the extra content rather than showing there is none. The
  recall-UP half of the same cell is fully backed (above). Reading kept: if a low-rate chain is ever trained,
  4 tokens per slot and not finer.
- **provisional: "the decoder, not the compressor, is the bottleneck".** The ANSWER pattern is settled (gain
  on 4- and 10-page sets at rate 4, LOSS at 40 pages at both seeds), and the owner's SECOND pre-registered
  reading — *a gain at 10 pages but a loss at 40 → the decoder must first be trained to read many slots* — is
  the one the evidence supports. The causal half leans on arm M, which measured a DIFFERENT model (the stage-2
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

**Open, and running — ONE cell.**
- **job 199851, arm E, the equal-token raw-page baseline** (cell 19 of 36). RUNNING on homer-010 since
  2026-12-16 17:54. Uncompressed decoder (`MODE=base`, Qwen3.5-4B), `eval_data/longdoc_pages_1500_p10`
  (1,407 questions, 10 pages each, `TOPK=1000 CML=1024 MNT=512`), TWO pixel budgets in order: **125,952 px**
  (≈ 123 visual tokens per page = a page's slots at the TRAINED rate) then **251,904 px** (≈ 246 = a page's
  slots at rate 4). Reading fixed by the law BEFORE the cell ran: calibrate on the 125,952 row first — if the
  raw page already beats today's compressed rate-8 read there, arm E says nothing about the rate and vetoes
  nothing; otherwise, if compressed at rate 4 does not beat the raw page at 251,904 px, a model trained at
  rate 4 is not worth proposing whatever arms A / B gained. Outputs, both NEW names, nothing recorded touched:
  `expQ/base_qwen35_4b/eval/mm_docqa_base_k1000_px125952_minpx65536_cml1024_mnt512_longdoc_pages_1500_p10.json`
  and its `_px251904_minpx65536_` twin.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | COMPLETED 0:0, `best` | 3:33:53 (12.13 h over 6 attempts) | 3/3 sets | — | 40-page LOSS −5.0 pt; CIs probed this wake |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (8.56 h over 5) | 3/3 sets | — | 40-page LOSS −4.7 pt; CIs probed this wake |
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
| 199782 | M (slot content by rate) | COMPLETED 0:0, `best` | 4:16:38 | 3/3 passes | — | recall +4.1 pt at rate 4; homer-010, ONE attempt |
| **199851** | **E (equal-token raw pages, 10 pages)** | **RUNNING** | 3:09 at 17:57 | 0/2 budgets | ≈ 2.7 h | **launched this wake on the owner REQUEST; homer-010** |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings and other chats (199780 a qmem `eval_qr` cell, 199816 a
  depth probe, 199834-199847 `mm_bench`, 199841 `targets.sbatch`, 198427 a Reranking chat) and to the expmon
  daemon (195708) — all untouched.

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
| E equal-token raw baseline (3) | the pixel budget of a raw page | **1 of 3 RUNNING (job 199851, 10 pages, 2 budgets)** | when it lands: calibrate on the 125,952-px row, then read the veto; the 40-page half (≈ 3 h) is NOT funded |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | **NOT RUN — does not fit** (tool trial 198682 done) | a separate campaign if the owner wants it |
| C missing control reads (2) | new sets for the fp32 control | **NOT RUN — does not fit** | same |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | **NOT RUN — does not fit** | same |

## Law amended this wake (recorded facts only; nothing relaxed)
- Nothing. `CAMPAIGN.md` is unchanged; no cap raised, no bar moved, no gate changed, no arm opened. One row was
  added to `known_issues.md`: a BLOCKED.md recommendation must spell the launch line the law's "GPU cells"
  rule requires, node exclude included (see below).

## Health evidence this wake (numbers, not adjectives)
- Submissions: **1 of 3 allowed** (job 199851). Cells used: **19 of 36**. Campaign GPU cells in flight: **1 of
  the 3 the law allows**. Free GPUs at launch: 38; disk 4.7 T free against the 200 G floor.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates` on all 18 finished job ids, 29 attempts,
  1 A100 per GPU cell): **39.94 consumed** of the 52 ceiling, **≈ 12.1 left**; job 199851 is projected at
  ≈ 2.7, leaving ≈ 9.4. Arms T and C (≈ 14 h) still do not fit.
- **The owner REQUEST of 2026-12-16 17:48 was executed and deleted.** It returned this wake's own
  recommendation (option A) under the standing auto-accept rule: it weakens no judge, guard or rule, trains
  nothing, is undone by deleting two files, and costs ≈ 2.7 GPU-h, under `CAMP_AUTO_ACCEPT_GPU_H=5`. The
  question was removed from `BLOCKED.md`, which now states that no question is open.
- **ONE recorded deviation from the recommended command.** The command written into `BLOCKED.md` omitted the
  node exclude that `CAMPAIGN.md` ("GPU cells") makes mandatory for every GPU cell of this campaign, and a
  dry-run showed `exclude=-`. It was added — `--exclude=homer-[005-009],homer-[011-014],homer-017,homer-019` —
  because it is the law's own requirement, it only NARROWS where the job may land, and homer-005-009 is
  precisely where image answers move. Every other token of the command is as written. Dry-run before submit
  confirmed `partition=gpu-be exclude=homer-[005-009],homer-[011-014],homer-017,homer-019 time=8:15:00`.
- **Pricing basis, as the law now requires in every option row:** job 192287 ran **1:21:47** for the same
  model, mode and set at full resolution (verified this wake with `sacct -j 192287 --duplicates`), × 2 passes
  = 2.7 GPU-h; `--time 8:15:00` is that wall × 3. The real wall should be lower (these pages carry 1/8 and 1/4
  of the pixels).
- **Verifier pass of 2026-12-16 17:18 (VERIFY.md): 17 claims, 12 supported, 5 provisional, 0 unsupported.**
  Addressed this wake: arm A's ladder was the one whose confidence intervals sat in no probe, verdict or saved
  output — they were recomputed from the finished JSONs with `python3 scripts/paired_judge.py` (0 GPU-h, login
  stdlib, hard rule 10) and recorded as probes on 199323 / 199324, so the grid now backs them: house +3.7
  [+1.7,+5.5] 133/78 and +3.6 [+1.9,+5.5] 122/68 (n 1,500); 10 pages +3.4 [+1.5,+5.5] 126/78 and +2.2
  [+0.3,+4.1] 114/83 (n 1,407). The other four stay marked `provisional:` above, in their own block. The ALERT
  still on disk quotes the OLDER pass of 2026-12-15 23:48 ("1 claim not backed"); that claim is among the four.
- **No code was written or changed this wake**, so no `--after-commit` was owed and no new `CODEREVIEW.md` is
  due. Pinned md5s verified by hand against the job log, `git status --porcelain` clean on each:
  `eval_rate.sbatch` 45f94e82, `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py`
  02bc8748, `paired_judge.py` b1b5135d, `model.py` 2a1cc007, `mm_collator.py` 5a8bb256; git 256081d.
- **Where arm E's results land, recorded so nobody looks in the wrong dir.** `eval_mm_4b.sh` sends every
  `MODE=base` result to the shared `expQ/base_qwen35_4b/eval/`, not to `expQ/lowrate/**`. That is the launcher's
  own behaviour (a "never" path: run it, never edit it), the law's arm E is written around it, and both file
  names carry `px125952` / `px251904`, which no other campaign uses — so nothing recorded can be overwritten.
- Deliverable `docs/lowrate_inference.md` rewritten (not appended): the status line, §5 item 1 and §7 now say
  the veto cell is RUNNING, with the two budgets as a table and the law's two-branch reading spelled out.
  `expmon display --exp lowrate` refreshed.

## Blockers / needs the owner
- **None right now.** `BLOCKED.md` holds no open question. The one question that was there came back as the
  REQUEST executed above.
- **Next time the owner is needed:** when job 199851 lands, the law's close-out question goes to the owner ONCE,
  with the complete tables — *is a chain TRAINED at 4 tokens per slot worth ≈ 60 GPU-h?* That half is a choice
  of direction, is NOT auto-acceptable, and is already with the pisco chats as hand-off `ac979a`.
