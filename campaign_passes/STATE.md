# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 16 · 2026-12-29 17:45 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the campaign's question got its answer on documents

The wait written last wake (`wake-when job:208588`) ended with the job COMPLETED 0:0. **Both deciding answer reads
are now in, and pooled over the two seeds a second pass of page pretraining is worth +2.08 pt of judge accuracy on
the 5,000 document questions — above the owner's +1.0-pt bar, with both seeds positive.** The wake's single allowed
submission went to the **seed-42 guard read** (job 208589, six house sets in one job, RUNNING on homer-016 since
17:33). No code was written or edited, no job was killed, nothing was touched outside `expQ/passes/**`,
`campaign_passes/**` and `docs/passes_results.md`.

**The gate is NOT passed yet.** The law fails gate 2 if any guard set loses ≥ 1 pt with its CI wholly below 0
(`CAMPAIGN.md:50`). Two guard reads are outstanding — seed 42 is running, seed 43 is the next submission.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **THE DECIDING NUMBER, POOLED OVER BOTH SEEDS: +2.08 pt** (`expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  0 GPU-h, built from jobs 208587 / 208588 against 206673 / 206773). Judge accuracy on the 5,000 document questions
  of `eval_data/mm_docqa_5000_bal_1m`, 10,000 question-seed pairs (each seed against its own control finetune):
  two passes **.687** against one pass **.667** = **+2.08 pt [+1.37, +2.83]**, paired SE 0.38, **844 won / 636
  lost**, McNemar p < 0.001. Self-check: (844 − 636)/10,000 = +2.08 pt, exactly the printed figure.
  **Against the owner's bar (2026-12-28: pooled ≥ +1.0 pt AND both seeds above 0): CLEARED** — seeds +2.64 and
  +1.52. Against the **+2.0-pt** reading the law also asks for: cleared by 0.08 pt, a margin one seed's luck could
  have removed.
- **SEED 43'S DECIDING READ: +1.52 pt** (job 208588, COMPLETED 0:0 01:25:06 homer-011 = 1.42 GPU-h;
  `expQ/passes/gate2_s43_A_minus_D_5000.txt`). `ft_A_s43` **.6836** against `ctl_D_s43` **.6684** =
  **+1.52 pt [+0.48, +2.60]**, SE 0.55, **420 won / 344 lost of 5,000**, McNemar p 0.007.
- **SEED 42'S DECIDING READ: +2.64 pt** (job 208587, 1.40 GPU-h; `expQ/passes/gate2_s42_A_minus_D_5000.txt`).
  `ft_A_s42` **.6912** against `ctl_D_s42` **.6648** = **+2.64 pt [+1.59, +3.69]**, SE 0.53, **424 won / 292 lost**,
  McNemar p 0.000.
- **COMPRESSION IS HELD EXACTLY CONSTANT IN ALL FOUR READS**: 2,141,991 `<MEM>` slots over the same 20,000 pages =
  **107.10 slots per page at 8 tokens per slot**, identical to the decimal in the arm's and the control's files at
  both seeds (`gate2_s42_read_health_208587.txt`, `gate2_s43_read_health_208588.txt`). None of the gain is bought
  with more slots.
- **THE SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`expQ/passes/gate2_pooled_splits.txt`): older
  questions (gating + held-out, n 3,730) **+3.49 pt [+2.23, +4.72]**, new questions (n 6,270) **+1.24 pt
  [+0.30, +2.12]**. Inside the old half: the 1,500 gating questions ×2 seeds **+3.43 pt**, the 365 held-out ×2
  **+3.70 pt**. The gain is about three times larger on the questions earlier campaigns read on, and the new
  questions still gain. Per seed: old/new = +4.34 / +1.63 (s42) and +2.63 / +0.86 (s43).
- **Per source, pooled — reporting and deciding nothing** (one source was measured swinging 1.8 pt between two seeds
  of one recipe, `expQ/passes/armC_seed_spread_5000.txt`): infographics **+3.45 pt [+2.01, +4.95]** (n 3,334),
  scanned document pages **+1.89 [+0.57, +3.15]** (n 3,332), slides **+0.90 [−0.15, +1.98]** (n 3,334). **Which
  source carries the gain is not stable across seeds**: infographics at seed 42 (+5.52), scanned pages at seed 43
  (+2.34).
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on these 5,000 questions
  (`expQ/passes/gate2_s42_gap_to_uncompressed.txt`, `gate2_s43_gap_to_uncompressed.txt`): uncompressed .817 against
  the arm's .691 (s42) and .684 (s43) = +12.6 pt [+11.4, +13.8] and +13.3 pt [+12.2, +14.5]; against the controls it
  was +15.2 and +14.8. The owner's "good enough" bar is within 2 pt, so a second pass closes about an eighth of the
  remaining distance, measured at both seeds.
- **BOTH DECIDING READS ARE HEALTHY ON EVERY LINE** (`gate2_s42_read_health_208587.txt`,
  `gate2_s43_read_health_208588.txt`): 5,000 of 5,000 judged, `unparseable` 0, no judge value missing, 0 `exceeds` /
  traceback / out-of-memory / CUDA error in either log, longest answer 1,037 (s42) and 1,202 (s43) characters against
  a 512-token cap (0.00% and 0.02% over 1,200 chars, bar ≤ 5%), judge prompt `rubric` and model `Qwen/Qwen3-8B` on
  all four files. **The files pair:** the six eval-code md5s printed by 208588 equal 206773's line for line (`diff`
  of the two blocks: no output), as 208587's equal 206673's.
- **ARM A'S TWO FINETUNES ARE TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (`CAMPAIGN.md:40`): seed 42 job 208419
  COMPLETED 0:0 11:09:37 = 11.16 GPU-h, seed 43 job 208456 COMPLETED 0:0 10:58:33 = 10.98 GPU-h; each 437 of 437
  optimizer steps, `trainer_state` epoch exactly 1.0, **27,968 of 28,000 rows**, config check **3 differences,
  0 unexpected**, 0 NaN / 0 inf in the 43 logged loss points, 0 traceback / OOM / CUDA error, gradient norm never 0,
  one segment each (`expQ/passes/ft_A_s42_health_208419.txt`, `ft_A_s43_health_208456.txt`).
- **Both finetunes sit below their control's training loss — health only, deciding nothing** (owner's rule: a loss
  is not a task score). Seed 42 against control 199247: last-10 mean **0.3651 vs 0.3848**, final `train_loss`
  **0.3814 vs 0.4061**. Seed 43 against 199248: **0.3713 vs 0.3892** and **0.3779 vs 0.4046**.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: **.794** against **.749** = **+4.5 pt [+2.3, +6.7]**, 210 better /
  88 worse, sign test p 1.2e-12. Per source: infographics +5.4, scanned pages +4.3, slides +3.9.
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better /
  13 worse, sign p 1.3e-14. (No test compares this delta with the +4.5 on the gold pages: different page sets,
  different baselines.)
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own rebuild file paired
  against itself gives **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages;
  the law lists these as "reported, deciding nothing"): numbers with both neighbours in order **44.9 → 52.8 =
  +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5 [+0.8, +6.2]; numbers with their label words
  beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2 [+4.2, +8.3]. Shuffle floors stay far below both
  models (7.1% control / 7.7% arm). **This is NOT a comparison with the first-shot dataset's +5.9 pt** on the same
  reading: consecutive steps of one chain measured from different baselines, no test run between the two
  differences (`known_issues.md` carries the row).
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no
  preemption; `expQ/passes/armA_health_206620.txt`): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978 steps,
  final epoch exactly 2.0); 0 NaN / 0 inf in 527 logged points; 0 OOM; 0 traceback; config check **1 difference,
  0 unexpected** (`num_train_epochs` 1 → 2, the arm's one knob); saved `config.json` content-identical to the
  control's.
- **The realised task mix equals the control's to 0.1 pt on all five tasks** (`expQ/passes/armA_taskmix_pooled.txt`,
  which carries its script verbatim): text 51.8 / 51.7, page rebuild 20.7 / 20.8, describe 13.7 / 13.7, find
  9.1 / 9.2, continuation 4.6 / 4.6. No unlisted second difference.
- **THE FINETUNE RECIPE WAS PROVEN TO RUN FROM THE TWO-PASS MODEL BEFORE IT WAS PAID FOR** (job 208399, 20-step
  smoke, 0.59 GPU-h, plumbing only): 20 of 20 steps at 87.45 s/step, loss 0.4822 → 0.4676, 0 NaN, 0 OOM, model
  written, config check 4 differences / 0 unexpected (the law's three plus the smoke's own step cap).
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773,
  1.43 GPU-h each): one-pass control finetunes on the 5,000 document questions, **.6648** (seed 42) and **.6684**
  (seed 43); 5,000/5,000 judged, 0 unparseable, 0 `exceeds`; the 1,500 gating rows inside the 5,000 give back each
  model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive uncompressed
  minus control = **+15.2 pt** and **+14.8 pt**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5, [−0.6, +1.3], 307 won / 289 lost, McNemar p 0.486. The pooled
  +2.08 pt is five times that spread.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order, previous set 39.0% → first-shot set 44.9%
  = **+5.9 pt [+2.8, +9.1]** (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor 6.0 / 6.2 /
  7.2% (bar ≤ 10); plumbing printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`,
  360 gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95), over 239 steps held near 3.1e-6
  against a 3e-5 peak.

**Open, and running**

- **GATE 2'S GUARDS, READ 1 OF 2 IS RUNNING: job 208589** — `expQ/passes/ft_A_s42/model` on the six house sets the
  control finetune was read on, in ONE job, in the law's order: house documents `mm_docqa_1500_1m` (1,500 Q),
  photographs `mm_naturalqa_1500` (1,500), held-out documents `heldout_docs_1m` (365), held-out charts
  `heldout_charts_1m` (500), then `CML=4096` text `text_mrqa_ood_1500` (1,500), then `TOPK=10` HotpotQA
  `text_hotpotqa_1500` (1,500). RUNNING on homer-016 since 17:33, `--time 2:15:00`, expected ~1 h 50 min.
  It pairs file for file against `expQ/firstshot/ft_D_s42/eval/` (all six files on disk).
- **The seed-43 guard read is the next submission.** A guard losing ≥ 1 pt with its CI wholly below 0 fails gate 2
  whatever the documents say — in the earlier first-shot campaign HotpotQA at 10 paragraphs lost 2.5 / 2.4 pt with
  its CI wholly below 0 at both seeds.
- **Gate 1(ii), the no-finetune answer read**, stays a report (1.3 GPU-h) behind the two guard reads.
- **Arm B (four passes) is behind the law's single owner checkpoint** and is not reachable before gate 2 is complete
  at both seeds with its guards.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208589 | **gate 2, guards, seed 42** | RUNNING | since 2026-12-29 17:33 | 6 house sets in one job | `--time 2:15:00`; eight eval-code md5s equal control read 199747's |
| 208588 | **gate 2, deciding read, seed 43** | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt [+0.48, +2.60]** over its control |
| 208587 | **gate 2, deciding read, seed 42** | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt [+1.59, +3.69]** over its control |
| 208456 | **A-ft, FULL finetune, seed 43** | COMPLETED 0:0 | 10:58:33 | 437/437 steps = 27,968 rows = 1.0 epoch | verdict `best`, 10.98 GPU-h, health passes on every line |
| 208419 | **A-ft, FULL finetune, seed 42** | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows = 1.0 epoch | verdict `best`, 11.16 GPU-h, health passes on every line |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps, 0 NaN, cfg 4 diffs / 0 unexpected | verdict `best`, 0.59 GPU-h, plumbing only |
| 208321 | **A, gate 1(i): page rebuild** | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out dense pages written | verdict `best`, 2.23 GPU-h; +4.5 pt gold, +12.7 pt held-out, null 0.0 |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs run under the label `textonly` (207830, an `eval_seq` read) or none (the expmon
daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED** (208321) | none left on the stage-2 cell itself |
| **A-ft. seed 42** | **TRAINED** (208419); **deciding read +2.64 pt** (208587) | its six house sets are reading (208589) |
| **A-ft. seed 43** | **TRAINED** (208456); **deciding read +1.52 pt** (208588) | its six house sets — the next submission |
| **gate 2, the decision** | **documents side CLEARED: +2.08 pt pooled, both seeds positive**; guards outstanding | verdict only when both guard reads are paired; a guard losing ≥ 1 pt with its CI wholly below 0 fails it |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, behind the guard reads |
| **B. four passes** | behind the single owner checkpoint | reachable only once gate 2 is complete with its guards |

## The submission order from here, and why
With `CAMP_MAX_SUBMIT_PER_WAKE=1` a `--dependency afterok` chain buys nothing (each job in a chain is its own
submission), so it is one submission per wake: **seed-43's six house sets** (next) → gate 1(ii) as a report. Each
read is launched exactly as the control's (`scripts/longdoc/eval_seq.sbatch`, `MNT=512 PX=1003520`, the same six
sets in the same order, `CML=4096` before the MRQA set and `TOPK=10` before HotpotQA, `--exclude` identical to
jobs 199747/199748), with the eval-code md5s compared before anything is paid for.

**When both guard reads are in, gate 2 is decided at 0 GPU-h**: pair each of the six sets against
`expQ/firstshot/ft_D_s<seed>/eval/` with `scripts/paired_judge.py` (arm file FIRST, `known_issues.md` row 92), read
the guard rule, and — if no guard loses — write the campaign's answer and the owner checkpoint for arm B.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`, and it went to 208589, the seed-42 guard read: the first of the two reads that still
stand between a positive documents number and a gate-2 verdict.

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 208588 COMPLETED 0:0 01:25:06 homer-011.
- 208588: `unparseable: 0` in the log's own summary; 5,000 records all carrying a `judge` value; `grep -ci`
  exceeds / Traceback / "out of memory" / "CUDA error" all 0; longest prediction 1,202 characters, 1 of 5,000 over
  1,200; `mems_used` 2,141,991 over 20,000 `n_images`.
- **Pairing checked BEFORE the submission, 0 GPU-h** (`CAMPAIGN.md:32`): `diff` of 208588's six md5 lines against
  206773's prints nothing; and the EIGHT checksums the guard read depends on were recomputed this wake and equal
  control read 199747's exactly — `a0a2a212` eval_seq.sbatch, `900ddc3e` eval_mnt.sbatch, `b46cb720` eval_mm_4b.sh,
  `ef3c2b35` eval_mm_docqa.py, `02bc8748` judge_mm_docqa.py, `b1b5135d` paired_judge.py, `2a1cc007` model.py,
  `5a8bb256` mm_collator.py. No control re-read is needed.
- All six control eval files exist for both seeds under `expQ/firstshot/ft_D_s42/eval/` and `ft_D_s43/eval/`.
- `expmon launch --dry-run` before the real submission printed `partition=gpu-be exclude=homer-[005-009],
  homer-[011-014],homer-017,homer-019 time=2:15:00` — the control reads' own exclusion; `--time 2:15:00` =
  the control six-set wall 1:47:26 (job 199748) × 1.25.
- 208589 confirmed RUNNING on homer-016 eight seconds after submission.
- Capacity at wake time: 71 free GPUs, 2.0 T free under the project root (floor 200 G).
- Inline analysis ran on the frontend only where `known_issues.md` rows 111 / 115 permit it (stdlib-only, seconds):
  `paired_judge.py` four times (6 s each) and one split script. **Its known positive:** the same split script run on
  the SEED-42 files reproduces the recorded `gate2_s42_splits.txt` point estimates, SEs and won/lost counts exactly
  (+2.64 pt, 424 / 292; bootstrap intervals jitter ±0.2 pt on a different draw). The pooled file's own check:
  (844 − 636)/10,000 = +2.08 pt = the printed diff.

## Spend
- **97.7 GPU-h of 200 finished over 14 runs** — `expmon campaign report`'s own accounting, 2026-12-29 17:45.
  About **1.9 h in flight** (208589). **14 cells of `CAMP_MAX_CELLS=26`**; **1 submission this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's full decision: ~1.9 for the seed-43 guard read and 1.3 for the no-finetune report →
  ≈ **103 GPU-h**, inside the ~106 the law budgeted for arm A plus gate 0's 2.5 and arm C's 3.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208589), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- No GPU compute ran inside the wake; every reading quoted here comes from a job's own log or an artifact on disk.
- **A junk ledger line was written by mistake**: `expmon note -j 208590 "x"`, a leftover test fragment, landed in
  `EXPERIMENTS.md` as `- 2026-12-29 17:33 [job 208590] x` and cannot be removed (`known_issues.md` row 110 already
  names this trap; this wake repeated it). Job 208590 is not this campaign's job and nothing was submitted for it.
- Files written: `expQ/passes/gate2_s43_read_health_208588.txt`, `gate2_s43_A_minus_D_5000.txt`,
  `gate2_s43_splits.txt`, `gate2_s43_gap_to_uncompressed.txt`, `gate2_pooled_A_minus_D_10000.txt`,
  `gate2_pooled_splits.txt`, `pool_A_docs5000.json`, `pool_D_docs5000.json` (all new);
  `docs/passes_results.md` (header and section 4 rewritten whole to the two finished deciding reads and the pooled
  number); `display_passes.html` refreshed; `known_issues.md` (two rows); this file.
- Posted to the sibling campaigns as news `n634cad`: the pooled +2.1 pt with "guards still reading" in the line.
- `expmon gripe`: one +1 on `58298520` (no pooled multi-seed paired read; this is the third campaign of this project
  to hand-roll the same concatenation).

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) becomes reachable once the two
guard reads are paired — one read away after the seed-43 guard read.
