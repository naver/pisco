# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 19 · 2026-12-29 22:05 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: a returned non-question, and the verifier's two wordings

This wake was woken with reason `returned`, not by a result. The escalation check handed back one section of
`BLOCKED.md` — **"What the campaign does meanwhile"** — because that file's every `## ` section is read as a
question for the owner. It asked nothing: it is the status note the law requires (`CAMPAIGN.md:76`, "While
waiting: … the campaign runs what does not depend on it"). **Decided here, as the rule quoted says, and the
section is gone**: its text now sits in the file's preamble as plain prose with no heading, so the two REAL owner
questions (arm B's form; whether the new-pages control campaign opens next) are the only sections left. A row is
in `known_issues.md` and a +1 on open gripe `91c22bf6` (the escalation check has no routing field).

The wake also did what the read-only verifier asked (`VERIFY.md`, 25 of 28 claims supported, 3 provisional): the
two wordings it downgraded are **rewritten below to say exactly what was measured**, and the third provisional
(gate 1(ii)) is simply the read still running.

**Nothing was launched** (0 of 1 allowed submissions), no code was written or edited, no job was killed, nothing
was touched outside `campaign_passes/**`. Job 208640 is still reading, 26 min into an expected ~100 min.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 2 IS COMPLETE AND PASSED.** Both halves, against the owner's bar of 2026-12-28:
  (1) documents — pooled over the two seeds **+2.08 pt** [+1.37, +2.83] on the 5,000 document questions, seeds
  **+2.64** and **+1.52**, both above 0 (bar: pooled ≥ +1.0 pt and both seeds positive); it also clears the +2.0-pt
  reading the law carried until 2026-12-28, by 0.08 pt. (2) guards — of the twelve whole-set numbers (six sets ×
  two seeds) eleven are positive and the one negative is **−0.4 pt** [−2.3, +1.5]; the rule needs a ≥ 1-pt loss with
  the CI wholly below 0, so it does not fire. Compression identical (107.10 slots per page at 8 tokens per slot).
- **THE DECIDING NUMBER, POOLED OVER BOTH SEEDS: +2.08 pt** (`expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  0 GPU-h, from jobs 208587 / 208588 against 206673 / 206773). Judge accuracy on the 5,000 document questions of
  `eval_data/mm_docqa_5000_bal_1m`, 10,000 question-seed pairs: two passes **.687** against one pass **.667** =
  **+2.08 pt [+1.37, +2.83]**, paired SE 0.38, **844 won / 636 lost**, McNemar p < 0.001.
- **SEED 42'S DECIDING READ: +2.64 pt** (job 208587, 1.40 GPU-h; `expQ/passes/gate2_s42_A_minus_D_5000.txt`).
  `ft_A_s42` **.6912** against `ctl_D_s42` **.6648** = **+2.64 pt [+1.59, +3.69]**, SE 0.53, 424 won / 292 lost.
- **SEED 43'S DECIDING READ: +1.52 pt** (job 208588, 1.42 GPU-h; `expQ/passes/gate2_s43_A_minus_D_5000.txt`).
  `ft_A_s43` **.6836** against `ctl_D_s43` **.6684** = **+1.52 pt [+0.48, +2.60]**, SE 0.55, 420 won / 344 lost.
- **COMPRESSION IS HELD EXACTLY CONSTANT IN ALL FOUR DECIDING READS**: 2,141,991 `<MEM>` slots over the same 20,000
  pages = **107.10 slots per page at 8 tokens per slot**, identical to the decimal in the arm's and the control's
  files at both seeds. None of the gain is bought with more slots.
- **GATE 2'S GUARDS, SEED 43: ALL SIX HOUSE SETS CLEAR, NONE LOSES** (job 208600, 1.77 GPU-h;
  `expQ/passes/gate2_s43_guards_A_minus_D.txt`). Arm A seed 43 minus its one-pass control `ft_D_s43`, paired
  question by question, judge accuracy: photographs `mm_naturalqa_1500` **−0.4 pt [−2.3, +1.5]** (n 1,500, 92 won /
  98 lost, McNemar p 0.717); single-passage text `text_mrqa_ood_1500` **+1.5 pt [−0.1, +3.2]** (n 1,500);
  **HotpotQA at 10 paragraphs +2.1 pt [+0.4, +3.8]** (n 1,500, 108 won / 76 lost, p 0.022); house documents
  `mm_docqa_1500_1m` **+2.7 pt [+0.7, +4.7]**; held-out documents **+2.2 pt [−1.9, +6.6]** (n 365); held-out charts
  **+1.2 pt [−1.6, +4.4]** (n 500).
- **GATE 2'S GUARDS, SEED 42: ALL SIX CLEAR TOO** (job 208589, 1.76 GPU-h;
  `expQ/passes/gate2_s42_guards_A_minus_D.txt`): photographs **+0.4 pt [−1.3, +2.1]**; single-passage text
  **+0.9 pt [−0.7, +2.6]**; **HotpotQA at 10 paragraphs +3.7 pt [+2.0, +5.6]** (126 won / 70 lost, p < 0.001);
  house documents +4.1; held-out documents +5.2 (n 365); held-out charts +3.2 (n 500). Health in
  `gate2_s42_guards_read_health_208589.txt`: 6/6 `rc=0`, unparseable 0, 0.07% of answers over 1,200 chars.
- **THE MULTI-PARAGRAPH TEXT GUARD IS POSITIVE HERE AT BOTH SEEDS: +3.7 (s42) and +2.1 (s43), +2.9 pooled**
  (HotpotQA at 10 paragraphs, n 1,500 per seed, arm A minus control D). *Rewritten this wake at the verifier's
  request* (`VERIFY.md` row 6): the previous wording said this guard "killed the first-shot arm", which reads as a
  comparison and is not one. The first-shot figure (−2.5 / −2.4 pt with its CI wholly below 0,
  `campaign_firstshot/VERIFY.md:14`) is a **different pair** — the first-shot stage 2 minus control P — while this
  one is arm A minus control D. **No test compares the two**; what can be said is that the guard that fired in that
  campaign does not fire here, and that is a statement about this campaign's own rule, not about the size of the
  two effects.
- **THE GUARDS POOLED OVER BOTH SEEDS — reported, deciding nothing** (the law reads the rule per seed;
  `expQ/passes/gate2_pooled_guards_A_minus_D.txt`, pooled copies under `expQ/passes/pool_guards/`, each seed paired
  against its own control, query_ids suffixed `#s42` / `#s43`): photographs **+0.000 pt** [−1.2, +1.2] with
  **180 won / 180 lost** of n 3,000; single-passage text **+1.2 pt** [−0.0, +2.4] (n 3,000, p 0.051); HotpotQA at
  10 paragraphs **+2.9 pt** [+1.7, +4.2] (n 3,000, p < 0.001); house documents **+3.4 pt** [+2.0, +4.9] (n 3,000);
  held-out documents **+3.7 pt** [+0.5, +6.7] (n 730); held-out charts **+2.2 pt** [+0.3, +4.2] (n 1,000).
- **THAT GUARD READ IS HEALTHY ON EVERY LINE** (`expQ/passes/gate2_s43_guards_read_health_208600.txt`): 6 of 6 sets
  `rc=0`, every record carries a judge verdict, `unparseable` 0 in all six, 0 `exceeds` / traceback / out-of-memory
  / CUDA error in the 567 KB log, longest answer 1,917 chars with **0.13%** over 1,200 chars (bar ≤ 5%), judge
  prompt `rubric` and model `Qwen/Qwen3-8B` on all six files. **It pairs:** the six eval-code md5s it printed are
  identical line for line to control read 199748's (`a0a2a212` eval_seq.sbatch, `900ddc3e` eval_mnt.sbatch,
  `b46cb720` eval_mm_4b.sh, `ef3c2b35` eval_mm_docqa.py, `02bc8748` judge_mm_docqa.py, `2a1cc007` model.py), and
  the two the launcher does not print are at their recorded values with a clean tree (`paired_judge.py` b1b5135d,
  `mm_collator.py` 5a8bb256).
- **THE SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`expQ/passes/gate2_pooled_splits.txt`): older
  questions (gating + held-out, n 3,730) **+3.49 pt [+2.23, +4.72]**, new questions (n 6,270) **+1.24 pt
  [+0.30, +2.12]**. Per seed: old/new = +4.34 / +1.63 (s42) and +2.63 / +0.86 (s43).
- **Per source, pooled — reporting and deciding nothing** (one source swings 1.8 pt between two seeds of one
  recipe, `expQ/passes/armC_seed_spread_5000.txt`): infographics **+3.45 pt [+2.01, +4.95]**, scanned document
  pages **+1.89 [+0.57, +3.15]**, slides **+0.90 [−0.15, +1.98]** (n 3,33x each). Which source carries the gain is
  not stable across seeds (infographics at s42 +5.52, scanned pages at s43 +2.34).
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on these 5,000 questions: uncompressed .817
  against the arm's .691 (s42) and .684 (s43) = +12.6 pt [+11.4, +13.8] and +13.3 pt [+12.2, +14.5]; against the
  controls it was +15.2 and +14.8. The owner's "good enough" bar is within 2 pt, so a second pass closes about an
  eighth of the remaining distance, at both seeds.
- **BOTH DECIDING READS ARE HEALTHY ON EVERY LINE** (`gate2_s42_read_health_208587.txt`,
  `gate2_s43_read_health_208588.txt`): 5,000 of 5,000 judged, `unparseable` 0, 0 `exceeds` / traceback /
  out-of-memory / CUDA error, longest answer 1,037 (s42) and 1,202 (s43) chars against a 512-token cap (0.00% and
  0.02% over 1,200 chars, bar ≤ 5%), judge prompt `rubric` and model `Qwen/Qwen3-8B` on all four files; the six
  eval-code md5s equal their controls' line for line.
- **ARM A'S TWO FINETUNES ARE TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (`CAMPAIGN.md:40`): seed 42 job 208419
  COMPLETED 0:0 11:09:37 = 11.16 GPU-h, seed 43 job 208456 COMPLETED 0:0 10:58:33 = 10.98 GPU-h; each 437 of 437
  optimizer steps, `trainer_state` epoch exactly 1.0, **27,968 of 28,000 rows**, config check **3 differences,
  0 unexpected**, 0 NaN / 0 inf in 43 logged loss points, 0 traceback / OOM / CUDA error, gradient norm never 0,
  one segment each (`expQ/passes/ft_A_s42_health_208419.txt`, `ft_A_s43_health_208456.txt`).
- **Both finetunes sit below their control's training loss — health only, deciding nothing** (owner's rule: a loss
  is not a task score). Seed 42 against control 199247: last-10 mean **0.3651 vs 0.3848**, final `train_loss`
  **0.3814 vs 0.4061**. Seed 43 against 199248: **0.3713 vs 0.3892** and **0.3779 vs 0.4046**.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: **.794** against **.749** = **+4.5 pt [+2.3, +6.7]**, 210 better /
  88 worse, sign test p 1.2e-12. Per source: infographics +5.4, scanned pages +4.3, slides +3.9.
- **THE SAME RISE APPEARS ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON: +12.7 pt** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better
  / 13 worse, sign p 1.3e-14. *Rewritten this wake at the verifier's request* (`VERIFY.md` row 18): the previous
  wording called this "NOT memorisation", which claims more than the reading supports. What it is: a **page-rebuild**
  number the law files as "reported, deciding nothing" (`CAMPAIGN.md:49`), on pages neither model trained on. It
  argues against the slots simply memorising the 159,353 repeated pages, but it is not an **answer** measurement and
  so cannot rule out that the +2.08-pt answer gain comes from those repeated pages specifically. **The proper
  control — the same number of optimizer steps on NEW pages — has not been run**; it is `BLOCKED.md` question 2.
  (No test compares the +12.7 with the +4.5 on gold pages either: different page sets, different baselines.)
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own rebuild file paired
  against itself gives **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages;
  the law lists these as "reported, deciding nothing"): numbers with both neighbours in order **44.9 → 52.8 =
  +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5 [+0.8, +6.2]; numbers with their label words
  beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2 [+4.2, +8.3]. Shuffle floors far below both models
  (7.1% control / 7.7% arm). **This is NOT a comparison with the first-shot dataset's +5.9 pt** on the same
  reading: consecutive steps of one chain from different baselines, no test run between them
  (`known_issues.md` carries the row).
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
- **One replicate is missing by design, and the owner is told so**: both finetune seeds on each side start from ONE
  page-pretraining run (seed 43). The finetune is replicated; the page pretraining is not
  (`known_issues.md`, row seeded from the 2026-12-26 question review).

**Open, and running**

- **GATE 1(ii), THE NO-FINETUNE READ, AS A REPORT: job 208640** — `expQ/passes/A/model` (the two-pass stage-2
  model, no finetune) on the same three sets in the same order as its control read 201221 (house documents 1,500;
  photographs 1,500; `CML=4096` MRQA text 1,500). RUNNING on homer-011 since 21:33, 26 min elapsed at this wake,
  `--time 2:05:00` = 201221's wall 01:36:21 × 1.25, expected to end ~23:13. Set 1 of 3 in progress; the log
  (89 KB at 21:58) has 0 traceback / out-of-memory / CUDA error. It pairs file for file against
  `expQ/qgen/D_s2/eval/` (documents .603). **It has no result yet and decides nothing**; it says how much of the
  +2.08-pt answer gain existed before the finetune.

**Waiting on the owner**

- **`BLOCKED.md` holds exactly two questions** (the "meanwhile" status section was removed this wake — it asked
  nothing). (1) The law's single owner checkpoint, arm B, four passes: two costed options with one
  recommendation — **B1, two more passes continued from arm A, staged, ≤ 96 GPU-h** (63.8 train + 3.8 gate-1 +
  22.2 finetunes + 6.4 reads), of which only **67.6** is spent if gate 1 stops it; against **B2, a fresh 4-pass run
  at 160 GPU-h**, which needs the budget raised from 200 to ~265; B3 is stop. B1 fits inside the approved budget
  with ~1 GPU-h to spare, so the recommendation also asks for 200 → 210 as margin against one preemption/resume.
  (2) Whether the new-pages control campaign (same steps, different pages) opens next, and before or after arm B —
  the law makes that question due now that arm A has passed, and only one of the two fits the remaining budget.
  The campaign launches nothing toward either until he answers.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208640 | **gate 1(ii), no-finetune read (report)** | RUNNING | 26 min at 21:59 | set 1 of 3, 0 errors in the log | `--time 2:05:00`; launched argv for argv as control 201221, six eval-code md5s equal its log's |
| 208600 | **gate 2, guards, seed 43** | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0`, all judged | verdict `best`, 1.77 GPU-h; **no set loses**; photographs −0.4, HotpotQA at 10 paragraphs +2.1 |
| 208589 | **gate 2, guards, seed 42** | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0`, all judged | verdict `best`, 1.76 GPU-h; **no set loses**; HotpotQA at 10 paragraphs +3.7 pt |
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
None. The project's other live jobs are the expmon daemon (204808, unlabelled), campaign `textonly`'s 208610 /
208611, the pisco chats' 208605 / 208633, and the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED** (208321) | none |
| **A-ft. seed 42** | **TRAINED** (208419); deciding read **+2.64 pt** (208587); guards all clear (208589) | none — complete |
| **A-ft. seed 43** | **TRAINED** (208456); deciding read **+1.52 pt** (208588); guards all clear (208600) | none — complete |
| **gate 2, the decision** | **COMPLETE and PASSED**: documents +2.08 pt pooled with both seeds positive, no guard loses at either seed, compression unchanged | none — arm A is decided |
| **gate 1(ii), the no-finetune answer read** | **RUNNING as a report** (208640), no result yet | pair against `expQ/qgen/D_s2/eval/` next wake, 0 GPU-h |
| **B. four passes** | **at the owner checkpoint**, `BLOCKED.md` section 1 | the owner picks B1 (continued, ≤ 96 GPU-h), B2 (fresh, 160 GPU-h + budget raise) or B3 (stop) |
| follow-up: same training on NEW pages | **at the owner**, `BLOCKED.md` section 2 | its own campaign; the law makes the question due now that arm A passed |

## The submission order from here, and why
Nothing is launchable toward arm B until the owner answers `BLOCKED.md`. The only outstanding work is 0 GPU-h:
when 208640 ends, health-list its log against `CAMPAIGN.md:40`, then pair each of its three sets against
`expQ/qgen/D_s2/eval/` with `python3 -I scripts/paired_judge.py <arm>.json <control>.json` (arm file FIRST,
`known_issues.md` row 92; ~2 s per set, stdlib, no GPU), add the pre-finetune row to `docs/passes_results.md`
section 3(ii), refresh `expmon display --exp passes`, and stop at `waiting-owner`.

## Why no submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1` and **0 were used**. There is nothing to launch: every cell the law funds without the
owner is finished or running, and both remaining decisions are explicitly reserved to the owner (`CAMPAIGN.md:75`,
the single owner checkpoint; and the "Out of scope" line that makes the new-pages control a question, not an arm).

## Decisions taken by the wake itself this time
- **The returned section "What the campaign does meanwhile" is NOT an owner question** — decided here under the
  rule the escalation check quoted (`CAMPAIGN.md:76`, "While waiting: … the campaign runs what does not depend on
  it"). It was a status note; it is now preamble prose in `BLOCKED.md` with no `## ` heading, so it cannot be
  escalated again. The two real questions are untouched.
- **The verifier's two downgraded wordings are rewritten, not defended**: the multi-paragraph text guard is now
  stated as this campaign's own pair with the first-shot figure named as a different pair and no test between them;
  the 100 held-out dense pages are now stated as a page-rebuild reading that argues against memorisation but cannot
  settle it, with the unrun control named. Neither number changed — only what is claimed from it.

## Health evidence this wake (numbers, not adjectives)
- `squeue` / `sacct -j 208640` at 21:57: `RUNNING 0:0 00:24:04 homer-011`, partition `gpu-be`.
- 208640's log `expQ/longdoc/eval_seq_208640.out` (89,361 bytes at 21:58): one `=== eval_seq set 1:` marker
  (`mm_docqa_1500_1m`, `MNT=512`), no set-2 marker yet; `grep -ci` for traceback / "out of memory" / "CUDA error"
  returns **0**.
- No GPU compute ran inside the wake; no job was submitted, killed or modified.

## Spend
- **101.2 GPU-h of 200 finished over 16 runs**, unchanged from wake 18 (no cell ended and none started).
  About **1.6 h in flight** (208640). **16 cells of `CAMP_MAX_CELLS=26`**; **0 submissions this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Arm A is decided at ≈ **103 GPU-h** all-in, inside the ~106 the law budgeted for it plus gate 0's 2.5 and arm C's
  3. **≈ 97 GPU-h are left**, which is why `BLOCKED.md` states that arm B's cheap form (96) fits and its clean form
  (160) does not.
- Unspent and no longer needed: the ≤ 4 GPU-h reserved for a control re-read (every pairing matched first time).

## Deviations this wake, stated plainly
- Zero submissions, no code written or edited, no campaign-owned job killed.
- Files written, all inside `campaign_passes/`: `BLOCKED.md` (one non-question section removed, its text folded
  into the preamble), `known_issues.md` (one row added), this file. Nothing under `expQ/`, `scripts/` or `docs/`
  was touched — 208640 has no result to write up yet.
- Griped: a +1 on open gripe `91c22bf6` (the escalation check reads every `## ` section of BLOCKED.md as an owner
  question; this time it returned a section that asks nothing and cost a full-tier wake).
- Nothing new was posted to the sibling campaigns: wake 18 already posted the gate-2 result as news `n8b409a`
  (+2.1 pt documents pooled, photographs +0.0, both text guards positive) — the line campaign `textonly` depends
  on — and no new result was settled this wake.

## Blockers / needs the owner
**`BLOCKED.md` is open with two questions** — arm B's form (the law's single owner checkpoint) and whether to open
the new-pages control campaign the law makes due now that arm A has passed. Both are choices of direction above
5 GPU-h, so neither comes back automatically. Until one is answered the campaign has only the 0-GPU-h pairing of
208640 left to do.
