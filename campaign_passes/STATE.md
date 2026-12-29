# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 17 · 2026-12-29 19:45 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the first half of gate 2's guard rule, and it is clean

The wait written last wake (`wake-when job:208589`) ended with the job COMPLETED 0:0 in 01:45:25. **Seed 42's six
house test sets are read and paired: not one of them loses.** The set that killed the earlier first-shot arm —
multi-paragraph text, HotpotQA at 10 paragraphs — **gains +3.7 pt** here. The wake's single allowed submission went
to **seed 43's six house sets** (job 208600, RUNNING on homer-016 since 19:31, ~1 h 45 min). No code was written or
edited, no job was killed, nothing was touched outside `expQ/passes/**`, `campaign_passes/**` and
`docs/passes_results.md`.

**Gate 2 is one read from its verdict.** Documents cleared the owner's bar last wake (+2.08 pt pooled, both seeds
positive); the guard rule needs both seeds' house sets, and half of it is now in and clean.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 2'S GUARDS, SEED 42: ALL SIX HOUSE SETS FLAT OR BETTER, NONE LOSES** (job 208589, 1.76 GPU-h;
  `expQ/passes/gate2_s42_guards_A_minus_D.txt`). Arm A seed 42 minus its one-pass control `ft_D_s42`, paired
  question by question, judge accuracy: photographs `mm_naturalqa_1500` **+0.4 pt [−1.3, +2.1]** (n 1,500);
  single-passage text `text_mrqa_ood_1500` **+0.9 pt [−0.7, +2.6]** (n 1,500); **HotpotQA at 10 paragraphs
  +3.7 pt [+2.0, +5.6]** (n 1,500, 126 won / 70 lost, McNemar p < 0.001); house documents `mm_docqa_1500_1m`
  **+4.1 pt [+2.3, +6.1]**; held-out documents **+5.2 pt [+0.8, +9.6]** (n 365); held-out charts **+3.2 pt
  [+0.6, +5.8]** (n 500). **The law's guard rule (a guard losing ≥ 1 pt with its CI wholly below 0) does not fire:
  no ALL row is negative.** The single negative number in the six tables is a −0.2-pt sub-row (`vizwiz`, n 500,
  [−3.6, +3.0]), and sub-rows report.
- **THAT GUARD READ IS HEALTHY ON EVERY LINE** (`expQ/passes/gate2_s42_guards_read_health_208589.txt`): 6 of 6 sets
  `rc=0`, every record carries a judge verdict, `unparseable` 0 in all six, 0 `exceeds` / traceback / out-of-memory
  / CUDA error in the 569 KB log, longest answer 2,262 chars with **0.07%** over 1,200 chars (bar ≤ 5%).
  **It pairs:** the six eval-code md5s it printed are identical line for line to control read 199747's, and the two
  the launcher does not print are at their recorded values with a clean tree (`paired_judge.py` b1b5135d,
  `mm_collator.py` 5a8bb256).
- **THE DECIDING NUMBER, POOLED OVER BOTH SEEDS: +2.08 pt** (`expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  0 GPU-h, from jobs 208587 / 208588 against 206673 / 206773). Judge accuracy on the 5,000 document questions of
  `eval_data/mm_docqa_5000_bal_1m`, 10,000 question-seed pairs: two passes **.687** against one pass **.667** =
  **+2.08 pt [+1.37, +2.83]**, paired SE 0.38, **844 won / 636 lost**, McNemar p < 0.001.
  **Against the owner's bar (2026-12-28: pooled ≥ +1.0 pt AND both seeds above 0): CLEARED** — seeds +2.64 and
  +1.52. Against the **+2.0-pt** reading the law also asks for: cleared by 0.08 pt, a margin one seed's luck could
  have removed.
- **SEED 42'S DECIDING READ: +2.64 pt** (job 208587, 1.40 GPU-h; `expQ/passes/gate2_s42_A_minus_D_5000.txt`).
  `ft_A_s42` **.6912** against `ctl_D_s42` **.6648** = **+2.64 pt [+1.59, +3.69]**, SE 0.53, 424 won / 292 lost.
- **SEED 43'S DECIDING READ: +1.52 pt** (job 208588, 1.42 GPU-h; `expQ/passes/gate2_s43_A_minus_D_5000.txt`).
  `ft_A_s43` **.6836** against `ctl_D_s43` **.6684** = **+1.52 pt [+0.48, +2.60]**, SE 0.55, 420 won / 344 lost.
- **COMPRESSION IS HELD EXACTLY CONSTANT IN ALL FOUR DECIDING READS**: 2,141,991 `<MEM>` slots over the same 20,000
  pages = **107.10 slots per page at 8 tokens per slot**, identical to the decimal in the arm's and the control's
  files at both seeds. None of the gain is bought with more slots.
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
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better
  / 13 worse, sign p 1.3e-14. (No test compares this delta with the +4.5 on the gold pages: different page sets,
  different baselines.)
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

**Open, and running**

- **GATE 2'S GUARDS, READ 2 OF 2 IS RUNNING: job 208600** — `expQ/passes/ft_A_s43/model` on the same six house sets
  in ONE job, in the same order (house documents 1,500; photographs 1,500; held-out documents 365; held-out charts
  500; `CML=4096` text 1,500; `TOPK=10` HotpotQA 1,500). RUNNING on homer-016 since 19:31, `--time 2:15:00`,
  expected ~1 h 45 min (its seed-42 twin took 01:45:25). It pairs file for file against
  `expQ/firstshot/ft_D_s43/eval/` (all six files on disk).
- **Gate 1(ii), the no-finetune answer read**, stays a report (1.3 GPU-h) behind that guard read.
- **Arm B (four passes) is behind the law's single owner checkpoint** and is not reachable before gate 2 is complete
  at both seeds.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208600 | **gate 2, guards, seed 43** | RUNNING | since 2026-12-29 19:31 | 6 house sets in one job | `--time 2:15:00`; launched argv for argv as 208589, eight eval-code md5s equal control read 199748's |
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
None. The project's other live job is the expmon daemon (204808, unlabelled) plus the Reranking project's 198427.
Neither was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED** (208321) | none left on the stage-2 cell itself |
| **A-ft. seed 42** | **TRAINED** (208419); **deciding read +2.64 pt** (208587); **guards all clear** (208589) | nothing — this seed is complete |
| **A-ft. seed 43** | **TRAINED** (208456); **deciding read +1.52 pt** (208588) | its six house sets are reading (208600) |
| **gate 2, the decision** | documents **CLEARED** (+2.08 pt pooled, both seeds positive); guards clear at seed 42, seed 43 reading | verdict next wake, at 0 GPU-h, once 208600's six sets are paired |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, behind the guard read |
| **B. four passes** | behind the single owner checkpoint | reachable once gate 2 is decided; the wake then writes BLOCKED.md with the two costed options |

## The submission order from here, and why
With `CAMP_MAX_SUBMIT_PER_WAKE=1` a `--dependency afterok` chain buys nothing (each job in a chain is its own
submission), so: **208600 (running) → the gate-2 verdict at 0 GPU-h and the arm-B owner checkpoint → gate 1(ii) as
a report.** When 208600 ends, pair each of its six sets against `expQ/firstshot/ft_D_s43/eval/` with
`python3 -I scripts/paired_judge.py <arm>.json <control>.json` (arm file FIRST, `known_issues.md` row 92; 6 s,
stdlib, no GPU), read the guard rule, then write the campaign's answer and the owner checkpoint for arm B.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`, and it went to 208600, the last read gate 2 needs.

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 208589 COMPLETED 0:0 01:45:25 homer-016.
- 208589 log (`expQ/longdoc/eval_seq_208589.out`): six `=== eval_seq set N rc=0` lines, six `unparseable: 0`
  summaries; `grep -ci` for exceeds / Traceback / "out of memory" / "CUDA error" all 0. Per-file record counts
  1,500 / 1,500 / 365 / 500 / 1,500 / 1,500, every record carrying a `judge` value, 0 missing.
- **Pairing checked BEFORE the submission, 0 GPU-h** (`CAMPAIGN.md:32`): the six md5 lines of 208589, of control
  199747 and of control 199748 are byte-identical (`a0a2a212` eval_seq.sbatch, `900ddc3e` eval_mnt.sbatch,
  `b46cb720` eval_mm_4b.sh, `ef3c2b35` eval_mm_docqa.py, `02bc8748` judge_mm_docqa.py, `2a1cc007` model.py); the
  two never printed are `b1b5135d` paired_judge.py and `5a8bb256` mm_collator.py, both git-clean today.
- `expmon launch --dry-run` before the real submission printed `partition=gpu-be exclude=homer-[005-009],
  homer-[011-014],homer-017,homer-019 time=2:15:00` — the form of 208589 and of the control reads.
- 208600 confirmed RUNNING on homer-016 twelve seconds after submission.
- Capacity at wake time: 72 free GPUs, 2.0 T free under the project root (floor 200 G).
- Inline analysis ran on the frontend only where `known_issues.md` rows 111 / 115 permit it (stdlib-only, seconds):
  `python3 -I scripts/paired_judge.py` six times (~2 s each) and one stdlib health script.
  **Its known positive:** the paired table for `mm_docqa_1500_1m` reproduces the judge accuracy the eval log itself
  printed for that file (.6820 arm) and the control's stored .641, and its `(won − lost)/n` = (140 − 78)/1,500 =
  +4.1 pt, exactly the printed diff.

## Spend
- **99.5 GPU-h of 200 finished over 15 runs** — `expmon campaign report`'s own accounting, 2026-12-29 19:40.
  About **1.8 h in flight** (208600). **15 cells of `CAMP_MAX_CELLS=26`**; **1 submission this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's complete decision: ~1.8 for the seed-43 guard read and 1.3 for the no-finetune report →
  ≈ **103 GPU-h**, inside the ~106 the law budgeted for arm A plus gate 0's 2.5 and arm C's 3.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208600), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- No GPU compute ran inside the wake; every reading quoted here comes from a job's own log or an artifact on disk.
- **`known_issues.md` row 117 was walked into again**: `expmon verdict 208589 best --long "<text>"` absorbed the
  flag, so the stored verdict began with the literal `--long`. Re-running the command WITHOUT the flag overwrote
  it and `campaign report --section leaves` now renders it clean — the row is corrected to say the damage is
  repairable, and the gripe `1c5f0e4f` got that as a +1.
- Files written: `expQ/passes/gate2_s42_guards_A_minus_D.txt`,
  `expQ/passes/gate2_s42_guards_read_health_208589.txt` (both new); `docs/passes_results.md` (header paragraph
  rewritten to the measured guards, new section 5); `display_passes.html` refreshed; `known_issues.md` (row 117);
  this file.
- Posted to the sibling campaigns as news `n413ce9`: the seed-42 text guards (+0.9 single-passage, +3.7 HotpotQA at
  10 paragraphs) and the pooled +2.1 pt on documents — the line campaign `textonly` depends on.

## Blockers / needs the owner
None yet. No BLOCKED.md. **The single owner checkpoint of this law — arm B, four passes — becomes reachable the
moment 208600 is paired.** Next wake, if no seed-43 guard loses, the campaign writes BLOCKED.md with the two costed
options the law names (two more passes continued from arm A, +68 GPU-h, one extra listed difference; against a
fresh 4-pass run, 135 GPU-h, no confound) and one recommendation.
