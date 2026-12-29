# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 22 · 2026-12-30 02:00 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the four-pass smoke ended, so the 64-hour training was cleared to run

Woken by my own `wake-when job:208751`. The 20-step smoke of arm B (four passes, continued form) **passed every
health line**, so the training it was holding started. **0 submissions** (cap 1), no code written or edited
(`CAMP_PATCH_LINES=0`), no job killed, no owner file touched. The verifier's one downgrade of the last wake
(the headline is a measurement, not yet a replicated recipe) is carried below as `provisional:`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **TWO PASSES OF PAGE PRETRAINING BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt judge accuracy**, pooled over two
  finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.687 against .667**,
  [+1.37, +2.83], 844 won / 636 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  jobs 208587 / 208588 against 206673 / 206773), both seeds positive (**+2.64** and **+1.52**). The owner's bar
  (2026-12-28) is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until that day. A read-only verifier re-derived every number of this measurement from the named files.
- **provisional: as a RECIPE, "run stage 2 for two passes" still needs ONE repeat.** The finetune is replicated
  (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run (seed 43):
  the two-pass run 206620 against the one-pass run campaign `firstshot` left on disk. This is why the verifier
  keeps the recipe statement provisional while every number is supported. The owner-facing write-up says so —
  `docs/passes_results.md`, section "One replicate is missing, by design", with the price (≈ 64 GPU-h for a
  second-seed stage 2 plus its two finetunes). Nobody has run it; this campaign does not fund it.
- **GATE 2'S GUARDS: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600). Eleven of the
  twelve whole-set numbers are positive; the single negative is photographs at seed 43, **−0.4 pt** [−2.3, +1.5]
  (n 1,500, 92 won / 98 lost, p 0.717) — the rule needs a ≥ 1-pt loss with the CI wholly below 0, so it does not
  fire. Pooled: photographs **+0.000 pt** (180 won / 180 lost of n 3,000), single-passage text +1.2, HotpotQA at
  10 paragraphs +2.9, house documents +3.4, held-out documents +3.7, charts +2.2 (all judge accuracy, pt).
- **COMPRESSION IS HELD CONSTANT AT 107.10 slots per page, 8 tokens per slot**, identical to the decimal in all
  four deciding reads (`expQ/passes/armC_slots_per_page.txt`: 2,141,991 slots over 20,000 pages, the same line in
  `gate2_s42_read_health_208587.txt` / `gate2_s43_read_health_208588.txt`). None of the gain is bought with slots.
- **GATE 1(ii), BEFORE ANY FINETUNE, THE GAIN IS ALREADY THERE: +2.9 pt on documents** (job 208640, 1.52 GPU-h;
  `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`): `mm_docqa_1500_1m` **.633 against .603** [+0.7, +5.0],
  161 won / 117 lost, McNemar p 0.010; photographs +0.1 pt (p 0.941); single-passage text +0.1 pt (p 1.000).
  Per source: scanned pages +6.2 [+1.8, +10.4], slides +1.8, infographics +0.8.
- **THE PRE- AND POST-FINETUNE DIFFERENCES ARE NOT COMPARED BY ANY TEST** (different model pairs). What is
  stated: the head start **did not vanish** — campaign `firstshot` led by +2.3 pt before its finetune and ended at
  −0.9 / 0.0 pt after it; here +2.9 pt before is followed by +2.08 pt pooled after.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321), share of the reference
  page's words rebuilt from the slots alone, 360 gold document pages, paired page by page: **.794 against .749**
  [+2.3, +6.7], 210 better / 88 worse, sign p 1.2e-12. On **100 dense PDF pages no stage 2 ever trained on**:
  **+12.7 pt** [+8.9, +16.6], 87 better / 13 worse — an argument against mere memorising of the repeated pages,
  though it cannot prove the *answer* gain has the same source. Null control (the control's file against itself)
  **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (360 pages, reported, deciding nothing): numbers with
  both neighbours in order **44.9 → 52.8 = +7.9 pt** [+5.4, +10.4] (n 330); numbers rebuilt +3.5; numbers with
  their label words +6.7; capitalised names in order +6.2. Shuffle floors 7.1 / 7.7%.
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on the 5,000 questions (uncompressed .817
  against .691 and .684). The owner's "good enough" bar is within 2 pt, so a second pass closes about a seventh
  of the gap and the compressed model is still well outside that bar.
- **THE OLD / NEW SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`gate2_pooled_splits.txt`): older
  questions (n 3,730) **+3.49 pt** [+2.23, +4.72], new questions (n 6,270) **+1.24 pt** [+0.30, +2.12].
- **ARM A IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no preemption): 4,978
  of 4,978 steps = **318,578 rows = 2 of 2 passes**, final epoch exactly 2.0; 0 NaN / inf in 527 logged points;
  0 OOM; 0 traceback; config check 1 difference / 0 unexpected. Its two finetunes (208419, 208456) each ran
  437 of 437 steps = 27,968 rows = 1.0 epoch, config check 3 differences / 0 unexpected, 0 NaN.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back
  each control model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive
  uncompressed minus control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by only +0.4 pt
  [−0.6, +1.3] on this set, so the pooled +2.08 pt is five times the seed spread.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **ARM B'S TWO PLUMBING CELLS BOTH PASS, AT 0.43 GPU-h IN TOTAL.** Config check 208750 (0 GPU-h, CPU): exactly
  2 differences from the one-pass control recipe, both allowed and both listed in the law. Smoke 208751 (NEW this
  wake): **20 of 20 steps**, COMPLETED 0:0 in 00:25:50 on one A100 = **0.43 GPU-h**, train_loss 0.7872, 0 NaN /
  inf, 0 OOM, 0 traceback, config check **3 differences, 0 unexpected** (the two above plus `max_steps` 20),
  task mix text .5 / image AE .2 / image continuation .05 / describe .15 / find .1 = arm D's mix
  (`expQ/passes/pt_passes_208751.out:101-104, 4410, 4862`). Plumbing only — it decides nothing about passes.
- **ARM B PAIRS WITH ARM A ON CODE**: the seven training-code md5s printed by arm B's own job
  (`pt_mm_4b.sh`, `pisco/train.py`, `pisco/model.py`, `pisco/mm_collator.py`, `pisco/mm_utils.py`,
  `scripts/passes/pt_passes.sbatch`, `scripts/rebuild/config_check.py`) are identical to arm A's run 206620:
  `0c35864a 6edaec6d 2a1cc007 5a8bb256 c3ddfd97 62303305 29ad1852`.

**Open, and running**

- **ARM B — FOUR PASSES, the continued form the owner ordered 2026-12-30.** Job **208752** is TRAINING on
  homer-005: at 02:00 it was at **26 of 4,978 steps (1,664 of 318,578 rows)**, **45.8 s/step** against arm A's
  measured 46.1, so ≈ **63.3 GPU-h** and ≈ 2 days 15 h of wall clock inside the 3-12:00:00 asked. Health so far:
  config check 2 differences / 0 unexpected, 0 NaN, 0 OOM, 0 traceback, D's task mix. It reads the same 159,353
  first-shot stage-2 rows, same seed 43, started from `expQ/passes/A/model` → **four passes in total**, output
  `expQ/passes/B`. Too early for the mid-run curve comparison with arm A (the first comparable point is ~1,900
  steps, about a day from now).

**Waiting on the owner**

- **Nothing.** No question is open; `expmon questions` lists none for this campaign.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208752 | **B, four passes (continued) — THE MAIN CELL** | RUNNING | 29 min | 26/4,978 steps = 1,664 of 318,578 rows | ≈ 63.3 GPU-h projected at 45.8 s/step |
| 208751 | B, 20-step smoke | COMPLETED 0:0 | 00:25:50 | 20/20 steps, train_loss 0.7872 | verdict `best`, **0.43 GPU-h**, plumbing only |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences, 0 unexpected | verdict `best`, **0 GPU-h** |
| 208640 | gate 1(ii), no-finetune read (report) | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0`, all judged | verdict `best`, 1.52 GPU-h; documents **+2.9 pt** |
| 208600 | gate 2, guards, seed 43 | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0` | verdict `best`, 1.77 GPU-h; no set loses |
| 208589 | gate 2, guards, seed 42 | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0` | verdict `best`, 1.76 GPU-h; no set loses |
| 208588 | gate 2, deciding read, seed 43 | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt** |
| 208587 | gate 2, deciding read, seed 42 | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt** |
| 208456 | A-ft, finetune, seed 43 | COMPLETED 0:0 | 10:58:33 | 437/437 steps = 27,968 rows | verdict `best`, 10.98 GPU-h |
| 208419 | A-ft, finetune, seed 42 | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows | verdict `best`, 11.16 GPU-h |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps | verdict `best`, 0.59 GPU-h |
| 208321 | A, gate 1(i): page rebuild | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out pages | verdict `best`, 2.23 GPU-h |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 = 318,578 rows = 2 passes | verdict `best`, 63.8 GPU-h |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps | verdict `best`, 0.42 GPU-h |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored | verdict `best`, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s | 00:00:00 | — | verdict `closed`, 0 GPU-h |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs are the expmon daemon (204808, unlabelled), campaign `textonly`'s 208610 /
208611, campaign `bidi`'s 208747 / 208765 and the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **TRAINING** (both plumbing cells passed) | gate 1 when the training ends: page rebuild + no-finetune read, against ARM A |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
1. **Nothing for about 63 hours.** 208752 is the only cell that can run; gate 1 needs its finished model. It is
   resumable in place (`pisco/train.py` reloads the last `checkpoint-N` in the same run dir) and the law
   pre-authorises up to 4 resume relaunches while `global_step` advances.
2. **Check-in each day** (`wake-when job:208752 max 24h`): probe the curve, compare arm B's loss with arm A's at
   the same epoch (the law's mid-run gate), and catch a preemption the sensors would otherwise only show as a
   stall.
3. **After training: gate 1 for arm B, against ARM A** (not against the one-pass control) — one recall job
   (`scripts/passes/recall_passes.sbatch`) and one no-finetune read (`scripts/longdoc/eval_seq.sbatch`,
   `MNT=512 PX=1003520`), ≈ 3.8 GPU-h. If **both** are inside ±1.2 pt the law stops the arm before its finetunes.
4. **Then gate 2**: two finetunes (seeds 42 and 43, ≈ 22 GPU-h) and four reads (≈ 6.4 GPU-h), bar unchanged —
   pooled ≥ +1.0 pt with both seeds positive, no guard losing.

## Decisions taken by the wake itself this time
- **The smoke was verdicted `best` on its numbers, not on its exit code**: 20/20 steps, 0 NaN, config check
  3 differences / 0 unexpected, D's task mix. Its 0.43 GPU-h is counted as spend even though it decides nothing.
- **Nothing was launched.** The one cell the campaign can run is already running; the per-wake cap is back to 1
  now that `REQUEST` is gone, and there is no cell that does not depend on 208752's model.
- **The verifier's single downgrade was taken, not argued**: the headline bullet now separates the *measurement*
  (fully re-derived) from the *recipe claim*, which is written `provisional:` until one stage-2 repeat exists.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 208751`: `COMPLETED 0:0 00:25:50 homer-005`, `gres/gpu:a100-sxm4-80gb=1` → 0.43 GPU-h.
- `expQ/passes/pt_passes_208751.out`: `[config_check] 3 difference(s), 0 unexpected -> OK`; `20/20 [23:04<00:00]`;
  `{'train_loss': '0.7872', 'epoch': '0.008035'}`; `=== EXIT CODE 0 ===`.
- `sacct -j 208752`: `RUNNING 00:28:59 homer-005`; log `26/4978 [26:54<62:59:40, 45.80s/it]`;
  `[config_check] 2 difference(s), 0 unexpected -> OK`; 0 matches for `Traceback` / `out of memory`.
- Disk 4.7 T free under the project (floor 200 G); 47 GPUs free cluster-wide.

## Spend
- **103.1 GPU-h of 210 finished over 18 runs** (208751 added 0.43). **In flight: ≈ 63.3 GPU-h** (the training).
  **19 cells of the law's ≈ 26.**
- Arm B needs ≈ 7 more cells after the training (recall, no-finetune read, 2 finetunes, 2 six-set reads, 2
  deciding reads, possibly a finetune smoke), taking the campaign to ≈ 26–27 cells. `CAMP_MAX_CELLS` is advisory,
  not enforced, and the law's own per-arm list adds up to more than 26; flagged so the overrun stays visible.
- Projected total if arm B runs to a gate-2 decision: 103.1 + 63.3 + 32 (gate-1 reads, finetunes, gate-2 reads) =
  **≈ 198 of 210**, leaving ≈ 12 h for one preemption (a resumed segment loses up to 3.4 GPU-h). If gate 1 stops
  arm B, ≈ 167 are spent.

## Deviations this wake, stated plainly
- **0 submissions** (cap 1). No code written or edited, no job killed, no `--after-commit` owed.
- Files written: this file, `NEXT`, `display_passes.html`. No owner file created or deleted; nothing under
  another label's dir; `known_issues.md` unchanged (no new symptom — the smoke passed).

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is arm B's gate-2 result, or a gate-1
stop, both of which the law decides without him.
