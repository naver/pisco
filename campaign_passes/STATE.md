# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 27 · 2027-01-01 22:25 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: read the four-pass model's answers before any finetune, then start the finetunes

Woken because my own `wake-when job:211629 max 3h` was met — the no-finetune answer read ended COMPLETED 0:0.
**1 submission** (cap 1), **≈ 0.6 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job
killed, no owner file touched, the law untouched this wake.

Done this wake: job 211629 was health-listed and given its verdict; its six pairings plus a null control were
computed on CPU at **0 GPU-h**; gate 1 is now complete in both halves and does not stop arm B; **arm B's 20-step
finetune smoke was launched** (job 211774); the owner-facing write-up, `known_issues.md` and this file were
rewritten.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **TWO PASSES OF PAGE PRETRAINING BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt judge accuracy**, pooled over two
  finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.687 against .667**,
  [+1.37, +2.83], 844 won / 636 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  jobs 208587 / 208588 against 206673 / 206773), both seeds positive (**+2.64** and **+1.52**). The owner's bar
  (2026-12-28) is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until that day. A read-only verifier re-derived every number of this measurement from the named files, twice.
- **A THIRD AND A FOURTH PASS STILL ADD TO THE PAGE REBUILD: +2.8 pt over two passes** (job 211464, **2.16 GPU-h**;
  `expQ/passes/gate1/gate1_gold_B_minus_A.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: **.822 against .794** [+1.0, +4.6], 188 pages better / 98 worse,
  sign p 1.1e-07. Against the one-pass control: **.822 against .749 = +7.3 pt** [+5.6, +9.2], 246 / 57, p 3.9e-29
  (`gate1_gold_B_minus_D.txt`). Per source, four minus two passes: infographics +3.9, scanned pages +3.5,
  slides +1.0 pt. **Null control** — arm B's own file paired against itself — **+0.000 pt** on every line
  (`gate1_null_BvsB.txt`).
- **BUT THE SAME TWO EXTRA PASSES ANSWER NO MORE OF THE PAGE BEFORE THE FINETUNE: +0.0 pt** (job 211629,
  **1.82 GPU-h**; `expQ/passes/gate1/gate1ii_nofinetune_B.txt`). The four-pass stage-2 model read with **no
  finetune at all** on the 1,500 document questions scores **.6327 against arm A's .6327** — 115 questions won,
  115 lost, McNemar p 1.000, [−1.9, +1.9] pt. Against the one-pass control it is **+2.9 pt** [+0.7, +5.0]
  (161 / 117, p 0.010) — **the same +2.9 pt two passes already had** (job 208640). Photographs four minus two
  **+1.5 pt** [−0.1, +2.9] (p 0.073), single-passage text **+0.5 pt** [−1.0, +2.1]. Null self-pair **+0.000 pt**
  on every line. The identical whole-set document score is a **coincidence, not a duplicate file**: the per-source
  split differs (infographics .476 vs .462, scanned pages .704 vs .720, slides .718 vs .716), 230 of 1,500 verdicts
  changed and cancelled, and the log names the model directory it loaded (`expQ/passes/B/model`).
- **GATE 1 IS COMPLETE AND IT RELEASES ARM B'S FINETUNES.** The law stops the arm only when **both** gate-1
  readings are inside ±1.2 pt (`CAMPAIGN.md` gate 1, with wake 25's arm-B clarification). Reading (i) is +2.8 pt
  against arm A and +7.3 against the control — outside the band either way — so the stop cannot fire, whatever
  reading (ii) says. Against the one-pass control both readings are outside the band (+7.3 and +2.9). The
  degradation guard (page recall ≤ −3 pt with its CI wholly below 0) is not close: recall is positive.
- **SO THE TWO READINGS OF ARM B POINT IN DIFFERENT DIRECTIONS** — more of the page goes **into** the slots
  (+2.8 pt rebuilt) and no more comes **out** as answers (+0.0 pt) before the finetune. The law makes the answer
  reading a report, never a decision, so the finetunes run. A flat pre-finetune reading has never been followed
  through a finetune in this project; the one precedent runs the other way (campaign `firstshot` led by +2.3 pt
  before its finetune and ended at −0.9 / 0.0 pt after it, job 204653). **Gate 2 decides.**
- **ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON, THE TWO EXTRA PASSES ADD A SMALL AMOUNT ON MOST PAGES**
  (reported, decides nothing). Four minus two passes: the average gain is **+0.4 pt** and its interval straddles 0
  ([−2.7, +3.1], .830 against .826), while the paired per-page sign test on the same line is **significant in the
  positive direction** — **70 pages better, 29 worse, sign p 4.6e-05**. Both readings are quoted because they say
  different things: many pages improve by a little, and the average gain is too small for its own interval to clear
  0. The previous wake read this as "two passes already saturated the rebuild"; **the file's own sign test does not
  support that word** and it is withdrawn (the verifier's one downgrade of 2027-01-01_2025). Four minus one pass on
  the same pages is **+13.1 pt** [+8.4, +17.8], 87 / 13 (`gate1_heldout_B_minus_A.txt`, `…_B_minus_D.txt`).
- **NUMBERS AND NAMES STAY BOUND, AND KEEP IMPROVING** (360 pages, reported, deciding nothing;
  `gate1_binding_B_vs_A_vs_D.txt`). Numbers with both neighbours in order (n 330): 44.9 → 52.8 → **57.3%**, so four
  minus two passes **+4.5 pt** [+2.4, +6.7] and four minus one **+12.4 pt** [+9.9, +15.0]. Numbers rebuilt at all
  +4.2 pt, numbers with their label words +4.3 pt, capitalised names in order +2.9 pt [+1.1, +4.7]. Shuffle floors
  7.9 / 10.3%. Self-pair control **+0.0 pt** on all six lines.
- **FOUR PASSES EXIST AND THE TRAINING IS HEALTHY ON EVERY LINE** (job 208752, **64.05 GPU-h**, 2 d 16 h on one
  A100, **restart 0**, one single segment): 4,978 / 4,978 optimizer steps = **318,578 rows = 2 of 2 passes of this
  continuation = overall pass 4 of 4**, final epoch exactly 2.0, reported `train_loss` 0.7574. **0 NaN and 0 inf
  among 527 logged loss points** (range 0.6061–0.9369, last-10 mean 0.7462, largest gradient norm 18.91),
  0 traceback, 0 out-of-memory, 0 CUDA error in 7,105 log lines, config check **2 differences / 0 unexpected**
  (both allowed by the law: number of passes, start model), the task-mix line on all four data workers reproducing
  the control's mix (text 53%, image autoencoding 20.5%, describe 14.2%, find 9.4%, image continuation 4.9%),
  model written to `expQ/passes/B/model`. **Health only — it says nothing about passes.**
- **provisional: as a RECIPE, "run stage 2 for two passes" still needs ONE repeat.** The finetune is replicated
  (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run (seed 43):
  the two-pass run 206620 against the one-pass run campaign `firstshot` left on disk. Price of the missing
  repeat: **≈ 64 GPU-h for a second-seed stage-2 run, plus ≈ 22 GPU-h for its two finetunes**. Nobody has run it;
  this campaign cannot fund it. (The verifier confirms the claim is accurate and says it cannot be upgraded while
  no second stage-2 seed exists.)
- **GATE 2'S GUARDS FOR TWO PASSES: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600).
  Eleven of the twelve whole-set numbers are positive; the single negative is photographs at seed 43, **−0.4 pt**
  [−2.3, +1.5] (n 1,500, 92 won / 98 lost, p 0.717) — the rule needs a ≥ 1-pt loss with the CI wholly below 0, so
  it does not fire. Pooled: photographs **+0.000 pt** (180 won / 180 lost of n 3,000), single-passage text +1.2,
  HotpotQA at 10 paragraphs +2.9, house documents +3.4, held-out documents +3.7, charts +2.2 (judge accuracy, pt).
- **COMPRESSION IS HELD CONSTANT**: 107.10 slots per page, 8 tokens per slot, identical to the decimal in all four
  deciding reads (`expQ/passes/armC_slots_per_page.txt`); in the three no-finetune reads the slot counts are the
  same integers in every file (documents 646,042 over 6,000 pages = 107.67 per page, photographs 79,322 over 1,500
  = 52.88, text 80,003). None of the gain is bought with slots.
- **GATE 1(ii) FOR ARM A, BEFORE ANY FINETUNE, THE GAIN WAS ALREADY THERE: +2.9 pt on documents** (job 208640,
  1.52 GPU-h; `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`): `mm_docqa_1500_1m` **.633 against .603** [+0.7, +5.0],
  161 won / 117 lost, McNemar p 0.010; photographs +0.1 pt (p 0.941); single-passage text +0.1 pt (p 1.000).
- **THE PRE- AND POST-FINETUNE DIFFERENCES ARE NOT COMPARED BY ANY TEST** (different model pairs). What is
  stated: for two passes the head start **did not vanish** — campaign `firstshot`'s new dataset led by **+2.3 pt**
  on documents before its finetune (judge 60.3 against 58.0, n 1,500, [+0.1, +4.5]; **job 204653**, label
  `evalcheck`, ledger 2026-12-24, `EXPERIMENTS.md:2572`) and ended at −0.9 / 0.0 pt after it; here +2.9 pt before
  is followed by +2.08 pt pooled after.
- **GATE 1(i) FOR ARM A — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321), same metric
  and same 360 gold pages: **.794 against .749** [+2.3, +6.7], 210 better / 88 worse, sign p 1.2e-12. On the
  100 held-out dense PDF pages: **+12.7 pt** [+8.9, +16.6], 87 better / 13 worse. Null control **+0.000 pt**.
  Numbers with both neighbours in order 44.9 → 52.8 = +7.9 pt [+5.4, +10.4] (n 330); names in order +6.2 pt.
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
  2 differences from the one-pass control recipe, both allowed and both listed in the law. Smoke 208751:
  **20 of 20 steps**, COMPLETED 0:0 in 00:25:50 on one A100 = **0.43 GPU-h**, train_loss 0.7872, 0 NaN / inf,
  config check 3 differences / 0 unexpected, arm D's task mix. Plumbing only — it decides nothing about passes.
- **EVERY ARM-B FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training: the seven training-code md5s printed by
  arm B's own job equal arm A's run 206620 — `0c35864a 6edaec6d 2a1cc007 5a8bb256 c3ddfd97 62303305 29ad1852`
  (`pt_passes_208752.out` lines 6-12 against `pt_passes_206620.out` lines 6-12). Page rebuild: all **ten** recall
  md5s of job 211464 equal job 208321's, line for line (`recall_211464.out` lines 4-13). Answer read: the **six**
  eval-code md5s printed by arm B's read 211629 equal arm A's read 208640 and control D's read 201221, line for
  line — `a0a2a212 eval_seq.sbatch · 900ddc3e eval_mnt.sbatch · b46cb720 eval_mm_4b.sh · ef3c2b35
  eval_mm_docqa.py · 02bc8748 judge_mm_docqa.py · 2a1cc007 model.py`. **No control re-read is owed** by any of the
  three comparisons.
- **THE SIBLING CAMPAIGNS WERE TOLD ARM A'S RESULT**: news items `na03600` (the +2.08 pt decision with its guards
  and slot count) and `nc4767d` (the head start survived the finetune here, unlike campaign `firstshot`'s new
  dataset) were posted 2026-12-31 by `pisco:passes`; the on-disk record is
  `campaign_passes/ticks/2026-12-31_0225.log` **lines 37 and 39**, which echo both ids with their headlines.
  Whether `bidi` and `textonly` read them is not checkable from disk and is not claimed; both are switched off.

**Open, and running**

- **ARM B'S FINETUNE SMOKE, SEED 42.** Job **211774**, launched this wake at 22:38, RUNNING on homer-005,
  `scripts/passes/ft_passes.sbatch B 42 20` — 20 optimizer steps, `-p gpu --time 1:10:00`, ≈ 0.6 GPU-h expected.
  It is the launch line of arm A's smoke (job 208399) with the arm letter changed, and it is **plumbing only**:
  it checks that the four-pass start model loads into the finetune recipe and that the in-job config check passes
  before 11 GPU-h are spent on the real finetune. A smoke of this launcher prints `4 difference(s), 0 unexpected`
  (`known_issues.md`: the smoke adds `hf_training.max_steps` to the allowed list), not the 3 the law's health line
  names for a full finetune.
- **The training-loss curve of the four passes, HEALTH ONLY — a loss alone decides nothing (owner).** Stored and
  re-derivable: `expQ/passes/armB_curve_vs_armA_final.txt`, built from both runs' `trainer_state.json`
  (497 logged points each). Mean training loss over each whole pass of the 159,353 rows: pass 1 **0.9446**,
  pass 2 **0.7993** (arm A), pass 3 **0.7793**, pass 4 **0.7353** (arm B). Pass 3 − pass 2 = −0.020,
  pass 4 − pass 3 = −0.044. Arm B's learning-rate schedule restarts at pass 3, so these are NOT comparable rungs
  of one curve, and none of this is evidence about answers.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation"). Arm B runs its remaining cells unattended. The next
  owner-facing moment is arm B's gate-2 result.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 211774 | **B-ft, 20-step finetune smoke, seed 42 — THE LIVE CELL** | RUNNING | launched 22:38 | 20 steps of 28,000-row recipe | ≈ 0.6 GPU-h expected, `--time 1:10:00`; plumbing only |
| 211629 | **B, gate 1(ii): no-finetune answer read — READ, a report** | COMPLETED 0:0 | 01:49:17 | 3/3 sets × 1,500 questions, all judged | verdict `best`, **1.82 GPU-h**; documents **+0.0 pt** vs two passes, **+2.9** vs one |
| 211464 | **B, gate 1(i): page rebuild — DECIDED, releases the finetunes** | COMPLETED 0:0 | 02:09:49 | 360 gold + 100 held-out dense pages, 2 specs, 1 job | verdict `best`, **2.16 GPU-h**; **+2.8 pt** vs two passes, +7.3 vs one |
| 208752 | **B, four passes (continued) — THE MAIN CELL** | COMPLETED 0:0 | 2-16:03:12 | 4,978/4,978 steps = 318,578 rows = overall pass 4 of 4 | verdict `best`, **64.05 GPU-h**, restart 0 |
| 208751 | B, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:50 | 20/20 steps, train_loss 0.7872 | verdict `best`, **0.43 GPU-h**, plumbing only |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences, 0 unexpected | verdict `best`, **0 GPU-h** |
| 208640 | gate 1(ii) for ARM A, no-finetune read (report) | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0`, all judged | verdict `best`, 1.52 GPU-h; documents **+2.9 pt** |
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
None. The project's other live jobs are the expmon daemon (204808, unlabelled) and the Reranking project's
198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **TRAINED; gate 1 COMPLETE in both halves and it does not stop the arm** (page rebuild +2.8 pt vs two passes, no-finetune answers +0.0 pt vs two passes); the finetune smoke is running | health-list the smoke, then the two finetunes (seeds 42 and 43), then the four gate-2 reads |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
The per-wake cap is **1 submission**, so each of the next cells costs one wake. In order:

1. **Next wake (when 211774 ends, ≈ 30 min): health-list the smoke and launch arm B's finetune at seed 42** —
   `scripts/passes/ft_passes.sbatch B 42`, `-p gpu --time 13:30:00` (from job 208419's 11:09:37 × 1.2), ≈ 11 GPU-h.
   The smoke passes if it prints 20 / 20 steps, 0 NaN and `config_check … 0 unexpected`.
2. **Then the finetune at seed 43**, next wake (`ft_passes.sbatch B 43`, `--time 13:50:00` from 208456's 10:58:33,
   ≈ 11 GPU-h). `CAMP_MAX_TRAIN=2` allows both in flight, so the second goes out while the first runs.
3. **Then gate 2's four reads**, one per wake: the deciding read of the 5,000 document questions per seed
   (`scripts/lowrate/eval_rate.sbatch`, the command of arm C, ≈ 1.4 GPU-h each) and the six house sets per seed
   (`scripts/longdoc/eval_seq.sbatch`, ≈ 1.8 GPU-h each). Bar unchanged: pooled ≥ +1.0 pt with both seeds positive,
   no guard losing. Both pairings come free from files on disk: **B − D** (the law's bar) and **B − A** (the
   extra-passes question).
4. **Writing the answer.** A null is written **"two more passes continued from the two-pass model did not move
   documents"**, never "four passes do not help" — the schedule restart is a second difference and the clean
   1/2/4 ladder was costed at 160 GPU-h and refused at the checkpoint (`known_issues.md`, the schedule-restart row).
   The pre-finetune reading now in hand (+0.0 pt against two passes) is a hint in that direction and **no more**:
   the law makes it a report, and this project has already seen a pre-finetune difference fail to survive a
   finetune in the other direction.

## Decisions taken by the wake itself this time
- **Gate 1(ii) was read, paired and closed from files on disk at 0 GPU-h.** Six pairings (three sets × two
  comparators) plus a null self-pair through `scripts/paired_judge.py`, unedited, `python3 -I`, on the login node
  — `known_issues.md` row 117 measures these at seconds. The **arm was put first on every command line**, so the
  printed `diff` is arm − control and is quoted with its own sign (row 94).
- **The finetunes were launched despite the flat answer reading, because the law says so.** Gate 1 stops the arm
  only if **both** readings are inside ±1.2 pt; the page rebuild is +2.8 / +7.3 pt, so the stop cannot fire. The
  law also states the general reason: a pre-finetune read "only STOPS the campaign early; it never decides it",
  and the campaign's own precedent shows a pre-finetune difference changing sign through a finetune.
- **The identical whole-set score was checked before it was reported, not explained away.** Three proofs on
  existing files (per-source split, 115 / 115 won-lost counts, the model directory named in the log) establish that
  arms A and B produced different answers; a `known_issues.md` row now saves the next wake the same scare.
- **No control re-read was owed.** The six eval-code md5s printed by 211629 equal both twin reads line for line.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 211629`: COMPLETED 0:0, 01:49:17, homer-020, 1 × A100-SXM4-80GB = 1.82 GPU-h.
- `expQ/longdoc/eval_seq_211629.out` (5,188 lines): `=== eval_seq set <n> rc=0` three times, `judge_unparseable 0`
  three times, 0 `exceeds` / traceback / CUDA error, longest answer 1,950 / 1,384 / 2,520 characters with 0.13% of
  answers over 1,200 characters (bar ≤ 5% at the cap), judge `Qwen/Qwen3-8B` prompt `rubric` in all three files.
- New files this wake: `expQ/passes/gate1/gate1ii_nofinetune_B.txt` (the six pairings + the null),
  `expQ/passes/gate1ii_read_health_211629.txt`.
- Job 211774 RUNNING on homer-005, first optimizer step 256 s against arm A's smoke 208399 at 250.8 s for its own
  first step (which then settled to 87 s/step and finished 20 steps in 33 min), so the same shape and comfortably
  inside the 1:10:00 wall asked; `gpucap land a100 1` said yes with 7 free nodes.
- Disk 2.5 T free under the project (floor 200 G).

## Spend
- **171.6 GPU-h of 210 finished over 22 runs** (169.8 before this wake + 1.82 for the no-finetune read), plus
  ≈ 0.6 GPU-h committed in flight by job 211774. **22 cells of the law's ≈ 26.**
- Arm B needs ≈ 4 more cells after the smoke: 2 finetunes, 2 six-set reads, 2 deciding reads — 6 cells, taking the
  campaign to ≈ 28. `CAMP_MAX_CELLS` is advisory, not enforced, and the law's own per-arm list already adds up to
  more than 26; flagged so the overrun stays visible.
- Projected total to arm B's gate-2 decision: 171.6 + 0.6 (smoke) + 22 (finetunes) + 6.4 (gate-2 reads)
  ≈ **201 of 210**, leaving ≈ 9 h of margin.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 211774, arm B's finetune smoke. No code written or edited
  (`CAMP_PATCH_LINES=0`); nothing is owed `--after-commit`. No job killed, no owner file created or deleted,
  nothing written under another label's directory, no rule touched.
- Files written: this file, `NEXT`, `known_issues.md` (one new row), `docs/passes_results.md` (the header's
  "where it stands" paragraph, section 6's two stale lines, and section 7 extended with gate 1(ii)'s table and the
  new budget), `display_passes.html`, two artifacts under `expQ/passes/`, and ledger entries (`expmon note`,
  `expmon verdict`, `expmon probe`). `CAMPAIGN.md` unchanged this wake.

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is arm B's gate-2 result.
