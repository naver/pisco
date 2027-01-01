# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 29 · 2027-01-02 01:05 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: check the first finetune of the four-pass model, then start the second

Woken on the previous wake's plain timer (`wake-in 60`); no alert, no failure, no owner file.
**1 submission** (cap 1), **≈ 11 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job
killed, no owner file touched, the law untouched this wake.

Done this wake: the live seed-42 finetune (job 211864) was health-read from its own log before a second 11
GPU-hours were committed; **arm B's seed-43 finetune was launched** (job 211963, RUNNING on homer-012) — the last
training cell of the campaign; the four coming gate-2 reads were pairing-checked at 0 GPU-h
(`expQ/passes/gate2_B_pairing_preflight.txt`); the deliverable `docs/passes_results.md`, the display page and this
file were rewritten. The verifier raised nothing new this wake (both of its notes on the last STATE.md were
already dealt with and are repeated below).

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
- **GATE 1 IS COMPLETE AND IT RELEASED ARM B'S FINETUNES.** The law stops the arm only when **both** gate-1
  readings are inside ±1.2 pt (`CAMPAIGN.md` gate 1, with wake 25's arm-B clarification). Reading (i) is +2.8 pt
  against arm A and +7.3 against the control — outside the band either way — so the stop cannot fire, whatever
  reading (ii) says. The degradation guard (page recall ≤ −3 pt with its CI wholly below 0) is not close: recall
  is positive.
- **SO THE TWO READINGS OF ARM B POINT IN DIFFERENT DIRECTIONS** — more of the page goes **into** the slots
  (+2.8 pt rebuilt) and no more comes **out** as answers (+0.0 pt) before the finetune. The law makes the answer
  reading a report, never a decision, so the finetunes run. A flat pre-finetune reading has never been followed
  through a finetune in this project; the one precedent runs the other way (campaign `firstshot` led by +2.3 pt
  before its finetune and ended at −0.9 / 0.0 pt after it, job 204653). **Gate 2 decides.**
- **ARM B'S FINETUNE SMOKE PASSES — PLUMBING ONLY, IT DECIDES NOTHING ABOUT PASSES** (job 211774, COMPLETED 0:0
  in 00:37:42 on homer-005 = **0.63 GPU-h**; started 22:31:34, ended 23:09:16). 20 of 20 optimizer steps of the
  28,000-row finetune recipe (epoch 0.04582), `train_loss` 0.4509; **0 word-boundary NaN / inf in 4,476 log
  lines**, 0 traceback, 0 out-of-memory, 0 CUDA error. Config check `4 difference(s), 0 unexpected -> OK` — the
  three the law names for a finetune plus the smoke's own `hf_training.max_steps`, exactly as `known_issues.md`
  says a smoke prints. Evidence `expQ/passes/ft_B_s42_smoke_health_211774.txt`.
- **THE FOUR GATE-2 READS WILL PAIR WITH THEIR CONTROLS — CHECKED THIS WAKE AT 0 GPU-h**
  (`expQ/passes/gate2_B_pairing_preflight.txt`). For the deciding read, all **six** eval checksums are identical
  to control read 206673's log (`45f94e82 eval_rate.sbatch · b46cb720 eval_mm_4b.sh · ef3c2b35 eval_mm_docqa.py ·
  02bc8748 judge_mm_docqa.py · 2a1cc007 model.py · 5a8bb256 mm_collator.py`); for the six house sets, all **six**
  are identical to read 208589's (`a0a2a212 eval_seq.sbatch · 900ddc3e eval_mnt.sbatch` + the same four).
  `git status --porcelain` on all nine files (those plus `scripts/paired_judge.py`, `b1b5135d`) is empty.
  **No control re-read is owed**, so no GPU-hour of the remaining budget goes to pairing.
- **ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON, THE TWO EXTRA PASSES ADD A SMALL AMOUNT ON MOST PAGES**
  (reported, decides nothing). Four minus two passes: the average gain is **+0.4 pt** and its interval straddles 0
  ([−2.7, +3.1], .830 against .826), while the paired per-page sign test on the same line is **significant in the
  positive direction** — **70 pages better, 29 worse, sign p 4.6e-05**. Both readings are quoted because they say
  different things: many pages improve by a little, and the average gain is too small for its own interval to clear
  0. Four minus one pass on the same pages is **+13.1 pt** [+8.4, +17.8], 87 / 13
  (`gate1_heldout_B_minus_A.txt`, `…_B_minus_D.txt`).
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
  no second stage-2 seed exists, so it stays `provisional:` by construction.)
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
- **ARM B'S TWO STAGE-2 PLUMBING CELLS BOTH PASS, AT 0.43 GPU-h IN TOTAL.** Config check 208750 (0 GPU-h, CPU):
  exactly 2 differences from the one-pass control recipe, both allowed and both listed in the law. Smoke 208751:
  **20 of 20 steps**, COMPLETED 0:0 in 00:25:50 on one A100 = **0.43 GPU-h**, train_loss 0.7872, 0 NaN / inf,
  config check 3 differences / 0 unexpected, arm D's task mix. Plumbing only — it decides nothing about passes.
- **EVERY ARM-B FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training: the seven training-code md5s printed by
  arm B's own job equal arm A's run 206620 — `0c35864a 6edaec6d 2a1cc007 5a8bb256 c3ddfd97 62303305 29ad1852`
  (`pt_passes_208752.out` lines 6-12 against `pt_passes_206620.out` lines 6-12). Page rebuild: all **ten** recall
  md5s of job 211464 equal job 208321's, line for line. Answer read: the **six** eval-code md5s printed by arm B's
  read 211629 equal arm A's read 208640 and control D's read 201221. Finetunes: the seven md5s printed by the
  live seed-42 job 211864 equal **both** arm-A finetunes, 208419 and 208456, line for line
  (`2b2a9f00 ft_mm_4b.sh · 6edaec6d train.py · 2a1cc007 model.py · 5a8bb256 mm_collator.py · c3ddfd97 mm_utils.py ·
  73b7d922 ft_passes.sbatch · 29ad1852 config_check.py`), so both seeds will pair with their own control.
- **THE SIBLING CAMPAIGNS WERE TOLD ARM A'S RESULT**: news items `na03600` (the +2.08 pt decision with its guards
  and slot count) and `nc4767d` (the head start survived the finetune here, unlike campaign `firstshot`'s new
  dataset) were posted 2026-12-31 by `pisco:passes`; the on-disk record is
  `campaign_passes/ticks/2026-12-31_0225.log` **lines 37 and 39**, which echo both ids with their headlines.
  Whether `bidi` and `textonly` read them is not checkable from disk and is not claimed; both are switched off.

**Open, and running**

- **BOTH FINETUNES OF THE FOUR-PASS MODEL ARE TRAINING — the last two training cells of the campaign.** Each runs
  `scripts/passes/ft_passes.sbatch B <seed>` unedited, `-p gpu --time 14:00:00`, ≈ 11 GPU-h, on 28,000 rows = 437
  optimizer steps = 1 epoch, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, from `expQ/passes/B/model` (the
  four-pass stage 2). The only difference from the one-pass control finetune `expQ/firstshot/ft_D_s<seed>` is the
  start model.

  | seed | job | started | node | state at 01:05 | writes |
  |---|---|---|---|---|---|
  | 42 | **211864** | 2027-01-01 23:30 | homer-018 | 55 of 437 steps (13%), ≈ 89 s/step, ≈ 9.5 h left | `expQ/passes/ft_B_s42/` |
  | 43 | **211963** | 2027-01-02 00:59:40 | homer-012 | launched this wake, RUNNING seconds after submit | `expQ/passes/ft_B_s43/` |

- **SEED 42 IS HEALTHY ON EVERY LINE THE LAW ASKS FOR, read this wake before the second 11 GPU-h were committed**
  (`expQ/passes/ft_passes_211864.out`, 4,418 lines): in-job config check **`3 difference(s), 0 unexpected -> OK`**
  — what a FULL finetune must print, against the smoke's 4 — with all three names allowed (`model_name_or_path`,
  `torch_dtype`, `frozen_base_dtype`); `[pisco] loaded trainable state from …/expQ/passes/B/model` at line 136, so
  the four-pass model and not arm A's was loaded; **0 word-boundary NaN / inf, 0 traceback, 0 out-of-memory, 0 CUDA
  error**; first five logged training losses 0.5146 / 0.4655 / 0.3950 / 0.3863 / 0.3515 at grad norms 0.11–0.63,
  beside arm A's twin finetune 208419 on the same rows and learning rates, 0.5224 / 0.4773 / 0.3888 / 0.4199 /
  0.3888. **A training loss decides nothing (owner's rule): this is health only.**
- **The training-loss curve of the four passes, HEALTH ONLY.** Stored and re-derivable:
  `expQ/passes/armB_curve_vs_armA_final.txt`, built from both runs' `trainer_state.json` (497 logged points each).
  Mean training loss over each whole pass of the 159,353 rows: pass 1 **0.9446**, pass 2 **0.7993** (arm A),
  pass 3 **0.7793**, pass 4 **0.7353** (arm B). Arm B's learning-rate schedule restarts at pass 3, so these are NOT
  comparable rungs of one curve, and none of this is evidence about answers.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation"). Arm B runs its remaining cells unattended. The next
  owner-facing moment is arm B's gate-2 result.

## What the verifier asked for, and what this wake did

The verifier's pass on the last STATE.md (`VERIFY.md` of 2027-01-01_2325) found **24 of 26 claims supported, 2
provisional, 0 unsupported**, and raised one checkable slip, now corrected.
- **The missing stage-2 repeat** — kept, still `provisional:` by construction: it cannot be upgraded while no
  second stage-2 seed exists anywhere in the label's runs. Written above with the prefix and with its price.
- **The live seed-42 finetune** — the verifier re-derived it as real and healthy from the queue and the job's own
  log. It is now read in detail (above) and still running.
- **Slip corrected:** the last STATE.md said job 211864 was "submitted 23:36"; the queue and `sacct` give
  **START 2027-01-01T23:30:12**. Every line of this file now uses 23:30.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 211963 | **B-ft, finetune seed 43 — LAUNCHED THIS WAKE** | RUNNING | started 00:59:40 | 437 steps = 28,000 rows = 1 epoch | ≈ 11 GPU-h expected, `--time 14:00:00`, homer-012 |
| 211864 | **B-ft, finetune seed 42 — LIVE** | RUNNING | started 23:30 | 55 of 437 steps = 13% | ≈ 11 GPU-h expected, healthy, homer-018 |
| 211774 | B-ft, 20-step finetune smoke, seed 42 | COMPLETED 0:0 | 00:37:42 | 20/20 steps, train_loss 0.4509 | verdict `best`, **0.63 GPU-h**, plumbing only |
| 211629 | **B, gate 1(ii): no-finetune answer read — a report** | COMPLETED 0:0 | 01:49:17 | 3/3 sets × 1,500 questions, all judged | verdict `best`, **1.82 GPU-h**; documents **+0.0 pt** vs two passes, **+2.9** vs one |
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
198427. Neither was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **TRAINED; gate 1 complete and it does not stop the arm; BOTH finetunes training** | nothing to launch until a finetune ends; then its two gate-2 reads |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
The per-wake cap is **1 submission**, so each of the four remaining cells costs one wake. Nothing can be launched
before a finetune ends — both gate-2 reads of a seed need that seed's trained model. In order:

1. **When job 211864 (seed 42) ends** — expected around 10:30 on 2027-01-02: health-list it (437/437 steps =
   28,000 rows = 1 epoch, 0 NaN, config check 3 differences / 0 unexpected, last-10 loss beside the control's),
   then launch **the deciding read of the 5,000 document questions for seed 42** — `scripts/lowrate/eval_rate.sbatch`
   through a pointer dir under `expQ/passes/`, the command of arm C, `--env MNT=512 --exclude=homer-[005-009]`,
   ≈ 1.4 GPU-h. Its six eval checksums were verified identical to control 206673's this wake.
2. **Then, one per wake:** the six house sets for seed 42 (`scripts/longdoc/eval_seq.sbatch`, ≈ 1.8 GPU-h), and the
   same two reads for seed 43 once 211963 ends (expected around 12:00).
3. **The decision.** Bar unchanged: on the 5,000 questions the pooled difference of the two seeds ≥ **+1.0 pt**
   with **both seeds positive**, and no guard set losing ≥ 1 pt with its CI wholly below 0. Both pairings come free
   from files on disk: **B − D** (the law's written bar) and **B − A** (the extra-passes question).
4. **Writing the answer.** A null is written **"two more passes continued from the two-pass model did not move
   documents"**, never "four passes do not help" — the schedule restart is a second difference and the clean
   1/2/4 ladder was costed at 160 GPU-h and refused at the checkpoint (`known_issues.md`, the schedule-restart row).
   The pre-finetune reading in hand (+0.0 pt against two passes) is a hint in that direction and **no more**.

## Decisions taken by the wake itself this time
- **The second 11 GPU-hours were committed only after the first finetune's OWN log was read**, not after the
  smoke's: the full run must print `3 difference(s), 0 unexpected` where the smoke prints 4, and it does
  (`known_issues.md`, the 4-vs-3 row). The start-model line and the first 55 steps were read too.
- **`--factor seed=43` was added to the launch.** `expmon launch --dry-run` warned that the new job carried the
  same factors as 211864 and that the grid would show the two seeds as one cell — the launcher passes the seed
  positionally and expmon does not record post-script arguments. The flag changes nothing in the submitted
  `sbatch` line (verified in the dry run, identical before and after) and only separates the two rows. Logged as a
  +1 of gripe `f56b72d5`.
- **The gate-2 pairing pre-flight was run now, not at read time**, because it is free (`md5sum` + `git status`, no
  GPU, no pixi) and because a difference would owe a control re-read that costs GPU-hours the budget has little
  room for. All twelve checksums are identical; artifact `expQ/passes/gate2_B_pairing_preflight.txt`.
- **Both finetunes run at once.** `CAMP_MAX_TRAIN=2` allows it, `gpucap land a100 1` reported 10 free nodes and 1
  of the 8 per-user GPU slots in use, and running them in parallel saves ~11 h of wall clock on the campaign's
  last training stage.

## Health evidence this wake (numbers, not adjectives)
- `expQ/passes/ft_passes_211864.out` (4,418 lines at 00:56): `[config_check] 3 difference(s), 0 unexpected -> OK`
  at line 98 with the three names ALLOWED; `[pisco] loaded trainable state from
  /beegfs/scratch/user/hdejean/pisco/expQ/passes/B/model` at line 136; step 55 of 437 at 89–91 s/it; losses
  0.5146 → 0.3515 over steps 10–50; 0 `nan`/`inf` word-boundary hits, 0 traceback, 0 `out of memory`,
  0 `CUDA error`.
- The seven finetune code md5s of 211864 equal **both** 208419's and 208456's, line for line (printed above).
- `expmon launch --dry-run` printed `partition=gpu constraint=- exclude=- time=14:00:00 gres=gpu:1 cpus=8 mem=96G`,
  submit line `sbatch -p gpu --time 14:00:00 scripts/passes/ft_passes.sbatch B 43`; job 211963 was RUNNING on
  homer-012 when checked seconds after submit (START 2027-01-02T00:59:40), TIME_LEFT 13:59:46.
- `expQ/passes/ft_B_s43` did not exist before the launch, so the launcher's overwrite guard was not in play.
- New file this wake: `expQ/passes/gate2_B_pairing_preflight.txt` (12 checksum comparisons + `git status`).
- `gpucap land a100 1`: yes, 10 free nodes, per-user GPU cap gpu=8 with 1 in use. Disk 2.4 T free (floor 200 G).

## Spend
- **172.2 GPU-h of 210 finished over 23 runs**; `sacct` counting the running job's elapsed time reads 173.3.
  **≈ 22 GPU-h are committed in flight** by the two finetunes. **24 cells** launched of the law's ≈ 26.
- Arm B needs 4 more cells after the two finetunes (2 deciding reads + 2 six-set reads), taking the campaign to
  **≈ 28 cells**. `CAMP_MAX_CELLS` is advisory, not enforced, and the law's own per-arm list already adds up to
  more than 26; flagged so the overrun stays visible.
- Projected total to arm B's gate-2 decision: 172.2 + 22 (the two finetunes) + 6.4 (four reads) ≈ **201 of 210**,
  leaving ≈ 9 h of margin.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 211963, arm B's seed-43 finetune. No code written or edited
  (`CAMP_PATCH_LINES=0`); nothing is owed `--after-commit`. No job killed, no owner file created or deleted,
  nothing written under another label's directory, no rule touched, no hook refusal hit.
- Files written: this file, `NEXT`, `docs/passes_results.md` (the header's "where it stands" paragraph and
  section 7's "What is still to clear", including its budget paragraph), `display_passes.html`,
  `expQ/passes/gate2_B_pairing_preflight.txt`, and ledger entries (`expmon note`, `expmon campaign point`).
  `CAMPAIGN.md` and `known_issues.md` unchanged this wake — no new symptom appeared.

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is arm B's gate-2 result.
