# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 31 · 2027-01-02 12:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: both jobs it waited on ended — read the first deciding number of arm B, start the second

Woken by the condition the last wake wrote (`wake-when job:211963,212623`); no alert, no failure, no owner file.
**1 submission** (cap 1), **≈ 1.4 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job
killed, no owner file touched, the law untouched this wake.

Done this wake: the seed-43 finetune (job 211963) ended COMPLETED 0:0, was health-read from its own files and
verdicted `best`; **gate 2's first deciding read came back** (job 212623) and was paired at 0 GPU-h against both
comparators; **gate 2's second deciding read was launched** (job 212647, the 5,000 document questions on the
seed-43 finetune). Artifacts written: `expQ/passes/ft_B_s43_health_211963.txt`,
`gate2_s42_B_read_health_212623.txt`, `gate2_s42_B_minus_D_5000.txt`, `gate2_s42_B_minus_A_5000.txt`,
`gate2_s42_null_BvsB.txt`, `gate2_s42_B_splits.txt`, `gate2_s42_B_gap_to_uncompressed.txt`,
`gate2_s42_B_slots_per_page.txt`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **TWO PASSES OF PAGE PRETRAINING BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt judge accuracy**, pooled over two
  finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.687 against .667**,
  [+1.37, +2.83], 844 won / 636 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  jobs 208587 / 208588 against 206673 / 206773), both seeds positive (**+2.64** and **+1.52**). The owner's bar
  (2026-12-28) is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until that day. A read-only verifier re-derived every number of this measurement from the named files, twice.
- **FOUR PASSES BEAT ONE PASS BY +3.0 pt ON DOCUMENT ANSWERS — AND BEAT TWO PASSES BY +0.4 pt, WHICH IS NOTHING
  (first of the two seeds).** Job 212623, the 5,000 document questions on the seed-42 finetune of the four-pass
  model, judge accuracy **.6952** (infographics .5345, scanned pages .7791, slides .7720), **1.44 GPU-h**.
  Paired per question, arm FIRST so the printed difference is arm minus reference:
  · **against the ONE-pass control D (the law's written bar): +3.04 pt** [+1.97, +4.11], .695 against .665,
    452 questions won / 300 lost, McNemar p < 0.001 (`expQ/passes/gate2_s42_B_minus_D_5000.txt`);
  · **against arm A's TWO passes at the same finetune seed (the extra-passes question): +0.40 pt**
    [−0.61, +1.41], .695 against .691, 339 won / 319 lost, **p 0.459** — no change registered
    (`gate2_s42_B_minus_A_5000.txt`). Arm A's own seed-42 number against the same control was +2.64 pt, so on
    this seed the third and fourth pass add 0.4 pt of the 3.0.
  · Null control, arm B's file against itself: **+0.000 pt** on every line (`gate2_s42_null_BvsB.txt`).
  **ONE SEED OF TWO — the campaign decides on the pooled pair; seed 43's read is job 212647, running.**
- **ARM B'S SEED-42 READ IS HEALTHY AND PAIRS WITH ITS CONTROLS** (`gate2_s42_B_read_health_212623.txt`):
  5,000 of 5,000 rows judged, `judge_unparseable` 0, **0 `exceeds`** and 0 traceback in 5,607 log lines, rc=0,
  longest answer 1,386 characters against a 512-token cap (1 answer of 5,000 over 1,000 characters), and the six
  eval-code md5s printed by the job itself equal control read 206673's line for line, with the `FACTORS` line
  identical but for `ckpt`. Compression identical in all three paired files: **107.10 slots per page at 8 tokens
  per slot** (2,141,991 slots over 20,000 pages, mean 428.40 slots per question, `gate2_s42_B_slots_per_page.txt`).
- **ARM B'S SEED-42 SPLIT, THE ONE THE OWNER ASKS FOR, BOTH HALVES POSITIVE AGAINST THE ONE-PASS CONTROL AND FLAT
  AGAINST TWO PASSES** (`gate2_s42_B_splits.txt`, `parts.json`): against one pass, older questions (n 1,865)
  **+3.97 pt** [+2.12, +5.82] and new questions (n 3,135) **+2.49 pt** [+1.18, +3.80]; against two passes, older
  **−0.38 pt** [−2.09, +1.34] and new **+0.86 pt** [−0.38, +2.10]. The 1,500 gating questions inside the set:
  +3.47 pt against one pass, **−0.67 pt** against two.
- **BOTH OF ARM B'S FINETUNES ARE TRAINED AND PASS EVERY LINE OF THE LAW'S HEALTH LIST.**
  Seed 42 (job 211864, **11.27 GPU-h**, `expQ/passes/ft_B_s42_health_211864.txt`) and seed 43 (job 211963,
  COMPLETED 0:0 in **11:04:43** on homer-012 = **11.08 GPU-h**, `expQ/passes/ft_B_s43_health_211963.txt`). Each:
  **437 of 437 optimizer steps = 27,968 rows = final epoch exactly 1.0** (437 × 64 accumulation × batch 1; seed
  43's own `train_samples_per_second` 0.703 × 3.975e+04 s = 27,944), in-job config check
  **`3 difference(s), 0 unexpected -> OK`** with the three names the law allows, **0 word-boundary NaN and 0 inf**
  (4,741 log lines at seed 42, 5,516 at seed 43), 0 traceback, 0 out-of-memory, 0 CUDA error, 43 logged gradient
  norms with **none zero** (seed 43: min 0.0923, max 0.3828). Both jobs' own logs name the start model they loaded,
  `expQ/passes/B/model` (the four-pass stage 2). Models written to `expQ/passes/ft_B_s42/model` and
  `…/ft_B_s43/model` (`decoder_state.pt` 1.58 GB, `connector.pt` 42 MB, `compressor/`). Health only, deciding
  nothing: `train_loss` 0.3624 / 0.3659 against arm A's twins 0.3814 (seed 42) and 0.3779 (seed 43).
- **A THIRD AND A FOURTH PASS STILL ADD TO THE PAGE REBUILD: +2.8 pt over two passes** (job 211464, **2.16 GPU-h**;
  `expQ/passes/gate1/gate1_gold_B_minus_A.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: **.822 against .794** [+1.0, +4.6], 188 pages better / 98 worse,
  sign p 1.1e-07. Against the one-pass control: **.822 against .749 = +7.3 pt** [+5.6, +9.2], 246 / 57, p 3.9e-29
  (`gate1_gold_B_minus_D.txt`). Per source, four minus two passes: infographics +3.9, scanned pages +3.5,
  slides +1.0 pt. **Null control** — arm B's own file paired against itself — **+0.000 pt** on every line.
- **BUT THE SAME TWO EXTRA PASSES ANSWER NO MORE OF THE PAGE BEFORE THE FINETUNE: +0.0 pt** (job 211629,
  **1.82 GPU-h**; `expQ/passes/gate1/gate1ii_nofinetune_B.txt`). The four-pass stage-2 model read with **no
  finetune at all** on the 1,500 document questions scores **.6327 against arm A's .6327** — 115 questions won,
  115 lost, McNemar p 1.000, [−1.9, +1.9] pt. Against the one-pass control it is **+2.9 pt** [+0.7, +5.0]
  (161 / 117, p 0.010) — **the same +2.9 pt two passes already had** (job 208640). Photographs four minus two
  **+1.5 pt** (p 0.073), single-passage text **+0.5 pt**. Null self-pair **+0.000 pt**. The identical whole-set
  document score is a **coincidence, not a duplicate file**: the per-source split differs (infographics .476 vs
  .462, scanned pages .704 vs .720, slides .718 vs .716), 230 of 1,500 verdicts changed and cancelled, and the log
  names the model directory it loaded.
- **THE PRE-FINETUNE READING AND THE FIRST POST-FINETUNE READING AGREE FOR ARM B** (no test compares them — they
  are different model pairs). Before the finetune the two extra passes gave **+0.0 pt** on 1,500 document
  questions; after it, at seed 42, **+0.40 pt** on 5,000. Both are inside their intervals of 0. The campaign's
  law makes the pre-finetune read a report only, and the precedent in this project runs the other way (campaign
  `firstshot` led by +2.3 pt before its finetune and ended at −0.9 / 0.0 pt after it, job 204653,
  `EXPERIMENTS.md:2572`), so the agreement is noted, not used as evidence.
- **GATE 1 IS COMPLETE AND IT RELEASED ARM B'S FINETUNES.** The law stops the arm only when **both** gate-1
  readings are inside ±1.2 pt (`CAMPAIGN.md` gate 1, with wake 25's arm-B clarification). Reading (i) is +2.8 pt
  against arm A and +7.3 against the control — outside the band either way — so the stop cannot fire, whatever
  reading (ii) says. The degradation guard (page recall ≤ −3 pt with its CI wholly below 0) is not close.
- **SO THE TWO READINGS OF ARM B POINT IN DIFFERENT DIRECTIONS** — more of the page goes **into** the slots
  (+2.8 pt rebuilt) and no more comes **out** as answers (+0.0 pt before the finetune, +0.4 pt after it at one
  seed). Rebuilding more of a page is not the same as answering more about it.
- **ARM B'S FINETUNE SMOKE PASSES — PLUMBING ONLY, IT DECIDES NOTHING ABOUT PASSES** (job 211774, COMPLETED 0:0
  in 00:37:42 = **0.63 GPU-h**): 20 of 20 steps of the 28,000-row recipe (epoch 0.04582), `train_loss` 0.4509,
  0 word-boundary NaN / inf in 4,476 log lines, config check `4 difference(s), 0 unexpected` — the law's three
  plus the smoke's own `hf_training.max_steps`, exactly as `known_issues.md` says a smoke prints.
- **ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON, THE TWO EXTRA PASSES ADD A SMALL AMOUNT ON MOST PAGES**
  (reported, decides nothing). Four minus two passes: average **+0.4 pt**, interval straddling 0 ([−2.7, +3.1],
  .830 against .826), while the paired per-page sign test on the same line is positive — **70 pages better, 29
  worse, sign p 4.6e-05**. Four minus one pass on the same pages: **+13.1 pt** [+8.4, +17.8], 87 / 13.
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
  the control's mix (text 53%, image autoencoding 20.5%, describe 14.2%, find 9.4%, image continuation 4.9%).
  **Health only — it says nothing about passes.**
- **THE GAP TO THE UNCOMPRESSED DECODER, seed 42, four passes: 12.2 pt** (uncompressed .817 against .695;
  `gate2_s42_B_gap_to_uncompressed.txt`, n 5,000, [+10.9, +13.4]), against 12.6 pt for two passes and 15.2 pt for
  one. The owner's "good enough" bar is within 2 pt of the uncompressed decoder, so the compressed model is still
  far outside it.
- **provisional: as a RECIPE, "run stage 2 for two passes" still needs ONE repeat.** The finetune is replicated
  (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run (seed 43):
  the two-pass run 206620 against the one-pass run campaign `firstshot` left on disk. Price of the missing
  repeat: **≈ 64 GPU-h for a second-seed stage-2 run, plus ≈ 22 GPU-h for its two finetunes**. Nobody has run it;
  this campaign cannot fund it.
- **GATE 2'S GUARDS FOR TWO PASSES: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600).
  Eleven of the twelve whole-set numbers are positive; the single negative is photographs at seed 43, **−0.4 pt**
  [−2.3, +1.5] (n 1,500, 92 won / 98 lost, p 0.717) — the rule needs a ≥ 1-pt loss with the CI wholly below 0, so
  it does not fire. Pooled: photographs **+0.000 pt** (180 / 180 of n 3,000), single-passage text +1.2, HotpotQA
  at 10 paragraphs +2.9, house documents +3.4, held-out documents +3.7, charts +2.2 (judge accuracy, pt).
  **Arm B's own guards are not read yet** — they are the two remaining cells.
- **COMPRESSION IS HELD CONSTANT**: 107.10 slots per page, 8 tokens per slot, identical to the decimal in all five
  deciding reads read so far (`armC_slots_per_page.txt`, `gate2_s42_B_slots_per_page.txt`); in the three
  no-finetune reads the slot counts are the same integers in every file (documents 646,042 over 6,000 pages =
  107.67 per page, photographs 52.88, text 80,003). None of the gain is bought with slots.
- **GATE 1(ii) FOR ARM A, BEFORE ANY FINETUNE, THE GAIN WAS ALREADY THERE: +2.9 pt on documents** (job 208640,
  1.52 GPU-h): `mm_docqa_1500_1m` **.633 against .603** [+0.7, +5.0], 161 won / 117 lost, McNemar p 0.010;
  photographs +0.1 pt, single-passage text +0.1 pt.
- **GATE 1(i) FOR ARM A — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321), same metric
  and same 360 gold pages: **.794 against .749** [+2.3, +6.7], 210 better / 88 worse, sign p 1.2e-12. On the
  100 held-out dense PDF pages: **+12.7 pt** [+8.9, +16.6], 87 / 13. Null control **+0.000 pt**. Numbers with both
  neighbours in order 44.9 → 52.8 = +7.9 pt [+5.4, +10.4] (n 330); names in order +6.2 pt.
- **THE OLD / NEW SPLIT FOR TWO PASSES, POOLED, BOTH HALVES POSITIVE** (`gate2_pooled_splits.txt`): older
  questions (n 3,730) **+3.49 pt** [+2.23, +4.72], new questions (n 6,270) **+1.24 pt** [+0.30, +2.12].
- **ARM A IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no preemption): 4,978
  of 4,978 steps = **318,578 rows = 2 of 2 passes**, final epoch exactly 2.0; 0 NaN / inf in 527 logged points;
  0 OOM; 0 traceback; config check 1 difference / 0 unexpected. Its two finetunes (208419, 208456) each ran
  437 of 437 steps = 27,968 rows = 1.0 epoch, config check 3 differences / 0 unexpected, 0 NaN.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back
  each control model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive
  uncompressed minus control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by only +0.4 pt
  [−0.6, +1.3] on this set.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **ARM B'S TWO STAGE-2 PLUMBING CELLS BOTH PASS, AT 0.43 GPU-h IN TOTAL.** Config check 208750 (0 GPU-h, CPU):
  exactly 2 differences from the one-pass control recipe, both allowed and both listed in the law. Smoke 208751:
  **20 of 20 steps**, 00:25:50 = **0.43 GPU-h**, train_loss 0.7872, 0 NaN / inf, config check 3 differences /
  0 unexpected, arm D's task mix. Plumbing only.
- **EVERY ARM-B FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training: the seven training-code md5s printed by
  arm B's own job equal arm A's run 206620 (`pt_passes_208752.out` lines 6-12 against `pt_passes_206620.out`).
  Page rebuild: all **ten** recall md5s of job 211464 equal job 208321's. No-finetune read: the **six** eval-code
  md5s of read 211629 equal arm A's 208640 and control D's 201221. Finetunes: the seven md5s printed by job 211864
  equal both arm-A finetunes, and this wake's check shows job **211963**'s seven equal arm A's seed-43 twin 208456
  line for line (`2b2a9f00 · 6edaec6d · 2a1cc007 · 5a8bb256 · c3ddfd97 · 73b7d922 · 29ad1852`), git clean on all
  seven. Deciding reads: the six eval-code md5s printed by read **212623** equal control 206673's
  (`45f94e82 · b46cb720 · ef3c2b35 · 02bc8748 · 2a1cc007 · 5a8bb256`); re-measured this wake on the working tree
  with `scripts/paired_judge.py` at `b1b5135d` and `scripts/longdoc/eval_seq.sbatch` at `a0a2a212` — the same
  value the four earlier six-set reads printed (208589, 208600, 211629, 208640) — and `git status --porcelain`
  empty on all eight. **No control re-read is owed.**
- **THE SIBLING CAMPAIGNS WERE TOLD ARM A'S RESULT**: news items `na03600` (the +2.08 pt decision with its guards
  and slot count) and `nc4767d` (the head start survived the finetune here, unlike campaign `firstshot`'s new
  dataset) were posted 2026-12-31 by `pisco:passes`; the on-disk record is
  `campaign_passes/ticks/2026-12-31_0225.log` **lines 37 and 39**. Whether `bidi` and `textonly` read them is not
  checkable from disk and is not claimed; both are switched off.

**Open, and running**

| what | job | started | node | state | expected |
|---|---|---|---|---|---|
| **gate 2, deciding read 2 of 4: the 5,000 document questions on the seed-43 finetune of the four-pass model** | **212647** | 2027-01-02 13:14 | gpu-be | submitted this wake | ≈ 1 h 26 min = **1.4 GPU-h**, ends ≈ 14:45 |

- **Read 212647 was launched argument for argument as the files it will be paired with.** Launcher
  `scripts/lowrate/eval_rate.sbatch`, arguments `<expQ/passes/ft_B_s43/model> pisco PX=1003520
  eval_data/mm_docqa_5000_bal_1m`, `--env MNT=512`, `-p gpu-be --exclude=homer-[005-009]`, `--time 2:05:00`. The
  `--time` is measured, not guessed: the same launcher read the same set in 01:25:47 (control 206773), 01:25:06
  (arm A's 208588) and 01:26:10 (arm B's seed-42 twin 212623). The dry run printed
  `partition=gpu-be constraint=- exclude=homer-[005-009] time=2:05:00 gres=gpu:1 cpus=4 mem=16G`, identical to
  the seed-42 read's. It pairs against **control read 206773** (.6684 — the law's written bar) and against
  **arm A's read 208588** (.6836 — the extra-passes question); both files are on disk, so both pairings cost
  0 GPU-h.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation"). The next owner-facing moment is arm B's gate-2
  result, which needs seed 43's read plus the two guard reads.

## What the verifier asked for, and what this wake did

The 2027-01-02_1055 pass found **0 unsupported** claims and 3 provisional ones. All three are answered:

1. *"a flat pre-finetune reading has never been followed through a finetune in this project" has no backing in
   the grid.* **Removed.** The bullet now states only what is measured (+2.8 pt rebuilt, +0.0 pt answered before
   the finetune, +0.4 pt after it at seed 42) and the one precedent that is on record with its job id.
2. *"the four gate-2 reads pair" while only one exists.* **Narrowed to the files that exist**: the pairing claim
   now names read 212623's own printed checksums and the working-tree re-measurement behind read 212647, and says
   the two guard reads are not read yet.
3. *the missing stage-2 repeat stays provisional by construction.* **Kept, still prefixed `provisional:`** — no
   second stage-2 seed exists anywhere in the label's 26 runs.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 212647 | **gate 2, deciding read seed 43 — LAUNCHED THIS WAKE** | submitted 13:14 | 5,000 document questions, one job | ≈ 1.4 GPU-h expected, `--time 2:05:00` |
| 212623 | **gate 2, deciding read seed 42 — READ AND PAIRED** | COMPLETED 0:0 | 01:26:10 | 5,000/5,000 judged, **.6952** | verdict `best`, **1.44 GPU-h**; **+3.04 pt** vs one pass, **+0.40 pt** vs two |
| 211963 | **B-ft, finetune seed 43 — DONE AND HEALTHY** | COMPLETED 0:0 | 11:04:43 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, **11.08 GPU-h**, model at `expQ/passes/ft_B_s43/model` |
| 211864 | **B-ft, finetune seed 42 — DONE AND HEALTHY** | COMPLETED 0:0 | 11:16:30 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, **11.27 GPU-h** |
| 211774 | B-ft, 20-step finetune smoke, seed 42 | COMPLETED 0:0 | 00:37:42 | 20/20 steps, train_loss 0.4509 | verdict `best`, **0.63 GPU-h**, plumbing only |
| 211629 | **B, gate 1(ii): no-finetune answer read — a report** | COMPLETED 0:0 | 01:49:17 | 3/3 sets × 1,500 questions | verdict `best`, **1.82 GPU-h**; documents **+0.0 pt** vs two passes, **+2.9** vs one |
| 211464 | **B, gate 1(i): page rebuild — DECIDED, releases the finetunes** | COMPLETED 0:0 | 02:09:49 | 360 gold + 100 held-out dense pages | verdict `best`, **2.16 GPU-h**; **+2.8 pt** vs two passes, +7.3 vs one |
| 208752 | **B, four passes (continued) — THE MAIN CELL** | COMPLETED 0:0 | 2-16:03:12 | 4,978/4,978 steps = 318,578 rows = overall pass 4 of 4 | verdict `best`, **64.05 GPU-h**, restart 0 |
| 208751 | B, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:50 | 20/20 steps | verdict `best`, **0.43 GPU-h** |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences, 0 unexpected | verdict `best`, **0 GPU-h** |
| 208640 | gate 1(ii) for ARM A, no-finetune read (report) | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0` | verdict `best`, 1.52 GPU-h; documents **+2.9 pt** |
| 208600 | gate 2, guards, seed 43 (arm A) | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0` | verdict `best`, 1.77 GPU-h; no set loses |
| 208589 | gate 2, guards, seed 42 (arm A) | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0` | verdict `best`, 1.76 GPU-h; no set loses |
| 208588 | gate 2, deciding read, seed 43 (arm A) | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt** |
| 208587 | gate 2, deciding read, seed 42 (arm A) | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt** |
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
| **B. four passes (continued)** | **TRAINED, both finetunes done; gate 2 read 1 of 4 in hand: +3.0 pt vs one pass, +0.4 pt vs two at seed 42** | pair read 212647 when it ends, then the two guard reads; the arm is decided on the pooled two-seed number |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
The per-wake cap is **1 submission**, so each of the two remaining cells costs one wake. In order:

1. **When job 212647 ends** (≈ 14:45): health-list it (5,000 rows judged, `judge_unparseable` 0, 0 `exceeds`,
   the six md5s), pair it at 0 GPU-h against **206773** (B − D, the law's bar) and **208588** (B − A, the
   extra-passes question), pool the two seeds into the 10,000 question-seed pairs the bar is written on, and
   spend the wake's single submission on **the six house sets for seed 42** (`scripts/longdoc/eval_seq.sbatch`,
   `--env MNT=512 --env PX=1003520`, ≈ 1.8 GPU-h), which carry the guards.
2. **Then:** the six house sets for seed 43, same launcher and set order (≈ 1.8 GPU-h).
3. **The decision.** Bar unchanged: on the 5,000 questions the pooled difference of the two seeds ≥ **+1.0 pt**
   with **both seeds positive**, and no guard set losing ≥ 1 pt with its CI wholly below 0. Both pairings come
   free from files on disk: **B − D** (the law's written bar, already +3.04 pt at seed 42) and **B − A** (the
   extra-passes question, +0.40 pt at seed 42). On the law's literal wording arm B is on course to PASS against
   the one-pass control; the question the campaign was asked — *do a third and a fourth pass add anything to the
   second?* — is on course to answer **no**, and both numbers must be reported side by side.
4. **Writing the answer.** A null is written **"two more passes continued from the two-pass model did not move
   documents"**, never "four passes do not help" — the schedule restart is a second difference and the clean
   1/2/4 ladder was costed at 160 GPU-h and refused at the checkpoint (`known_issues.md`, the schedule-restart
   row).

## Decisions taken by the wake itself this time
- **The seed-43 read was launched on the finetune's OWN log, not on the smoke's evidence**: the full run must
  print `3 difference(s), 0 unexpected` where a smoke prints 4, and it does (`ft_passes_211963.out:94`); the
  start-model line, the step count, the epoch, the gradient norms and the written model files were read from the
  job's files before a GPU-hour was committed.
- **The pairing checksums were re-measured this wake** rather than trusted from last wake's file — they are free
  (`md5sum` + `git status`, no GPU) and the tick commits between wakes. All eight match.
- **The seed-42 number was paired three ways in one wake** (against the one-pass control, against two passes, and
  against itself as a null) because all three files were already on disk and each costs 0 GPU-h; the null is what
  proves the pairing is not self-comparing.
- **`--factor seed=43` was added to the launch**, as for the seed-42 read: the launcher passes the model path,
  not the seed, so without the flag the grid merges the two seeds' reads into one cell. Logged as a +1 of gripe
  `f56b72d5`.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 211963`: `COMPLETED 0:0 11:04:43 2027-01-02T00:59:40 → 2027-01-02T12:04:23 homer-012`,
  `gres/gpu:a100-sxm4-80gb=1` → 11.08 GPU-h. `sacct -j 212623`: `COMPLETED 0:0 01:26:10 … homer-012` → 1.44 GPU-h.
- `expQ/passes/ft_B_s43_health_211963.txt`: steps 437/437, epoch 1.0, rows 27,968, 43 logged loss points
  (min 0.3230, max 0.5105, last-10 mean 0.3557), `train_runtime` 3.975e+04 s, `train_samples_per_second` 0.703,
  `train_loss` 0.3659; the config-check block quoted in full with its three ALLOWED lines; 0 nan / inf /
  traceback / out-of-memory / CUDA error over 5,516 lines; 43 gradient norms 0.0923–0.3828, none zero; the
  start-model line (`ft_passes_211963.out:143`); the model file listing; the seven code md5s beside 208456's.
- `expQ/passes/gate2_s42_B_read_health_212623.txt`: 5,000 of 5,000 rows judged, `unparseable: 0`, 0 `exceeds`,
  0 traceback in 5,607 lines, `rc=0`, longest answer 1,386 characters, the six md5s beside control 206673's, both
  `FACTORS` lines, and the slots-per-page recomputation.
- `expmon launch --dry-run` for 212647 printed `partition=gpu-be constraint=- exclude=homer-[005-009]
  time=2:05:00 gres=gpu:1 cpus=4 mem=16G` — the seed-42 read's line exactly; `gpucap land a100 1`: **VERDICT
  yes**, 13 free nodes, per-user gpu cap 8 with 0 in use.
- Free GPUs at launch: 67 (the tick's brief). Disk 2.2 T free (floor 200 G).

## Spend
- **195.7 GPU-h of 210 over 26 finished runs** (`expmon campaign report`, 2027-01-02 13:08, SLURM only; it already
  counts this wake's finetune 11.08 h and read 1.44 h). Plus **1.4 h expected** for the read in flight (212647)
  → ≈ 197.1 h committed.
- Still to come after it: the two guard reads at ≈ 1.8 GPU-h each = **3.6 h**. Projected total at arm B's
  decision **≈ 200.7 of 210**, leaving ≈ 9 h of margin — enough for one relaunched read, not for more.
- **27 cells** launched (`CAMP_MAX_CELLS` 26 is advisory, not enforced; the law's own per-arm list already adds
  up to more than 26). Two more cells to come → 29.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 212647, gate 2's second deciding read. No code written or edited
  (`CAMP_PATCH_LINES=0`); nothing owed `--after-commit`. No job killed, no owner file created or deleted, nothing
  written under another label's directory, no rule touched.
- **One hook refusal**, noted and not worked around: a `find /` for the expmon run-record file was refused
  because the search would have read `/home/hdejean/.ssh`. The launch line it was looking for was already in the
  ledger, so nothing was lost.
- A health figure in the first version of job 211963's verdict named arm A's seed-43 `train_loss` as 0.3814
  (that is its seed-42 finetune); the correct figure is **0.3779**, corrected in the ledger by a follow-up note.
  It decides nothing either way.
- Files written: this file, `NEXT`, the eight artifacts listed at the top, and ledger entries (`expmon note`,
  `expmon verdict`, `expmon probe`, `expmon campaign point`). `CAMPAIGN.md` and `known_issues.md` unchanged —
  no new symptom appeared. `docs/passes_results.md` and `display_passes.html` are refreshed by the next wake,
  when the pooled two-seed number exists; the arm decides nothing on one seed.

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is arm B's gate-2 result, after
seed 43's read (job 212647) and the two guard reads.
