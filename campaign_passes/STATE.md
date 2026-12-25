# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 · 2026-12-26 07:45 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The two-pass stage 2 is TRAINING — job 206620, started 07:30:39 on homer-012, due about 2026-12-29 03:00.**
  `scripts/passes/pt_passes.sbatch 2`, the first-shot stage-2 recipe with one change: 4,978 steps = 318,578 rows
  = **2 passes over the same 159,353 rows**. Its own log proves the single-difference start condition the previous
  wake set: `[config_check] 1 difference(s), 0 unexpected -> OK` against `expQ/firstshot/D/training_config.yaml`,
  the one difference being `hf_training.num_train_epochs: 1 -> 2` (`expQ/passes/pt_passes_206620.out:101-103`), and
  its progress bar opens at `0/4978` — exactly 2 × the 2,489 steps of one pass (grid probe `cfg_diffs=1`,
  `cfg_unexpected=0`, `total_steps=4978`, `passes=2`).
- **Arm A's 20-step smoke PASSED and was the last thing owed before those 68 GPU-h** (job 206618, verdict `best`,
  COMPLETED 0:0, 00:25:11 on homer-012, MaxRSS 34.7 G, 0.42 GPU-h): 20/20 steps, **0 NaN / 0 OOM / 0 traceback**
  (grid probes), loss 2.10 → 1.65, config check `2 difference(s), 0 unexpected` (the two-pass override plus the step
  cap, both on the smoke's ALLOW list), dataset 159,289 train + 64 eval, task mix
  `{image_ae .2, text .5, image_cont .05, desc .15, find .1}` = the control's. It matched arm D's identical smoke
  (job 196713) to 4 s of wall and 0.7 G of RSS. A smoke is not a counted run and decides nothing.
- **GATE 0 IS CLOSED — both parts passed, so the campaign may train.**
  Part (b), job 206364 (verdict `best`, COMPLETED 0:0, 02:49:20 on homer-010, 2.8 GPU-h): the plumbing pass printed
  `pages 5 words [78, 56, 18, 18, 32] stride {8}` (`expQ/passes/recall_206364.out:43`) and **each pass wrote 360
  records** (grid probe `records_per_pass=360`) — the 360 gold document pages rebuilt from `checkpoint-2250` and
  from `checkpoint-2489` in ONE job on ONE node.
  Part (a), job 206311 (verdict `best`, 0 GPU-h): numbers with both neighbours in order, old stage-2 dataset
  39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n = 330 of 360 pages, bar ≥ +2.8 pt; reference against itself 98.7%
  (bar ≥ 95); shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10) — all four from the grid probes of that run.
- **CORRECTED, as the verifier of 2026-12-26_0655 required (it was the one unsupported claim of wake 3).** The mean
  rebuilt-word counts of gate 0(b) are **189 words per page at `checkpoint-2250` and 195 at `checkpoint-2489`**
  (`expQ/passes/recall_206364.out:444` and `:846`), **not "195 in both"**. Fixed in three places this wake: the
  stored verdict note of 206364, the two ledger entries that carried it, and `docs/passes_results.md`. The two
  figures are **unpaired means with no interval**, so the 6-word difference is not a reading of anything; the paired
  slope is still unscored.
- **The code every comparison depends on has not moved.** The nine page-rebuild checksums job 206364 printed are
  identical, value for value, to those job 198524 printed when it wrote the one-pass model's rebuild files
  (`recall_206364.out:4-12` vs `recall_198524.out:4-12`; re-derived independently by the verifier, not only from a
  wake-written check file).

**Open, and running**
- **Nothing is known yet about the campaign's question.** No model with more than one pass of page pretraining
  exists; the first one finishes 2026-12-29 at the earliest.
- **Arm C, the two control reads on the deciding 5,000 questions — ready, not yet submitted.** The law funds them
  during arm A's training; the one-submission-per-wake cap spent this wake's submission on arm A, so they go one
  per wake from here (3 GPU-h total). They are also the campaign's earliest chance to catch a pairing fault, since
  the control's 1,500 gating rows inside the 5,000 must give back its stored 1,500-question file with 0 verdicts
  differing.
- **The paired slope `checkpoint-2489` − `checkpoint-2250` over the 360 pages — a CPU cell, 0 GPU-h, still queued
  behind the submission cap.** It reports and decides nothing in either direction: over those 239 steps the linear
  schedule holds the rate near 3.1e-6 against a 3e-5 peak and the loss is flat (0.8542 → 0.8559).

**Provisional (carried from wake 3; the verifier could re-derive only part of each, so they stay marked)**
- `provisional:` **Which model each arm-C pointer holds.** Verified directly by the verifier from each run's own
  hydra record: `expQ/firstshot/ft_D_s43/.hydra/overrides.yaml:8` carries `+hf_training.seed=43`, `ft_D_s42`'s
  carries no seed override and no `pisco/configs/*.yaml` sets one, so that run took the HuggingFace default 42; both
  configs read `compr_rate 8`, decoder `Qwen/Qwen3.5-4B`, `mem_position_stride 8`. What stays provisional is the
  `readlink -f` step that ties `expQ/passes/ctl_D_s42/model` → `expQ/firstshot/ft_D_s42/model` (and s43 → s43):
  it exists only as text wake 3 wrote into `expQ/passes/ctl_pointers.txt`. **It stops being provisional the moment
  arm C's first read runs** — that read's own log prints the resolved model path. Nothing is launched on it before
  then beyond that read itself.
- `provisional:` **The two eval files no control read's log prints** (`pisco/mm_collator.py`,
  `scripts/paired_judge.py`). Supported part, re-derived by the verifier: today's md5s 5a8bb256 / b1b5135d equal the
  ones job 198524 printed (`expQ/firstshot/recall_198524.out:7,9`), and neither file is modified in the working
  tree. Unsupported part: that the files were byte-identical at the three *control-read* commits (f15c672,
  dd0717c, 428feb5) rests on `git log <c>..HEAD -- <files>` output that exists only in
  `expQ/passes/armC_md5_check.txt`. Consequence if it is wrong: a control re-read, which the law pre-authorises at
  ≤ 4 GPU-h. Nothing is spent on it now.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206620 | **A, two passes (the main cell)** | RUNNING homer-012 | since 07:30:39 | config check 1 difference / 0 unexpected; step 0 of 4,978 = 0 of 318,578 rows | `--time 3-12:00:00` = 84 h measured (67.6 h × 1.25); ≈ 68 GPU-h; `--requeue`, resumes from its last `checkpoint-N` |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best` (note corrected this wake), 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205957-205959,
205969, 206202, 206228, 206232, 206245, 206247, 206259, 206339, 206340, 206523, 206545, 206615, 206616) plus the
Reranking project's jobs and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none — the slope reading is reporting, not a decision |
| **A. two passes** (fresh, one linear schedule) | **TRAINING** (206620), 0 of 318,578 rows at 07:45 | health list when it ends (4,978/4,978 steps = 2 passes, 0 NaN, config check 1 difference / 0 unexpected, task mix = D's, `global_step` rising across any resume), then gate 1 — a **stop**: the recall job and the no-finetune read, and if BOTH land inside ±1.2 pt the finetunes do not start |
| **C. control reads on the 5,000 questions** | ready, next submission | one read per wake, 3 GPU-h total: `expmon launch --exp passes --stage C_s42 --env MNT=512 --exclude='homer-[005-009]' --time 2:00:00 scripts/lowrate/eval_rate.sbatch /beegfs/scratch/user/hdejean/pisco/expQ/passes/ctl_D_s42/model pisco PX=1003520 /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m` (`--time` to be re-derived from jobs 204891 / 204892, 1.2–1.6 h, before it is typed) |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING, last scan 12 min before the wake.
- Arm A landed immediately on homer-012 (no queue wait), cleared its config check 55 s later (07:31:34, the same 2-minute mark the smoke showed), and entered
  step 0 of 4,978 with `image_pad tokens per compressor row: [432, 425, 425]` — the 1,003,520-px budget, unchanged.
- The smoke's host memory, 34.7 G MaxRSS, sits far under the launcher's `--mem 120G`; arm A uses the same recipe.
- Capacity at launch: `gpucap land a100 1` = yes, **2 free A100 nodes**, gpu QOS 4 of 8 used; 746 G free under the
  project root (floor 200 G).
- Partition `gpu` allows 15 days, so the 3-day-12-hour request was accepted as asked; no segmenting needed unless
  the run is preempted.

## Spend
- **3.2 GPU-h of 200 spent** (2.8 gate 0(b) + 0.42 smoke); **≈ 68 GPU-h now in flight** (arm A). 5 cells of
  CAMP_MAX_CELLS=26; 1 submission this wake of CAMP_MAX_SUBMIT_PER_WAKE=1.
- Ahead: 3 for arm C's control reads, 3 for gate 1's reads, 22 for the two finetunes, 7 for their reads — about
  106 GPU-h to arm A's decision, as the law budgeted.
- Still unspent: the ≤ 4 GPU-h the law reserves for a control re-read (needed only if the second provisional claim
  above turns out wrong).

## Deviations this wake, stated plainly
- The verifier's one unsupported claim was corrected before anything else was written (189 / 195, not 195 in both),
  in the verdict note, the ledger and the results doc. Its four provisional claims are kept, still marked
  `provisional:`, with the exact part that is missing named for each.
- Two junk ledger entries ("did: test" and a line of x's) were written while finding `expmon note`'s input form and
  were **removed** from `EXPERIMENTS.md` in the same wake; no job, verdict or probe was affected.
- One expmon +1 filed on gripe 1fbc9b0d: `expmon verdict` silently swallowed the literal string `--long` into a
  verdict note (visible in the ledger line of 206364), because `expmon note` teaches that flag and `verdict` does not
  take it. Suggested: accept and ignore `--long`, reject other unknown flags.
- No code written or edited (CAMP_PATCH_LINES=0 respected). Files written: `docs/passes_results.md` (the law's named
  deliverable), `display_passes.html`, this file.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A
answers, which is 2026-12-29 at the earliest.
