# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 5 · 2026-12-26 08:40 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The two-pass stage 2 is TRAINING and healthy — job 206620 on homer-012, 67 of 4,978 optimizer steps
  (4,288 of 318,578 rows seen) at 08:30, started 07:30:39.** Measured pace 51.3 s per step over its first hour
  (`expQ/passes/pt_passes_206620.out`, step 67 at 59:17 less a 2-minute model load), so the whole run projects to
  **71 h against the 84 h asked for** — no segmenting needed unless it is preempted. Loss 1.312 at step 60 with
  `grad_norm` 3.95 and no NaN in any logged point. Its single-difference start condition stands on its own log:
  `[config_check] 1 difference(s), 0 unexpected -> OK` against `expQ/firstshot/D/training_config.yaml`, the one
  difference `hf_training.num_train_epochs: 1 -> 2` (`pt_passes_206620.out:101-103`), progress bar opening at
  `0/4978` = 2 × the 2,489 steps of one pass.
- **THE CAMPAIGN'S BLOCKING KNOWN POSITIVE IS RECOVERED, at 0 GPU-h, on files already on disk — the law requires
  it before any answer read is paid for.** Uncompressed decoder minus the one-pass control finetune of seed 42, on
  the 1,500 gating document questions, paired question by question: **.824 − .641 = +18.3 pt [+15.9, +20.5]**,
  SE 1.2, **319 questions won / 44 lost**, exact McNemar p < 0.001, n 1,500 paired; **bar ≥ +10 pt → PASS**. Per
  source: infographics +24.8 [+20.2, +29.4], scanned pages +18.8 [+14.8, +22.8], slides +11.4 [+7.6, +15.0]. This
  re-derives the figure recorded on 2026-12-18 to the decimal. Artifact `expQ/passes/armC_known_positive.txt`
  (`scripts/paired_judge.py` b1b5135d, stdlib only, 1.9 s — the script's own docstring sanctions reading small JSON
  off a job; no GPU, no dataset load).
- **ARM C's FIRST CONTROL READ IS RUNNING — job 206673, homer-012, started 08:30** (`scripts/lowrate/eval_rate.sbatch`
  unedited, md5 45f94e82; `--env MNT=512 --exclude=homer-[005-009] --time 2:05:00`, `-p gpu-be`). It is the FIRST
  read of a control finetune on the deciding 5,000 document questions. Its own log proves the model it holds:
  `[pisco] loaded trainable state from …/expQ/passes/ctl_D_s42/model` (`eval_rate_206673.out:27`) and
  `[eval] image_max_pixels=1003520` (`:30`). `--time` MEASURED: the same launcher read the same 5,000-question set
  in 1:25:11 (job 204891) and 1:36:13 (204892) → 1.25 × 1:36:13 = 2:00:16.
- **PAIRING CHECKED BEFORE THAT CELL, 0 GPU-h, and it holds.** The six eval-code checksums the deciding reads depend
  on are byte-equal today to the control reads': the four that read 199747's own log prints
  (`eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748,
  `pisco/model.py` 2a1cc007 — `expQ/longdoc/eval_seq_199747.out:4-7`) and the two it does not print
  (`pisco/mm_collator.py` 5a8bb256, `scripts/paired_judge.py` b1b5135d, equal to job 198524's log), with
  `git status --porcelain` empty on all six. Job 206673's own log printed five of the six, all equal
  (`eval_rate_206673.out:2-7`). The 4 GPU-h the law reserves for a control re-read stays unspent.
- **Both claims the verifier of 2026-12-26_0825 left provisional are now re-derived by live commands, not by wake
  files.** (1) The pointers: `ls -l expQ/passes/ctl_D_s42 ctl_D_s43` prints
  `model -> …/expQ/firstshot/ft_D_s42/model` and `… ft_D_s43/model`, and the two connectors differ
  (6b8d9d23 against f3bc774d), so the two pointers really hold two different models. (2) The two eval files no
  control read's log prints: `git log <c>..HEAD -- pisco/mm_collator.py scripts/paired_judge.py` is **empty for all
  three control-read commits** (f15c672, dd0717c, 428feb5), which proves byte identity without any log.
- **GATE 0 IS CLOSED — both parts passed (jobs 206311 and 206364), so the campaign may train.** Part (a), 0 GPU-h:
  numbers with both neighbours in order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 of
  360 pages, bar ≥ +2.8 pt; reference against itself 98.7% (bar ≥ 95); shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10).
  Part (b), 2.8 GPU-h: the plumbing pass printed `pages 5 words [78, 56, 18, 18, 32] stride {8}`
  (`expQ/passes/recall_206364.out:43`) and **each pass wrote 360 records** — the 360 gold document pages rebuilt from
  `checkpoint-2250` and from `checkpoint-2489` in ONE job on ONE node. The nine page-rebuild checksums job 206364
  printed are identical, value for value, to job 198524's (`recall_206364.out:4-12` vs `recall_198524.out:4-12`).

**Open, and running**
- **Nothing is known yet about the campaign's question.** No model with more than one pass of page pretraining
  exists; the first one finishes **2026-12-29 at about 06:30** on the measured pace.
- **Arm C's read of seed 42 (job 206673) is in flight** and is the campaign's earliest chance to catch a pairing
  fault. When it lands, three things are read off it before anything else: health (5,000 rows judged,
  `judge_unparseable` 0, 0 `exceeds`, ≤ 5% at the cap), the law's pairing check (the 1,500 gating rows inside the
  5,000 must give back the stored 1,500-question file with **0 verdicts differing**; a difference means the two reads
  do not pair → BLOCKED.md), and the known positive on this set (uncompressed .817, job 204890, minus this read
  ≥ +10 pt).
- **Arm C's read of seed 43 — not yet submitted,** next free submission (`CAMP_MAX_SUBMIT_PER_WAKE=1` spent this wake
  on seed 42). Same command with `ctl_D_s43`, 1.5 GPU-h.
- **The paired slope `checkpoint-2489` − `checkpoint-2250` over the 360 pages — a CPU cell, 0 GPU-h, still queued
  behind the submission cap.** It reports and decides nothing in either direction: over those 239 steps the linear
  schedule holds the rate near 3.1e-6 against a 3e-5 peak and the loss is flat (0.8542 → 0.8559).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206620 | **A, two passes (the main cell)** | RUNNING homer-012 | since 07:30:39 | 67 of 4,978 steps = 4,288 of 318,578 rows, 51.3 s/step | projects to 71 h against `--time 3-12:00:00` (84 h); `--requeue`, resumes from its last `checkpoint-N` |
| 206673 | **C, control read seed 42** | RUNNING homer-012 | since 08:30 | model + processor loaded, 1,003,520 px, generating | first read of a control finetune on the deciding 5,000 questions; `--time 2:05:00`, ≈ 1.5 GPU-h |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205958, 205959,
205969, 206228, 206232, 206259, 206339, 206340, 206523, 206545, 206615, 206616) plus the Reranking project's jobs
(198427, 206523, 206545) and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none — the slope reading is reporting, not a decision |
| **A. two passes** (fresh, one linear schedule) | **TRAINING** (206620), 4,288 of 318,578 rows at 08:30 | health list when it ends (4,978/4,978 steps = 2 passes, 0 NaN, config check 1 difference / 0 unexpected, task mix = D's, `global_step` rising across any resume), then gate 1 — a **stop**: the recall job and the no-finetune read, and if BOTH land inside ±1.2 pt the finetunes do not start |
| **C. control reads on the 5,000 questions** | **seed 42 RUNNING (206673)**, seed 43 next submission | on 206673: health, the 0-verdicts-differ pairing check against the stored 1,500-question file, the known positive on this set. Then seed 43: `expmon launch --exp passes --stage C_s43 --env MNT=512 --exclude='homer-[005-009]' --time 2:05:00 scripts/lowrate/eval_rate.sbatch /beegfs/scratch/user/hdejean/pisco/expQ/passes/ctl_D_s43/model pisco PX=1003520 /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m` |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING, last scan 10 min before the wake.
- Arm A: 0 NaN / 0 inf in every logged loss point, no OOM, no traceback; `image_pad tokens per compressor row:
  [432, 425, 425]` = the 1,003,520-px budget, unchanged from the control.
- Arm C's read landed immediately on homer-012 (no queue wait) and loaded the pointer's weights in under 2 min.
- Capacity at launch: 14 free A100s cluster-wide, 3 of them outside the excluded nodes homer-[005-009]
  (homer-010 / 012 / 019); 728 G free under the project root (floor 200 G).
- The owner's answer files used by this wake's known positive both carry the same judge
  (`judge_prompt rubric`, `judge_model Qwen/Qwen3-8B`), so `paired_judge.py` did not have to be overridden.

## Spend
- **3.2 GPU-h of 200 spent** (2.8 gate 0(b) + 0.42 smoke); **≈ 69.5 GPU-h now in flight** (68 arm A + 1.5 arm C
  seed 42). 6 cells of `CAMP_MAX_CELLS=26`; 1 submission this wake of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead: 1.5 for arm C seed 43, 3 for gate 1's reads, 22 for the two finetunes, 7 for their reads — about
  106 GPU-h to arm A's decision, as the law budgeted.
- Still unspent: the ≤ 4 GPU-h the law reserves for a control re-read — and now very unlikely to be needed, since
  all six eval-code checksums were re-derived equal this wake from the control reads' own logs and from git.

## Deviations this wake, stated plainly
- The blocking known positive was run as a plain `python3 scripts/paired_judge.py` (1.9 s, stdlib only, two small
  JSON files) rather than as a SLURM cell, because the law required it **before** any eval was paid for and the one
  submission this wake had to go to the read itself. The script's own docstring states it is safe off a job
  ("Stdlib only (safe on the login node: small JSON)"); no pixi environment, no dataset load, no GPU. Had it been
  submitted instead, arm C's first read would have slipped a wake.
- One expmon +1 filed on gripe fd7506a8 (entry d659bcdc): `expmon note "<222-word intent>"` printed the
  `--did/--saw/--next` usage block and wrote nothing; the word count that caused it appeared only on the retry with
  `--long`. Suggested: name the count and the limit in the refusal itself.
- No code written or edited (`CAMP_PATCH_LINES=0` respected). Files written: `docs/passes_results.md` (the law's
  named deliverable — section 4's "what is already paid for" rewritten, not appended),
  `expQ/passes/armC_known_positive.txt`, `display_passes.html`, this file.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A
answers, which is 2026-12-29 at the earliest.
