# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 · 2026-12-29 14:30 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the first finetune ended, so the deciding read could start

The wait written last wake (`wake-when job:208419`) ended: the **seed-42 finetune of the two-pass model
finished COMPLETED 0:0** at 14:09. It was health-checked against every line of the law, and the wake's single
allowed submission went to **the first of gate 2's four judged reads** — the 5,000 document questions on that
finetune (job 208587, RUNNING on homer-011). No code was written or edited, no job was killed, no file was
touched outside `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.

**Nothing is owed to the verifier.** Its two `provisional` marks in this wake's brief are both discharged here by
measurement, not by argument:
1. the held-out bullet's trailing comparative was already rewritten by wake 12 and is written below without any
   comparison between two separately-baselined deltas;
2. the seed-43 config check is **no longer provisional** — `expQ/passes/ft_passes_208456.out:96` now prints
   `[config_check] 3 difference(s), 0 unexpected -> OK`, read this wake.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **ARM A's SEED-42 FINETUNE IS TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (job 208419, COMPLETED 0:0,
  11:09:37 on homer-010 = **11.16 GPU-h**; `expQ/passes/ft_A_s42_health_208419.txt`). 437 of 437 optimizer steps =
  final epoch exactly **1.0** = **27,968 of the 28,000 rows** (437 × 64 accumulation × batch 1; the log's own
  `train_samples_per_second` 0.698 × 40,040 s = 27,948). Config check **3 differences, 0 unexpected**
  (`expQ/passes/ft_passes_208419.out:93`) — exactly the three a full finetune must show, no fourth. **0 NaN and
  0 inf** in the 43 logged loss points; **0** matches for traceback / out of memory / CUDA error in the whole
  262 KB log; gradient norm never 0. Model written to `expQ/passes/ft_A_s42/model`.
- **Its training loss sits below the control's — health only, and it decides nothing** (owner's rule: a loss is
  not a task score). Same steps, same learning rates, against the control twin `ft_D_s42` (job 199247): mean of
  the last 10 logged points **0.3651 vs 0.3848** (−0.0196); final `train_loss` **0.3814 vs 0.4061** (−0.0247).
- **The seed-43 finetune is clean and nearly done** (job 208456, RUNNING on homer-018): **416 of 437 steps** at
  90.20 s/step, config check **3 differences, 0 unexpected** (`expQ/passes/ft_passes_208456.out:96`), 0 matches
  for traceback / out of memory / NaN in its log.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: two-pass arm A **.794** against one-pass control D **.749** =
  **+4.5 pt [+2.3, +6.7]**, 210 pages better / 88 worse, sign test p 1.2e-12. Per source: infographics +5.4
  (.605 → .659), scanned pages +4.3 (.793 → .836), slides +3.9 (.848 → .888). Pages whose own answer string
  appears in the rebuilt text: 208 → 225 of 360 (a count, with no paired per-item test behind it). **±1.2 pt was
  the "no change" band, so the gate is released.**
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**,
  87 better / 13 worse, sign p 1.3e-14. A second pass buys a better page-rebuilding skill, not a stored copy of
  the rows it saw twice. (No test compares this delta with the +4.5 on the gold pages: different page sets,
  different baselines, no paired test between them.)
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own file paired against
  itself gives **+0.000 pt** on every row, 0 better / 0 worse — the +4.5 is not an artefact of the pairing script.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages,
  `scripts/evalcheck/binding.py`; the law lists these as "reported, deciding nothing"): numbers with both
  neighbours in order **44.9 → 52.8 = +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5
  [+0.8, +6.2]; numbers with their label words beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2
  [+4.2, +8.3]. Shuffle floors stay far below both models (numbers in order 7.1% control / 7.7% arm), so what
  moved is binding, not a larger bag of loose values. **This is NOT a comparison with the first-shot dataset
  rebuild's +5.9 pt** on the same reading (39.0 → 44.9, job 206311): the two are consecutive steps of one chain
  measured from different baselines, they share the 44.9 point, their intervals overlap over most of their width,
  and no test was run between the two differences (`known_issues.md` carries the row).
- **THE FILES PAIR.** Job 208321 printed the nine recall code checksums; all nine shared paths are byte-identical
  to job 198524's, which wrote the control's rebuild files. (198524 prints its block five times — it was preempted
  and requeued — and each campaign's launcher prints its own path as a tenth line, so the two raw blocks differ
  while the nine shared pairs are equal.)
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (job 206620, 63.8 GPU-h, one segment,
  no preemption; `expQ/passes/armA_health_206620.txt`): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978
  optimizer steps, final epoch exactly 2.0); 0 NaN / 0 inf in 527 logged points; 0 OOM; 0 traceback; config check
  **1 difference, 0 unexpected** (`hf_training.num_train_epochs` 1 → 2, the arm's one knob); saved `config.json`
  content-identical to the control's. Model at `expQ/passes/A/model`.
- **The realised task mix equals the control's to 0.1 pt on all five tasks** (`expQ/passes/armA_taskmix_pooled.txt`,
  which carries its script verbatim): pool the LAST `[mm-pretrain] task counts pid=…` line of EVERY worker pid
  (arm A shows 8 counters because the data loader re-creates its 4 workers at the pass boundary; the one-pass
  control shows 4). Folding `image_ae_over_cap` back into page rebuild (280,016 / 140,008 draws): text
  **53.0 / 52.9**, page rebuild **18.8 / 18.9**, describe **14.1 / 14.1**, find **9.4 / 9.4**, continuation
  **4.8 / 4.7**. Counting it as its own draw (286,640 / 143,398): 51.8 / 51.7, 20.7 / 20.8, 13.7 / 13.7,
  9.1 / 9.2, 4.6 / 4.6. **Equal to 0.1 pt under either denominator** — no unlisted second difference.
- **THE FINETUNE RECIPE IS PROVEN TO RUN FROM THE TWO-PASS MODEL** (job 208399, 20-step smoke, 0.59 GPU-h;
  plumbing only, decides nothing). COMPLETED 0:0, 20 of 20 steps at **87.45 s per step**, loss 0.4822 → 0.4676,
  grad_norm 0.3965 / 0.3398, 0 NaN, 0 inf, 0 OOM, 0 traceback, in-training eval ran (Rouge-1 .8156), model
  written. Config check **4 differences, 0 unexpected** = the three the law expects for a finetune plus the
  smoke's own `hf_training.max_steps=20` (`known_issues.md`).
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773,
  1.43 GPU-h each). One-pass control finetunes on the 5,000 document questions: judge accuracy **.6648** (seed 42)
  and **.6684** (seed 43). Health 5,000/5,000 judged, 0 unparseable, 0 `exceeds`, 0 near the 512-token cap.
  Pairing: the 1,500 gating rows inside the 5,000 give back each model's stored 1,500-question file with
  **0 won / 0 lost of 1,500 at both seeds**. Known positive: uncompressed decoder .817 minus the control =
  **+15.2 pt [+14.0, +16.4]** and **+14.8 pt [+13.7, +16.0]**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5, 95% CI [−0.6, +1.3], 307 won / 289 lost of 5,000, McNemar
  p 0.486. One SOURCE can still swing nearly 2 pt (infographics +1.8 [+0.1, +3.7]), so per-source rows report and
  never decide.
- **Compression held constant on the two control reads** (`expQ/passes/armC_slots_per_page.txt`): 2,141,991 slots
  over 20,000 pages = **107.10 slots per page** at **8 tokens per slot**, both seeds identical to the decimal.
  Arm A has no answer read finished yet, so the same figure for the ARM is still to be measured — job 208587
  prints it.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order, previous set 39.0% → first-shot set
  44.9% = **+5.9 pt [+2.8, +9.1]** (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor
  6.0 / 6.2 / 7.2% (bar ≤ 10); plumbing printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`,
  360 gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95). Over those 239 steps the rate was
  held near 3.1e-6 against a 3e-5 peak.

**Open, and running**

- **NOTHING IS YET KNOWN ABOUT THE ANSWERS — and that is the campaign's question.** Gate 1 measured what the slots
  *hold*, not what the model *answers*. This project has watched a +2.3-pt stage-2 head start become −0.9 / 0.0 pt
  after the question finetune (`docs/firstshot_dataset.md`), which is exactly why this law calls a pre-finetune
  gain a reason to continue and never a result. **Gate 2 decides.**
- **GATE 2, READ 1 OF 4 IS RUNNING: job 208587** — the deciding 5,000-question document read of
  `expQ/passes/ft_A_s42/model`, on homer-011, started 14:29, `--time 2:05:00`, expected ~1 h 26 min from the three
  measured twins. It pairs against the control read 206673 (**.6648**).
- **The seed-43 finetune ends within the hour** (job 208456, 416 of 437 steps at 14:25). Its health list and then
  its deciding read are the next wake's work.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208587 | **gate 2, deciding read, seed 42** | RUNNING | since 2026-12-29 14:29 | reading 5,000 document questions | `--time 2:05:00` = the three measured twins' 01:25:50 / 01:25:47 / 01:26:18 × 1.25, kept at the twins' wall |
| 208456 | **A-ft, FULL finetune, seed 43** | RUNNING | since 2026-12-29 03:55 | 416 of 437 steps (26,624 of 28,000 rows), 90.20 s/step | cfg 3 diffs / 0 unexpected, 0 NaN; `--time 13:50:00` |
| 208419 | **A-ft, FULL finetune, seed 42** | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows = 1.0 epoch | verdict `best`, 11.16 GPU-h, health passes on every line |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps, 0 NaN, cfg 4 diffs / 0 unexpected | verdict `best`, 0.59 GPU-h, plumbing only |
| 208321 | **A, gate 1(i): page rebuild** | COMPLETED 0:0 | 02:13:34 | 360 gold pages + 100 held-out dense pages written | verdict `best`, 2.23 GPU-h; +4.5 pt gold, +12.7 pt held-out, null control 0.0 |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs run under the label `textonly` (207829 finetune, 207830 its chained read) or
none (the expmon daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED and released the gate** (208321) | none left on the stage-2 cell itself |
| **A-ft. seed 42** | **TRAINED, health PASSED** (208419); deciding read RUNNING (208587) | when 208587 ends: the read's health list, then pair it against 206673 with `scripts/paired_judge.py` |
| **A-ft. seed 43** | **TRAINING**, 416 of 437 steps (208456) | when it ends: the same health list, then its deciding read (the next wake's one submission) |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, but it queues behind the four gate-2 reads |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers at gate 2 |

## The submission order from here, and why
With `CAMP_MAX_SUBMIT_PER_WAKE=1` a `--dependency afterok` chain buys nothing (each job in a chain is its own
submission), so it is one submission per wake, in this order: **seed-43's deciding 5,000-question read** (the
critical path to the pooled two-seed number the owner's bar is written on) → **seed-42's six house sets** →
**seed-43's six house sets** → gate 1(ii) as a report. Each read is launched exactly as its control's was: arm C's
command through the model dir for the 5,000 questions; `scripts/longdoc/eval_seq.sbatch` with `MNT=512 PX=1003520`
and `--exclude=homer-[005-009]` for the six sets. The six eval-code md5s are compared with the control read's log
before anything is paid for.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`, and it went to 208587, the deciding read of the finetune that had just ended — the
only cell on the critical path that could start. The seed-43 read could not be launched: its finetune (208456) was
still at 416 of 437 steps, and a read of a half-written model directory is not a result.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign (208456 RUNNING OK). Daemon 204808 RUNNING.
- 208419: `sacct` COMPLETED, ExitCode 0:0, 11:09:37, homer-010; log line 93 `3 difference(s), 0 unexpected -> OK`;
  `grep -ci -E 'traceback|out of memory|CUDA error'` = 0.
- 208456: log line 96 `3 difference(s), 0 unexpected -> OK`; same grep = 0; 416/437 at 90.20 s/step.
- **Pairing checked BEFORE the cell, 0 GPU-h** (`CAMPAIGN.md:32`): all six eval-code md5s equal the control read's
  and the frozen reference set — `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py` ef3c2b35,
  `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py` b1b5135d, `pisco/model.py` 2a1cc007,
  `pisco/mm_collator.py` 5a8bb256 — and the launcher is unchanged (`scripts/lowrate/eval_rate.sbatch` 45f94e82);
  `git status --porcelain` empty on all seven.
- `expmon launch --dry-run` before the real submission printed `partition=gpu-be constraint=- exclude=homer-[005-009]
  time=2:05:00`, argv for argv the control twin 206673 (`.expmon/runs.jsonl:1719`).
- 208587 confirmed RUNNING on homer-011 seconds after submission.
- Capacity at wake time: 70 free GPUs across `gpu` / `gpu-be`, 2.0 T free under the project root (floor 200 G).

## Spend
- **86.1 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 stage-2 smoke + 1.43 + 1.43 arm C + 63.8 arm A + 2.23
  gate 1(i) + 0.59 finetune smoke + 11.16 finetune seed 42); about **12 h in flight** (208456 + 208587).
  **12 cells of `CAMP_MAX_CELLS=26`**; **1 submission this wake** of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's decision: ~11 for the seed-43 finetune, ~5.5 for the three remaining reads and 1.3 for the
  no-finetune report, so ≈ **104 GPU-h** at the decision, inside the 106 the law budgeted for arm A.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208587), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- No GPU compute ran inside the wake; every reading quoted here comes from a job's own log or an artifact on disk.
- Files written: `expQ/passes/ft_A_s42_health_208419.txt` (new), `docs/passes_results.md` (header "Where it
  stands" and section 4 rewritten to the finished seed-42 finetune and the running read),
  `display_passes.html` refreshed, this file.
- One `expmon gripe --same fe898b40` (+1): `expmon runs --exp passes` is still refused with
  `unknown argument '--exp'` while `launch` / `sweep` / `display` all take it; cost one tool turn.
- Nothing new was posted to the sibling campaign `textonly`: gate 1's result went to it in wake 11 (news
  `n76476d`) and a finetune's health is not news it can use. Gate 2's answer numbers are the next thing it gets.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A's
gate 2, which is one finetune and four reads away.
