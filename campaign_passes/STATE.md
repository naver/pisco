# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 · 2026-12-29 02:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the finetune smoke came back clean, so the first real finetune is now training

The wake condition `wake-when job:208399` fired. The 20-step plumbing smoke of the finetune recipe ended
**COMPLETED 0:0** in 35 min 23 s on homer-019 = **0.59 GPU-h**, clean on every line the law asks of a finetune.
The wake's single allowed submission therefore went to the **seed-42 finetune of the two-pass model** (job 208419,
RUNNING). It also fixed the one claim the read-only verifier downgraded last wake, in both places it was written.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: two-pass arm A **.794** against one-pass control D **.749** =
  **+4.5 pt [+2.3, +6.7]**, 210 pages better / 88 worse, sign test p 1.2e-12. Per source: infographics +5.4
  (.605 → .659), scanned pages +4.3 (.793 → .836), slides +3.9 (.848 → .888). Pages whose own answer string appears
  in the rebuilt text: 208 → 225 of 360 (a count, with no paired per-item test behind it). **±1.2 pt was the
  "no change" band, so the gate is released.**
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better /
  13 worse, sign p 1.3e-14 — almost three times the gain on the evaluation pages. A second pass buys a better
  page-rebuilding skill, not a stored copy of the rows it saw twice.
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own file paired against
  itself gives **+0.000 pt** on every row, 0 better / 0 worse — the +4.5 is not an artefact of the pairing script.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages,
  `scripts/evalcheck/binding.py`; the law lists these readings as "reported, deciding nothing"): numbers with both
  neighbours in order **44.9 → 52.8 = +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5
  [+0.8, +6.2]; numbers with their label words beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2
  [+4.2, +8.3]. Shuffle floors stay far below both models (numbers in order 7.1% control / 7.7% arm), so what moved
  is binding, not a larger bag of loose values.
  - **Correction, from the read-only verifier's one downgrade of wake 11.** Wake 11 wrote that this +7.9 pt "beats"
    the +5.9 pt the whole first-shot dataset rebuild bought on the same reading. That is not supported and is now
    removed from `docs/passes_results.md` section 3 and from here: **+5.9 pt** (39.0 → 44.9, job 206311) and
    **+7.9 pt** (44.9 → 52.8) are two consecutive steps of ONE chain measured from different baselines, they share
    the 44.9% point, their intervals overlap over most of their width, and no test was run between the two
    differences. What holds is only that a second pass over the existing rows moves this reading by an amount of the
    same ORDER as replacing the dataset did. `known_issues.md` carries the row.
- **THE FILES PAIR.** Job 208321 printed the nine recall code checksums; all nine shared paths are byte-identical to
  job 198524's, which wrote the control's rebuild files. (198524 prints its block five times — it was preempted and
  requeued — and each campaign's launcher prints its own path as a tenth line, so the two raw blocks differ while the
  nine shared pairs are equal.)
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (job 206620, 63.8 GPU-h, one segment, no
  preemption; `expQ/passes/armA_health_206620.txt`): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978 optimizer
  steps, final epoch exactly 2.0); 0 NaN / 0 inf in 527 logged points; 0 OOM; 0 traceback; config check
  **1 difference, 0 unexpected** (`hf_training.num_train_epochs` 1 → 2, the arm's one knob); saved `config.json`
  content-identical to the control's. Model at `expQ/passes/A/model`.
- **The realised task mix equals the control's to 0.1 pt on all five tasks** (`expQ/passes/armA_taskmix_pooled.txt`,
  which carries its script verbatim): pool the LAST `[mm-pretrain] task counts pid=…` line of EVERY worker pid (arm A
  shows 8 counters because the data loader re-creates its 4 workers at the pass boundary; the one-pass control shows
  4). Folding `image_ae_over_cap` back into page rebuild (280,016 / 140,008 draws): text **53.0 / 52.9**, page
  rebuild **18.8 / 18.9**, describe **14.1 / 14.1**, find **9.4 / 9.4**, continuation **4.8 / 4.7**. Counting it as
  its own draw (286,640 / 143,398): 51.8 / 51.7, 20.7 / 20.8, 13.7 / 13.7, 9.1 / 9.2, 4.6 / 4.6. **Equal to 0.1 pt
  under either denominator** — no unlisted second difference.
- **THE FINETUNE RECIPE IS PROVEN TO RUN FROM THE TWO-PASS MODEL** (job 208399, 20-step smoke, 0.59 GPU-h; plumbing
  only, decides nothing). COMPLETED 0:0, 20 of 20 steps at **87.45 s per step**, loss 0.4822 → 0.4676 over its two
  logged points, grad_norm 0.3965 / 0.3398, 0 NaN, 0 inf, 0 OOM, 0 traceback, in-training eval ran (Rouge-1 .8156),
  model written. Config check **4 differences, 0 unexpected** = the three the law expects for a finetune
  (`model_name_or_path`, `model_config_overrides.torch_dtype`, `model_config_overrides.frozen_base_dtype`) **plus the
  smoke's own `hf_training.max_steps=20`**, which the launcher adds to its allow-list only when a step count is given
  (`known_issues.md` row added; a FULL finetune must show exactly 3). It is this 87.45 s/step that the full run's
  wall limit is derived from.
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773, 1.43 GPU-h
  each). One-pass control finetunes on the 5,000 document questions: judge accuracy **.6648** (seed 42) and **.6684**
  (seed 43). Health 5,000/5,000 judged, 0 unparseable, 0 `exceeds`, 0 near the 512-token cap. Pairing: the 1,500
  gating rows inside the 5,000 give back each model's stored 1,500-question file with **0 won / 0 lost of 1,500 at
  both seeds**. Known positive: uncompressed decoder .817 minus the control = **+15.2 pt [+14.0, +16.4]** and
  **+14.8 pt [+13.7, +16.0]**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5, 95% CI [−0.6, +1.3], 307 won / 289 lost of 5,000, McNemar p 0.486.
  One SOURCE can still swing nearly 2 pt (infographics +1.8 [+0.1, +3.7]), so per-source rows report and never decide.
- **Compression held constant** (`expQ/passes/armC_slots_per_page.txt`): 2,141,991 slots over 20,000 pages =
  **107.10 slots per page** at **8 tokens per slot**, both seeds identical to the decimal.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order, previous set 39.0% → first-shot set 44.9% =
  **+5.9 pt [+2.8, +9.1]** (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor 6.0 / 6.2 / 7.2%
  (bar ≤ 10); plumbing printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`, 360
  gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95). Over those 239 steps the rate was held near
  3.1e-6 against a 3e-5 peak.

**Open, and running**

- **NOTHING IS YET KNOWN ABOUT THE ANSWERS — and that is the campaign's question.** Gate 1 measured what the slots
  *hold*, not what the model *answers*. This project has watched a +2.3-pt stage-2 head start become −0.9 / 0.0 pt
  after the question finetune (`docs/firstshot_dataset.md`), which is exactly why this law calls a pre-finetune gain
  a reason to continue and never a result. **Gate 2 decides.**
- **ARM A's SEED-42 FINETUNE — RUNNING** (job 208419, launched 02:53, ~11 GPU-h, due ≈ 2026-12-29 14:00).
  `scripts/passes/ft_passes.sbatch A 42` from `expQ/passes/A/model`, writing `expQ/passes/ft_A_s42/`: 28,000 rows =
  437 optimizer steps = 1 epoch, batch 1 × accumulation 64, lr 2e-5, bf16, 1,003,520 px. Pairs against
  `expQ/firstshot/ft_D_s42`.
- **ARM A's SEED-43 FINETUNE — NOT YET LAUNCHED, and it is the next submission.** It does not depend on seed 42, and
  `CAMP_MAX_TRAIN=2` allows two trainings in flight, so the two run side by side and the campaign saves ~11 h of wall
  clock. Only `CAMP_MAX_SUBMIT_PER_WAKE=1` keeps it out of this wake.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208419 | **A-ft, FULL finetune, seed 42** | RUNNING | since 2026-12-29 02:53 | 0 of 437 steps (0 of 28,000 rows) | `--time 13:30:00` = 6 min model load (35:23 wall − 20 × 87.45 s, job 208399) + 437 × 87.45 s, × 1.25 |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps, 0 NaN, cfg 4 diffs / 0 unexpected | verdict `best`, 0.59 GPU-h, plumbing only; gave the 87.45 s/step the full run is timed from |
| 208321 | **A, gate 1(i): page rebuild** | COMPLETED 0:0 | 02:13:34 | 360 gold pages + 100 held-out dense pages written | verdict `best`, 2.23 GPU-h; +4.5 pt gold, +12.7 pt held-out, null control 0.0 |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h, health passes on every line; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs run under the labels `textonly` (207829 finetune, 207830 its chained read) or none
(the expmon daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured, compression recomputed | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED and released the gate** (208321) | none left on the stage-2 cell itself |
| **A-ft. finetunes from A**, seed 42 | **TRAINING** (208419) | when it ends: health (437/437 steps, cfg 3 diffs / 0 unexpected, 0 NaN, last-10 loss beside the control's), then its two reads |
| **A-ft. finetunes from A**, seed 43 | **next submission** (`ft_passes.sbatch A 43`, `--time 13:30:00`) | launch it next wake, in parallel with seed 42 |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, but it queues behind the finetunes and their four reads |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers at gate 2 |

## The submission order from here, and why
Four reads stand between the two finetunes and the decision: per seed, the **5,000-question read that decides**
(arm C's exact command through a pointer dir) and the **six house sets** that guard photographs, text and
multi-paragraph text. With `CAMP_MAX_SUBMIT_PER_WAKE=1` a `--dependency afterok` chain buys nothing (each job in a
chain is its own submission), so the order is one submission per wake: seed-43 finetune → seed-42's two reads →
seed-43's two reads → gate 1(ii) as a report. Nothing in that list depends on anything else in it except each seed's
reads on its own finetune.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`, and it went to the full seed-42 finetune (208419) — the critical path. The law requires
a CPU `cfg` cell **and** a 20-step smoke before a full training run: the `cfg` cell passed on 2026-12-24 (job 204716,
`3 difference(s), 0 unexpected -> OK`) and the smoke passed this wake's predecessor (208399). No code was written or
edited this wake (`CAMP_PATCH_LINES=0` respected), so nothing was owed `--after-commit`.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING.
- Job 208399: exit 0, 00:35:23, 20/20 steps, 0 NaN / 0 inf / 0 OOM / 0 traceback, config check `4 difference(s),
  0 unexpected -> OK`, model and `checkpoint-20` both written.
- `gpucap land a100 1` before the submission: `VERDICT: yes — 9 free node(s)`, per-user cap gpu 8 with 1 in use.
- `expmon launch --dry-run` before the real submission: `partition=gpu constraint=- exclude=- time=13:30:00`.
- Capacity at wake time: 22 free GPUs across `gpu` / `gpu-be`, 2.2 T free under the project root (floor 200 G).

## Spend
- **72.7 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 stage-2 smoke + 1.43 + 1.43 arm C + 63.8 arm A + 2.23
  gate 1(i) + **0.59 finetune smoke**); about **11 h in flight** (208419). **10 cells of `CAMP_MAX_CELLS=26`**;
  **1 submission this wake** of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's decision: 11 for the seed-43 finetune, ~7 for the four reads, 1.3 for the no-finetune report ≈ **30**
  including the 11 now in flight, which lands the campaign near **103 GPU-h**, inside the 106 the law budgeted for arm A.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208419), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- No GPU compute ran inside the wake; every reading quoted here comes from a job's own log or an artifact already on
  disk.
- Files written: `docs/passes_results.md` (section 3's "for scale" paragraph rewritten to the verifier's finding,
  "Where it stands" and section 4 updated to the running finetune), `campaign_passes/known_issues.md` (two new rows),
  `display_passes.html` refreshed, this file.
- One `expmon gripe --same dff8e6c8` (+1): `expmon runs` still refuses `--exp <label>` while `launch`, `sweep`,
  `display` and `campaign` all take it, and the wake checklist says "expmon runs" for the reconcile step.
- Nothing new was posted to the sibling campaign `textonly`: gate 1's result went to it last wake (news `n76476d`),
  and a plumbing smoke is not news it can use.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A's
gate 2, which is one finetune and four reads away.
