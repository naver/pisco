# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 15 · 2026-12-29 16:10 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the campaign's question got its first answer

The wait written last wake (`wake-when job:208456,208587`) ended with **both** jobs COMPLETED 0:0. The seed-43
finetune is trained and healthy, and **the first of the two deciding answer reads came back positive: a second pass
of page pretraining is worth +2.6 pt of judge accuracy on the 5,000 document questions at seed 42**. The wake's
single allowed submission went to the seed-43 deciding read (job 208588, RUNNING on homer-011 since 15:58) — the
last number the owner's bar needs. No code was written or edited, no job was killed, no file was touched outside
`expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **A SECOND PASS OF PAGE PRETRAINING REACHES THE ANSWERS AT SEED 42: +2.6 pt** (job 208587, 1.40 GPU-h;
  `expQ/passes/gate2_s42_A_minus_D_5000.txt`). Judge accuracy on the 5,000 document questions of
  `eval_data/mm_docqa_5000_bal_1m`, paired question by question against the one-pass control finetune of the **same
  seed**: two passes **.6912** against one pass **.6648** = **+2.64 pt [+1.59, +3.69]**, paired SE 0.53, **424 won /
  292 lost of 5,000**, McNemar p 0.000. **Compression held exactly constant**: 2,141,991 slots over the same 20,000
  pages = **107.10 slots per page at 8 tokens per slot**, identical to the control read to the decimal.
  **This is ONE seed of the two the bar is written on** — the pass bar is the pooled two-seed difference ≥ +1.0 pt
  with both seeds positive, and seed 43 is reading now. It is not the verdict.
- **The split the owner asks for, both halves positive** (`expQ/passes/gate2_s42_splits.txt`, computed inline and
  self-checked: its ALL row reproduces `paired_judge.py`'s +2.64 pt / 424 / 292 exactly): older questions (gating +
  held-out, n 1,865) **+4.34 pt [+2.57, +6.11]**, new questions (n 3,135) **+1.63 pt [+0.33, +2.92]**. Inside the
  old half: the 1,500 gating questions +4.13 pt [+2.21, +6.05], the 365 held-out +5.21 pt [+0.77, +9.64].
- **Per source, reporting and deciding nothing** (one source was measured swinging 1.8 pt between seeds of one
  recipe): infographics **+5.52 pt [+3.47, +7.57]** (n 1,667), scanned document pages +1.44 [−0.36, +3.24]
  (n 1,666), slides +0.96 [−0.58, +2.50] (n 1,667). The gain is carried by infographics.
- **The gap to the uncompressed decoder narrows 15.2 → 12.6 pt** on these 5,000 questions
  (`expQ/passes/gate2_s42_gap_to_uncompressed.txt`: uncompressed .817 against the arm's .691 = +12.6 pt
  [+11.4, +13.8]; against the control it was +15.2 pt). The owner's "good enough" bar is within 2 pt, so a second
  pass closes about a sixth of the remaining distance at one seed.
- **THE SEED-42 READ IS HEALTHY ON EVERY LINE** (`expQ/passes/gate2_s42_read_health_208587.txt`): 5,000 of 5,000
  judged, `unparseable` 0, no judge value missing, 0 `exceeds` / traceback / out-of-memory in the log, longest of
  the 5,000 answers 1,037 characters against a 512-token cap (so 0.0% at the cap, bar ≤ 5%). Both files carry
  judge prompt `rubric` and judge model `Qwen/Qwen3-8B`. **The files pair:** the six eval-code md5s printed by
  208587 equal the control read 206673's line for line (`45f94e82` `scripts/lowrate/eval_rate.sbatch`, `b46cb720`
  `eval_mm_4b.sh`, `ef3c2b35` `scripts/eval_mm_docqa.py`, `02bc8748` `scripts/judge_mm_docqa.py`, `2a1cc007`
  `pisco/model.py`, `5a8bb256` `pisco/mm_collator.py`).
- **ARM A'S SEED-43 FINETUNE IS TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (job 208456, COMPLETED 0:0,
  10:58:33 on homer-018 = **10.98 GPU-h**; `expQ/passes/ft_A_s43_health_208456.txt`): 437 of 437 optimizer steps,
  `trainer_state` epoch exactly **1.0**, **27,968 of 28,000 rows**; config check **3 differences, 0 unexpected**
  (`expQ/passes/ft_passes_208456.out:96`); **0 NaN / 0 inf** in the 43 logged loss points; **0** matches for
  traceback / out of memory / CUDA error in the whole log; gradient norm never 0; one segment, no resume. Model at
  `expQ/passes/ft_A_s43/model`.
- **Both finetunes sit below their control's training loss — health only, deciding nothing** (owner's rule: a loss
  is not a task score). Seed 43 against control 199248: last-10 mean **0.3713 vs 0.3892**, final `train_loss`
  **0.3779 vs 0.4046**. Seed 42 against control 199247: **0.3651 vs 0.3848** and **0.3814 vs 0.4061**.
- **ARM A'S SEED-42 FINETUNE IS TRAINED AND HEALTHY** (job 208419, COMPLETED 0:0, 11:09:37 = **11.16 GPU-h**;
  `expQ/passes/ft_A_s42_health_208419.txt`): 437/437 steps, epoch 1.0, 27,968 rows, config check 3 differences /
  0 unexpected, 0 NaN, 0 traceback, 0 OOM.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: **.794** against **.749** = **+4.5 pt [+2.3, +6.7]**, 210 better /
  88 worse, sign test p 1.2e-12. Per source: infographics +5.4, scanned pages +4.3, slides +3.9. ±1.2 pt was the
  "no change" band, so the gate was released.
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better /
  13 worse, sign p 1.3e-14. (No test compares this delta with the +4.5 on the gold pages: different page sets,
  different baselines.)
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own rebuild file paired
  against itself gives **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages;
  the law lists these as "reported, deciding nothing"): numbers with both neighbours in order **44.9 → 52.8 =
  +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5 [+0.8, +6.2]; numbers with their label words
  beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2 [+4.2, +8.3]. Shuffle floors stay far below both
  models (7.1% control / 7.7% arm). **This is NOT a comparison with the first-shot dataset's +5.9 pt** on the same
  reading: consecutive steps of one chain measured from different baselines, no test run between the two
  differences (`known_issues.md` carries the row).
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no
  preemption; `expQ/passes/armA_health_206620.txt`): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978 steps,
  final epoch exactly 2.0); 0 NaN / 0 inf in 527 logged points; 0 OOM; 0 traceback; config check **1 difference,
  0 unexpected** (`num_train_epochs` 1 → 2, the arm's one knob); saved `config.json` content-identical to the
  control's.
- **The realised task mix equals the control's to 0.1 pt on all five tasks** (`expQ/passes/armA_taskmix_pooled.txt`,
  which carries its script verbatim): text 51.8 / 51.7, page rebuild 20.7 / 20.8, describe 13.7 / 13.7, find
  9.1 / 9.2, continuation 4.6 / 4.6 (and 53.0/52.9, 18.8/18.9, 14.1/14.1, 9.4/9.4, 4.8/4.7 under the other
  denominator). No unlisted second difference.
- **THE FINETUNE RECIPE WAS PROVEN TO RUN FROM THE TWO-PASS MODEL BEFORE IT WAS PAID FOR** (job 208399, 20-step
  smoke, 0.59 GPU-h, plumbing only): 20 of 20 steps at 87.45 s/step, loss 0.4822 → 0.4676, 0 NaN, 0 OOM, model
  written, config check 4 differences / 0 unexpected (the law's three plus the smoke's own step cap).
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773,
  1.43 GPU-h each): one-pass control finetunes on the 5,000 document questions, **.6648** (seed 42) and **.6684**
  (seed 43); 5,000/5,000 judged, 0 unparseable, 0 `exceeds`; the 1,500 gating rows inside the 5,000 give back each
  model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive uncompressed
  minus control = **+15.2 pt** and **+14.8 pt**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5, [−0.6, +1.3], 307 won / 289 lost, McNemar p 0.486. One SOURCE can
  still swing nearly 2 pt (infographics +1.8 [+0.1, +3.7]), so per-source rows report and never decide.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order, previous set 39.0% → first-shot set 44.9%
  = **+5.9 pt [+2.8, +9.1]** (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor 6.0 / 6.2 /
  7.2% (bar ≤ 10); plumbing printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`,
  360 gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95), over 239 steps held near 3.1e-6
  against a 3e-5 peak.

**Open, and running**

- **GATE 2, READ 2 OF 4 IS RUNNING: job 208588** — the deciding 5,000-question document read of
  `expQ/passes/ft_A_s43/model`, on homer-011 since 15:58, `--time 2:05:00`, expected ~1 h 25 min from the four
  measured twins (01:24:13 / 01:25:47 / 01:25:50 / 01:26:18). It pairs against the control read 206773 (**.6684**).
  **Its number, pooled with seed 42's, is what the owner's bar is read against.**
- **The two guard reads are not yet launched.** The law fails the gate if a guard loses ≥ 1 pt with its CI wholly
  below 0 — photographs (`mm_naturalqa_1500`), text (`text_mrqa_ood_1500`), HotpotQA at 10 paragraphs, all six sets
  in ONE job per seed through `scripts/longdoc/eval_seq.sbatch` with `MNT=512 PX=1003520`. **A positive documents
  number is NOT a pass until both guards are read.**
- **Arm B (four passes) is behind the law's single owner checkpoint** and is not reachable before arm A's gate 2 is
  complete at both seeds with its guards.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208588 | **gate 2, deciding read, seed 43** | RUNNING | since 2026-12-29 15:58 | reading 5,000 document questions | `--time 2:05:00`, argv for argv the control twin 206773; pairs against .6684 |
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
None. The project's other live jobs run under the label `textonly` (207829 finetune, 207830 its chained read) or
none (the expmon daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED** (208321) | none left on the stage-2 cell itself |
| **A-ft. seed 42** | **TRAINED** (208419); **deciding read IN: +2.64 pt** (208587) | its six house sets (the guards), after seed 43's read |
| **A-ft. seed 43** | **TRAINED, health PASSED** (208456); deciding read RUNNING (208588) | when 208588 ends: the read's health list, pair against 206773, then **pool the two seeds over 10,000 question-seed pairs** and read the bar |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, but it queues behind the guard reads |
| **B. four passes** | behind the single owner checkpoint | reachable only once arm A's gate 2 is complete with its guards |

## The submission order from here, and why
With `CAMP_MAX_SUBMIT_PER_WAKE=1` a `--dependency afterok` chain buys nothing (each job in a chain is its own
submission), so it is one submission per wake, in this order: **seed-42's six house sets** (the guards — a positive
documents number is not a pass until they are read) → **seed-43's six house sets** → gate 1(ii) as a report. Each
read is launched exactly as its control's: `scripts/longdoc/eval_seq.sbatch` with `MNT=512 PX=1003520` and
`--exclude=homer-[005-009]`, six sets in ONE job, the eval-code md5s compared with the control read's log before
anything is paid for.

**The pooled number itself costs 0 GPU-h** and is the next wake's first act once 208588 lands: pair seed 43 with
`scripts/paired_judge.py` (arm file FIRST, `known_issues.md` row 89/92), then pool the 10,000 question-seed pairs
with the namespaced-id recipe campaign `textarm` used (`expQ/textarm/adopt/pool_*.json`), and read it against the
owner's bar — pooled ≥ +1.0 pt with both seeds above 0 — with the +2.0-pt reading beside it as the law asks.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`, and it went to 208588, the deciding read of the finetune that had just ended — the
only cell on the critical path to the pooled number the owner's bar is written on. The guard reads are not on that
path and wait for the next wake.

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 208456 COMPLETED 0:0 10:58:33 homer-018; 208587 COMPLETED 0:0 01:24:13 homer-011.
- 208456: `expQ/passes/ft_passes_208456.out:96` `3 difference(s), 0 unexpected -> OK`; `grep -ci` Traceback 0,
  "out of memory" 0, "CUDA error" 0; 0 NaN/inf in the 43 `trainer_state` loss points; `global_step` 437, epoch 1.0.
- 208587: `unparseable: 0` in the log's own summary, 5,000 records all carrying a judge value, `grep -ci exceeds` 0,
  longest prediction 1,037 characters, `mems_used` 2,141,991 over 20,000 `n_images`.
- **Pairing checked BEFORE the submission, 0 GPU-h** (`CAMPAIGN.md:32`): the six md5 lines of 208587's log are
  identical to 206673's, so the arm's and control's answer files pair; the same six lines will be checked in
  208588's log next wake.
- `expmon launch --dry-run` before the real submission printed `partition=gpu-be constraint=- exclude=homer-[005-009]
  time=2:05:00` and an sbatch line argv for argv the control twin 206773's, only the model dir differing.
- 208588 confirmed RUNNING on homer-011 seconds after submission.
- Capacity at wake time: 71 free GPUs across `gpu` / `gpu-be`, 2.0 T free under the project root (floor 200 G).
- Inline analysis ran on the frontend only where `known_issues.md` rows 111 / 115 permit it (stdlib-only,
  seconds): `paired_judge.py` twice (6 s each) and one `python3 -I -c` split computation whose ALL row reproduces
  `paired_judge.py`'s +2.64 pt / 424 / 292 exactly — that reproduction is its known-positive control.

## Spend
- **96.4 GPU-h of 200 finished over 13 runs** — `expmon campaign report`'s own accounting, 2026-12-29 16:06 (the
  items: 2.8 gate 0(b) + 0.42 stage-2 smoke + 1.43 + 1.43 arm C + 63.8 arm A + 2.23 gate 1(i) + 0.59 finetune smoke
  + 11.16 + 10.98 the two finetunes + 1.40 the seed-42 read = 96.24, and expmon's figure is the one to quote).
  About **1.4 h in flight** (208588). **13 cells of `CAMP_MAX_CELLS=26`**; **1 submission this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's full decision: ~1.4 for the seed-43 read, ~1.9 + 1.9 for the two guard reads and 1.3 for the
  no-finetune report → ≈ **103 GPU-h**, inside the ~106 the law budgeted for arm A plus gate 0's 2.5 and arm C's 3.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208588), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- No GPU compute ran inside the wake; every reading quoted here comes from a job's own log or an artifact on disk.
- Files written: `expQ/passes/ft_A_s43_health_208456.txt`, `gate2_s42_read_health_208587.txt`,
  `gate2_s42_A_minus_D_5000.txt`, `gate2_s42_splits.txt`, `gate2_s42_gap_to_uncompressed.txt` (all new);
  `docs/passes_results.md` (header "Where it stands" and section 4 rewritten whole to the finished seed-42 answer
  read, the reference table and the gap paragraph updated); `display_passes.html` refreshed; this file.
- Posted to the sibling campaigns as news `n7b274d`: the seed-42 answer number with "one seed of two, not yet the
  verdict" in the line itself. The sibling `textonly` depends on this campaign's results and had only gate 1's
  rebuild number until now.
- No new `expmon gripe` this wake; nothing in expmon got in the way.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only once gate 2 is
complete at both seeds with its guards — three reads away.
