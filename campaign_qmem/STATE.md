# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 00:02 (the fifth). Question: can the question itself reach the decoder as `<MEM>` slots
(compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
The owner released the trained arm (REQUEST 2026-12-10 23:59: "yes, train seed 42 at 8 tokens per slot, as
recommended"). The seed-42 finetune with the question as slots is training (job 196239, started 00:07 on homer-009,
≈ 11.7 h for 28,000 rows = 1 epoch); its six reads are chained behind it (job 196240). Before training: an untrained
decoder loses about 20 pt on documents when the question arrives as slots (two seeds, n 1,500 paired); the start model
writes the question back from 2 slots at rate 8 (provisional, see probe R).

**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed; again
  67/67 inside G0 195933 and 195934.
- G0 feasibility PASS, 20 rows per set (80 rows) — job 195934, closed: document slots unchanged 80/80; train prompt =
  eval prompt 80/80; mixed compress finite (444 / 437 vectors); longest prompt 583 < 1,024; question tokens median
  documents 11.5, photos 14.5, text 11.0; documents question slots median at rates 4 / 8 / 16 / 32 = 4 / 2 / 1 / 1;
  20× question → 14.0× slots (bar 10); slot growth at rate 8 documents +0.50%, text +3.5%, photos +7.1%; photo
  finetune rows on the one-row padding path 100/100 → 0/100 with the question as slots.
- Identity check PASS — job 195935, closed: first 100 documents rows (slidevqa only), 100/100 identical predictions,
  slot counts and prompt lengths across commit 251acd8.
- Arm A zero-shot, seed 42 — job 196054, closed (COMPLETED 0:0, 1:10:23, homer-010), n 1,500 per set paired with
  longread's ctl_P_s42 cap-512 files: documents .455 vs .650 = −19.5 pt [−21.9, −17.1] (48 / 341, p < .001); photos
  .562 vs .686 = −12.4 [−15.0, −9.7]; text .563 vs .718 = −15.5 [−17.8, −13.1].
- Arm A zero-shot, seed 43 — job 196055, closed (COMPLETED 0:0, 1:11:09, homer-018), n 1,500 per set: documents
  .439 vs .646 = −20.7 pt [−23.1, −18.5] (37 / 348, p < .001); photos .555 vs .679 = −12.5 [−15.0, −9.9]; text
  .549 vs .719 = −17.0 [−19.3, −14.7].
  Health both seeds: 1,500 judged per file, 0 unparseable, 0 `exceeds` and 0 Error 802 in the log, 0 empty answers,
  `compress_query` true, slots = control + question (documents +0.61%, photos +5.64%, text +3.83%), ≤ 6 / 1,500
  answers ≥ 400 characters. Prediction (≥ 10 pt documents loss) held.
- Arm A trial 196053 and G0 trial 195933: plumbing PASS, closed.
- provisional: Probe R full, readback of the question compressed alone by `expQ/rebuild/P/model` — job 196095,
  closed "health" (verdict re-recorded this wake in the law's wording): 100 questions per set, documents word recall at
  rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740, numbers 1.00 / 1.00 / .93 / .58 (35 rows), exact .92 / .89 /
  .40 / .31; 0 empty of 1,500. The law's health bar (plain-text control copies ≥ 95% on every set) was MISSED on
  photos (65/100; documents and text 100/100), sourced to the check: realworldqa 0/33 obeys its own answer line in
  clear text. Not relaunched — a greedy relaunch repeats it, and the law calls a check failing on every item of a
  source a fault of the check. It decides nothing; the owner chose rate 8 with this caveat in front of him.
- provisional: Gate 1 smoke of arm Q (plumbing) — job 196096, closed (verdict re-recorded this wake): 4 of 5 bars
  PASS (config check 5 differences, 0 unexpected; `compress_query: true`; 0 NaN; question slots as G0); 96.5 s/step.
  The 5th bar, loss beside control smoke 194988, MISSED: .809 / .724 vs .515 / .519 at steps 10 / 20 (640 / 1,280
  rows), held-out .565 vs .428, gap shrinking .294 → .205. The owner saw these numbers and released the full run.

**Open, and running**
- Arm Q seed 42 finetune — job 196239, RUNNING since 00:07 on homer-009 (A100), `--time 14:40:00`.
- Arm Q seed 42 reads (6 sets) — job 196240, PENDING on `afterok:196239`.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196239 | Q seed 42 finetune, `scripts/qmem/ft_qc.sbatch 42` → `expQ/qmem/ft_qc_s42/` | RUNNING homer-009 | 0 of 28,000 at launch | ≈ 11:50 (96.5 s/step × 437) | log `expQ/qmem/ft_qc_196239.out`; config check at 00:08: 4 differences, 0 unexpected → OK (the smoke's 5 minus `max_steps`); `compress_query` ALLOWED absent → True |
| 196240 | Q seed 42 reads, `scripts/qmem/eval_qc.sbatch expQ/qmem/ft_qc_s42/model Q`, MNT=512 PX=1003520 | PENDING afterok | 6 sets (documents / photos / text / mixed QC=1; documents / text QC=0) | ≈ 2:20 after 196239 | `-p gpu-be`, excludes homer-[005-009] and the Error-802 nodes, `--time 7:00:00`, `--mem 16G` |
The 11 earlier cells (195860, 195861, 195933, 195934, 195935, 196053-196055, 196094-196096) all ended with a verdict.

## Adopted jobs
(none — longread's 195853 / 195854 / 195856 / 195988, dedup 196235, firstshot 196236 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1 | closed | — |
| Q seed 42 | training (196239), reads chained (196240) | **checkpoint-100 wake** (≈ 02:50, file `expQ/qmem/ft_qc_s42/checkpoint-100/trainer_state.json`): (1) copy the model files of checkpoint-100 (all but `optimizer.pt`, `scheduler.pt`, `training_args.bin`, plus `training_config.yaml`) to `expQ/qmem/ft_qc_s42_step100/`; (2) held-out loss at step 100 vs control .365 (law bar: < .137 above, i.e. < .502) and 0 NaN; (3) preview read of documents with `QC=1` on that checkpoint (`eval_mm_4b.sh` with `--env QC=1 --env MNT=512 --env PX=1003520`, gpu-be, exclude as 196240, `--time` ≈ 0:25 × 3 = 1:15), paired with `expQ/longread/ctl_P_s42/eval/` documents file — decides nothing, under-states the arm; (4) if (2) holds, launch seed 43: `scripts/qmem/ft_qc.sbatch 43`, same flags as 196239 after `gpucap land a100 1`, and its reads chained afterok like 196240 with the model `expQ/qmem/ft_qc_s43/model` |
| Q seed 43 | not launched | at the checkpoint-100 wake (pre-authorised once seed 42 was released; gated by the law's new mid-run bar) |
| Q2 second rate | second owner checkpoint, outside the budget | only after gate 2; rate 4 adds nothing in readback, rate 16 loses 13% of words |

Control's curve for the mid-run check (`expQ/rebuild/ft_P_s4{2,3}/checkpoint-437/trainer_state.json`):
| step (rows seen) | s42 train loss ↓ | s42 held-out ↓ | s43 train loss ↓ | s43 held-out ↓ |
|---|---|---|---|---|
| 10 (640) | .575 | — | .592 | — |
| 100 (6,400) | .421 | .365 | .419 | .415 |
| 200 (12,800) | .410 | .360 | .387 | .337 |
| 300 (19,200) | .426 | .374 | .409 | .358 |
| 437 (27,968) | .400 (step 430) | .369 | .396 (step 430) | .338 |

## Health evidence this wake
- OWNER REQUEST executed: launch recorded in the ledger (intent note with every md5), REQUEST and BLOCKED.md deleted.
- md5 at launch = the smoke's and arm A's: eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge_mm_docqa.py
  02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 8ca0cd51, mm_utils.py c3ddfd97, train.py
  c208fd69, ft_mm_4b.sh 4522a9fc, ft_qc.sbatch fdd5863d, eval_qc.sbatch 65e107a7, config_check.py 29ad1852; git 79ef735.
- `gpucap land a100 1`: yes (homer-018 / homer-020 free); the job landed on homer-009 a minute later. Training on
  homer-[005-009] is allowed (the exclude is for image EVALS; smoke 196096 ran on homer-008).
- Verifier (22:32): 7/10 supported, 3 provisional. Fixed this wake: probe R and gate 1 re-verdicted in the law's
  wording and prefixed `provisional:` here and in `docs/question_compression.md`; TL;DR reworded ("writes the
  question back", not "survives").
- Law tightened (CAMPAIGN.md "Decision gates"): arm Q mid-run bar at step 100 and the seed-43 launch condition.
- Efficiency lines: queue wait — took the partition gpucap gave (job started in 1 min). Owner wait — the checkpoint is
  one the law reserves for the owner (22 GPU-h step); nothing cheaper to ask.
- Cells used: 13 of 30. GPU-h used: ≈ 3.9 of 40 + seed 42 running (≈ 13 with its reads).

## Blockers / needs the owner
- none
