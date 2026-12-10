# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 03:02 (the sixth; woken by checkpoint-100 of seed 42). Question: can the question itself reach
the decoder as `<MEM>` slots (compressed on its own; documents still compressed without it) at no loss of judge
accuracy, and at what question rate?

## TL;DR — where this leaves the question
The seed-42 finetune with the question as slots (rate 8 tokens per slot) is a quarter through (6,400 of 28,000 rows,
0 NaN, ends ≈ 11:50); its six reads are chained behind it. At 6,400 rows its held-out loss is still .148 above the
plain-question control's (.513 vs .365), just over the .137 the law set for starting seed 43 now — so seed 43 waits
for the owner (BLOCKED.md, recommendation: wait for seed 42's own gate-2 read, 0 GPU-h). A documents preview read of
the step-100 model is running (decides nothing). Before training: an untrained decoder loses about 20 pt on documents
when the question arrives as slots (two seeds, n 1,500 paired).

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
  closed "health": 100 questions per set, documents word recall at rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740,
  numbers 1.00 / 1.00 / .93 / .58 (35 rows), exact .92 / .89 / .40 / .31; 0 empty of 1,500. The law's health bar
  (plain-text control copies ≥ 95% on every set) was MISSED on photos (65/100; documents and text 100/100), sourced to
  the check: realworldqa 0/33 obeys its own answer line in clear text. Not relaunched (a greedy relaunch repeats it;
  the verifier keeps it provisional because the law says "relaunched once"). It decides nothing.
- provisional: Gate 1 smoke of arm Q (plumbing) — job 196096, closed: 4 of 5 bars PASS (config check 5 differences,
  0 unexpected; `compress_query: true`; 0 NaN); 96.5 s/step. The 5th bar, loss beside control smoke 194988, MISSED:
  .809 / .724 vs .515 / .519 at steps 10 / 20 (640 / 1,280 rows), held-out .565 vs .428. The owner saw these numbers
  and released the full run.

**Open, and running**
- Arm Q seed 42 finetune — job 196239, RUNNING since 00:07 on homer-009 (A100), 104 of 437 steps at 03:02.
  provisional: mid-run probe at step 100 (6,400 rows, 0.23 epoch) — held-out .513 vs control .365 = +.148, law bar
  < .137 MISSED by .011; train loss .525 vs .421 (+.104); 0 NaN, 0 Error 802 (probe recorded on 196239 @6400).
- Arm Q seed 42 step-100 documents preview — job 196289, RUNNING since 03:07 on homer-010 (QC=1, MNT=512, PX=1003520,
  model `expQ/qmem/ft_qc_s42_step100/checkpoint-100`); decides nothing.
- Arm Q seed 42 reads (6 sets) — job 196240, PENDING on `afterok:196239`.
- Arm Q seed 43 — NOT launched: the owner decides (BLOCKED.md).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196239 | Q seed 42 finetune, `scripts/qmem/ft_qc.sbatch 42` → `expQ/qmem/ft_qc_s42/` | RUNNING homer-009 | 6,400 of 28,000 (0.23 epoch) at 02:55 | ≈ 11:50 (96.3 s/step) | log `expQ/qmem/ft_qc_196239.out`; checkpoint-100 copied to `expQ/qmem/ft_qc_s42_step100/checkpoint-100` (diff -rq: only optimizer.pt, scheduler.pt, training_args.bin missing) + `training_config.yaml` |
| 196289 | Q seed 42 step-100 preview, `eval_mm_4b.sh <step100 ckpt> pisco "" mm_docqa_1500_1m`, QC=1 MNT=512 PX=1003520 | RUNNING homer-010 | 1,500 questions | ≈ 03:40 (documents set took 31 min in 196054) | `-p gpu-be`, exclude homer-[005-009],[011-014],017,019, `--time 1:35:00`, `--requeue`; log `eval_mm_4b_196289.out` (0 Error 802 at start); argv 4 elements (empty LIMIT kept); result → `expQ/qmem/ft_qc_s42_step100/eval/mm_docqa_pisco_px1003520_qc_mnt512_mm_docqa_1500_1m.json`; pair with `expQ/longread/ctl_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json` |
| 196240 | Q seed 42 reads, `scripts/qmem/eval_qc.sbatch expQ/qmem/ft_qc_s42/model Q`, MNT=512 PX=1003520 | PENDING afterok | 6 sets (documents / photos / text / mixed QC=1; documents / text QC=0) | ≈ 2:20 after 196239 (≈ 14:10) | `-p gpu-be`, same exclude, `--time 7:00:00`, `--mem 16G` |
The 12 earlier cells (195860, 195861, 195933, 195934, 195935, 196053-196055, 196094-196096) all ended with a verdict.

## Adopted jobs
(none — longread's 195853 / 195856 / 195988 / 196288 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1 | closed | — |
| Q seed 42 | training (196239), preview (196289), reads chained (196240) | (1) preview wake: pair 196289's file with the control's final documents file (`scripts/paired_judge.py`), health (1,500 judged, 0 unparseable, 0 `exceeds` in the log), `expmon verdict 196289 closed "preview, decides nothing …"`; (2) gate-2 wake on 196240: the law's gate-2 table for seed 42, health cell on the six files, verdict |
| Q seed 43 | waiting for the owner (BLOCKED.md) | on a REQUEST "B" (recommended): launch at the seed-42 gate-2 wake only if seed 42 passes on its own (documents CI lower bound > −3 pt, no guard < −3 pt); lower bound in (−4, −3] → the law's "promising" owner question first; below −4 → arm closed. On "A": `gpucap land a100 1`, `expmon launch --exp qmem --stage Q -p gpu -C gpu_a100 --exclude 'homer-[011-014],homer-017,homer-019' --time 14:40:00 --requeue scripts/qmem/ft_qc.sbatch 43`, then `eval_qc.sbatch expQ/qmem/ft_qc_s43/model Q` chained afterok as 196240 |
| Q2 second rate | second owner checkpoint, outside the budget | only after gate 2; rate 4 adds nothing in readback, rate 16 loses 13% of words |

Seed-42 curve vs control (`expQ/rebuild/ft_P_s42/checkpoint-437/trainer_state.json`), same rows in the same order:
| step (rows seen, epoch) | QC train loss ↓ | control train loss ↓ | QC held-out ↓ | control held-out ↓ |
|---|---|---|---|---|
| 10 (640, 0.02) | .881 | .575 | — | — |
| 20 (1,280, 0.05) | .727 | .535 | — | — |
| 50 (3,200, 0.11) | .566 | .428 | — | — |
| 100 (6,400, 0.23) | .525 | .421 | .513 | .365 |
| 200 / 300 / 437 | — | .410 / .426 / .400 (step 430) | — | .360 / .374 / .369 |
Control seed 43 for reference: held-out .415 / .337 / .358 / .338 at steps 100 / 200 / 300 / 437.

## Health evidence this wake
- 196239 at step 100: 0 NaN lines, 0 Error 802 in the log, grad norm .40 at step 100 (max 2.11 at step 70), lr
  1.63e-5 (linear decay from 2e-5 after 22 warmup steps, the control's schedule).
- md5 at the preview launch = the finetune's and arm A's: eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 8ca0cd51, mm_utils.py
  c3ddfd97; git 13488d8 (HEAD; the tick's commits since 79ef735 touched no code the cell runs).
- Held-out rows: `pisco/train.py:197` draws the 64-row split from numpy's global RNG, seeded 42 at `__main__` before
  any load, so the control and this run very probably hold out the same 64 rows (not checked row by row).
- Verifier (00:02): 9/12 supported, 3 provisional (probe R, gate 1, the readback line of the old TL;DR) — kept
  `provisional:` above. Its note "confirm the owner's release covers seed 43": the law's budget section pre-authorises
  seed 43 once seed 42 is released, but the mid-run bar now sends it to the owner anyway (BLOCKED.md).
- CODEREVIEW.md (19:02, ft_qc.sbatch): 0 findings.
- Efficiency lines: queue wait — preview started in 1 min on homer-010. Owner wait — the seed-43 start is the law's
  owner question since the bar missed; the recommendation costs 0 GPU-h.
- Cells used: 14 of 30. GPU-h used: ≈ 3.9 + seed 42 so far ≈ 3.0 + preview ≈ 0.5.

## Blockers / needs the owner
- BLOCKED.md: start seed 43 now (≈ 13 GPU-h) or after seed 42's gate-2 read (0 GPU-h, +11 h); recommendation: wait.
