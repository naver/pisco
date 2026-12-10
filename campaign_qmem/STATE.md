# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 04:02 (the eighth; woken because the step-100 documents preview, job 196289, ended). Question:
can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed without
it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
The seed-42 finetune with the question as slots (rate 8 tokens per slot) is a third through (142 of 437 steps ≈
9,100 of 28,000 rows at 04:01, 0 NaN, ≈ 98 s per step, ends ≈ 12:05); its six reads (job 196240) follow
automatically, ≈ 14:30. The step-100 preview (decides nothing) shows the decoder learning to read the question from
slots — documents .538, +8.3 pt over the untrained zero-shot read — but still 11.2 pt under the finished control, and
the train-loss gap to the control has stayed flat at ≈ .10-.11 since 6,400 rows. Seed 43 waits for seed 42's gate-2
read (owner, 2026-12-11 03:32).

**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed; again
  67/67 inside G0 195933 and 195934.
- G0 feasibility PASS, 20 rows per set (80 rows) — job 195934, closed: document slots unchanged 80/80; train prompt =
  eval prompt 80/80; mixed compress finite (444 / 437 vectors); longest prompt 583 < 1,024; question tokens median
  documents 11.5, photos 14.5, text 11.0; documents question slots median at rates 4 / 8 / 16 / 32 = 4 / 2 / 1 / 1;
  20× question → 14.0× slots (bar 10); slot growth at rate 8 documents +0.50%, text +3.5%, photos +7.1%; photo
  finetune rows on the one-row padding path 100/100 → 0/100 with the question as slots.
- Identity check PASS — job 195935, closed: first 100 documents rows, 100/100 identical predictions, slot counts and
  prompt lengths across commit 251acd8.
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
- Step-100 documents preview of arm Q seed 42 (decides nothing) — job 196289, closed (COMPLETED 0:0, 30:03,
  homer-010), model `expQ/qmem/ft_qc_s42_step100/checkpoint-100` (6,400 rows, 0.23 epoch), QC=1 MNT=512 PX=1003520,
  n 1,500 paired: .538 vs the FINISHED control ft_P_s42 .650 = −11.2 pt [−13.4, −8.9] (80 / 248, p < .001;
  infovqa −10.8, mpdocvqa −10.6, slidevqa −12.2); vs the zero-shot read 196054 (.455) = +8.3 pt [+5.9, +10.7]
  (228 / 103). Health: 1,500 judged, 0 unparseable, 0 `exceeds`, 0 Error 802, 0 empty, `compress_query` true, slots
  649,978 = control 646,042 + question (+0.61%), 2 / 1,500 answers ≥ 400 characters. A quarter-trained arm against
  a finished control: it under-states the arm.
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
- Owner decision (REQUEST 2026-12-11 03:32, standing auto-accept of the wake's recommendation "B, 0 GPU-hours"): seed
  43 waits for seed 42's gate-2 read. Recorded in the ledger (note on 196239) and in CAMPAIGN.md "Arm Q mid-run"
  (Outcome line).

**Open, and running**
- Arm Q seed 42 finetune — job 196239, RUNNING since 00:07 on homer-009 (A100), 142 of 437 steps at 04:01 (9,088
  rows, 0.32 epoch), 0 NaN, 0 Error 802, ≈ 98 s/step.
  provisional: mid-run probe at step 100 (6,400 rows) — held-out .513 vs control .365 = +.148, law bar < .137 MISSED
  by .011 (one seed, 64 held-out rows, not matched row by row; the control's own seed spread at step 100 is .365 vs
  .415).
  provisional: train-loss gap to the control on the same rows, steps 100 / 110 / 120 / 130 / 140 = .104 / .113 / .102
  / .104 / .113 (QC .486 vs control .373 at step 140; probe on 196239 @8960): flat since 6,400 rows, after falling
  .306 → .138 → .104 over steps 10 / 50 / 100.
- Arm Q seed 42 reads (6 sets) — job 196240, PENDING on `afterok:196239`.
- Arm Q seed 43 — not launched; by the owner's answer, decided at the seed-42 gate-2 wake (rule in "Open arms").

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196239 | Q seed 42 finetune, `scripts/qmem/ft_qc.sbatch 42` → `expQ/qmem/ft_qc_s42/` | RUNNING homer-009 | ≈ 9,100 of 28,000 (142 / 437 steps, 0.32 epoch) at 04:01 | ≈ 12:05 (295 steps × 98 s) | log `expQ/qmem/ft_qc_196239.out`; checkpoint-100 copied to `expQ/qmem/ft_qc_s42_step100/checkpoint-100`; `--time 14:40:00` covers it |
| 196240 | Q seed 42 reads, `scripts/qmem/eval_qc.sbatch expQ/qmem/ft_qc_s42/model Q`, MNT=512 PX=1003520 | PENDING afterok | 6 sets (documents / photos / text / mixed QC=1; documents / text QC=0) | ≈ 2:20 after 196239 (≈ 14:30) | `-p gpu-be`, exclude homer-[005-009],[011-014],017,019, `--time 7:00:00`, `--mem 16G` |
The 12 earlier cells (195860, 195861, 195933, 195934, 195935, 196053-196055, 196094-196096, 196289) all ended with a
verdict.

## Adopted jobs
(none — longread's 195853 / 195856 / 195988 / 196288 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q seed 42 | training (196239), reads chained (196240) | gate-2 wake on 196240: (1) training health — 437/437 steps = 28,000 rows, 0 NaN, last-10 loss vs control .392, config check 0 unexpected → verdict on 196239; (2) pair each QC file with its control twin (`expQ/longread/ctl_P_s42/eval/` house sets; `expQ/qcomp/ctl_P_s42/eval/*slotcheck_docqa_imgtext_500.json` mixed; uncompressed `expQ/base_qwen35_4b/eval/*_mnt512_*`), health on six files (1,500 judged, 0 unparseable, 0 `exceeds` in the LOG, ≤ 5% at the cap, slots = control + question), the law's gate-2 table in `docs/question_compression.md`, verdict on 196240, `expmon handoff tell` to longread, `expmon display` |
| Q seed 43 | owner answered WAIT (2026-12-11 03:32) | at the seed-42 gate-2 wake: documents CI lower bound > −3 pt AND no guard < −3 pt → `gpucap land a100 1`, `expmon launch --exp qmem --stage Q -p gpu -C gpu_a100 --exclude 'homer-[011-014],homer-017,homer-019' --time 14:40:00 --requeue scripts/qmem/ft_qc.sbatch 43`, then `eval_qc.sbatch expQ/qmem/ft_qc_s43/model Q` chained afterok as 196240; lower bound in [−4, −3] → the law's "promising" owner question first; below −4 → arm Q closed on seed 42 alone, seed 43 never trained |
| Q2 second rate | second owner checkpoint, outside the budget | only after gate 2; rate 4 adds nothing in readback, rate 16 loses 13% of words |

## Health evidence this wake
- 196289: `sacct` COMPLETED 0:0, 30:03, homer-010, MaxRSS 6.0 GB; log ends `=== EXIT CODE 0 ===`; 0 `exceeds`, 0
  Error 802 in the log; judge .5380, unparseable 0. Paired with `scripts/paired_judge.py` (stdlib, login node).
- 196239 at 04:01: 142 / 437 steps, 0 lines matching `nan` (case-insensitive), 0 Error 802; grad norm .27 / .29 at
  steps 130 / 140; lr 1.44e-5 (the control's linear decay).
- No code touched this wake; edits only to `campaign_qmem/STATE.md` and `docs/question_compression.md`.
- Verifier (03:38): 14/18 supported, 4 provisional (probe R, gate 1, mid-run probe, curve table) — all kept
  `provisional:` above; no unsupported claim. It reported 196289 finished (judge .538) — recorded this wake.
- CODEREVIEW.md (19:02, ft_qc.sbatch): 0 findings.
- `expmon display --exp qmem` prints "0 table rows … 0 runs" but the page has 15 rows incl. 196289 (+1 to gripe
  be8057a1).
- Cells used: 14 of 30 (the preview counted). GPU-h used ≈ 3.9 (before training) + seed 42 ≈ 4.0 so far + preview 0.5
  ≈ 8.4 of 40.

## Blockers / needs the owner
(none)
