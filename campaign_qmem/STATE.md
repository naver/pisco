# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 22:32 (the fourth). Question: can the question itself reach the decoder as `<MEM>` slots
(compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
Everything before training is in; the owner checkpoint is written (BLOCKED.md). The question survives compression at
8 tokens per slot (the start model rebuilds it from 2 slots, documents word recall .988), but untrained decoders lose
about 20 pt on documents when the question comes as slots. Only the trained arm Q can answer the owner's question.

**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed; again 67/67 inside G0 195933 and 195934.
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
  answers ≥ 400 characters (so ≤ 0.4% at the 512 cap). Realworldqa answers stay 1-2 characters: the format line in
  the question is still obeyed from slots. Prediction (≥ 10 pt documents loss) held.
- Probe R full, readback of the question compressed alone by `expQ/rebuild/P/model` — job 196095, closed (exit 3 by
  design, 25:47, homer-010), 100 questions per set: documents word recall at rates 4 / 8 / 16 / 32 = .993 / .988 /
  .869 / .740, numbers 1.00 / 1.00 / .93 / .58 (35 rows), exact .92 / .89 / .40 / .31; photos word recall .987 /
  .989 / .900 / .734; text 1.000 / .979 / .842 / .788; 0 empty of 1,500. Health bar missed by the CONTROL prompt only
  (plain copy photos 65/100: realworldqa 0/33 obeys its own answer line; documents and text 100/100) — known_issues.
  Prediction (verbatim at 4 and 8, words lost at 16-32) held. Trial 196094 closed (plumbing, same limit on 5 rows).
- Gate 1 smoke of arm Q (plumbing) — job 196096, closed (COMPLETED 0:0, 39:31, homer-008, 0 Error 802): 20 steps =
  1,280 rows (0.046 epoch); config check 5 differences, 0 unexpected; `compress_query: true` resolved; 0 NaN;
  96.5 s/step. Loss .809 / .724 at steps 10 / 20 vs control smoke 194988 .515 / .519 (held-out .565 vs .428): starts
  higher, gap shrinking .294 → .205 — read as the zero-shot gap, not a fault (known_issues).
- Arm A trial 196053 and G0 trial 195933: plumbing PASS, closed.

**Open, and running**
- Nothing running. Arm Q seed 42 (the full compress-query finetune) waits on the owner checkpoint in BLOCKED.md.

## Owned jobs (jobid | arm | state | rows | eta | note)
All 11 cells ended and carry a verdict: 195860, 195861 (unit tests), 195933, 195934 (G0), 195935 (identity), 196053
(arm A trial), 196054, 196055 (arm A), 196094, 196095 (probe R), 196096 (gate 1). Files: `expQ/qmem/zs_P_s4{2,3}/eval/`,
`expQ/qmem/probeR_196095/probeR.json`, `expQ/qmem/ft_qc_s42_smoke20/`, logs `expQ/qmem/*_<jid>.out`.

## Adopted jobs
(none — longread's 195853 / 195854 / 195856 / 195988 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity | PASS | — |
| A zero-shot | closed both seeds | — |
| R readback | closed: rate 8 = rate 4 in readback, 16 / 32 lose words | — |
| gate 1 smoke | closed (plumbing OK, loss above control as expected) | — |
| Q compress-query finetune | **waits on the owner** (BLOCKED.md) | on REQUEST: `expmon launch --exp qmem --stage Q -p gpu --constraint gpu_a100 --exclude 'homer-[011-014],homer-017,homer-019' --requeue --time 14:40:00` (96.5 s/step × 437 × 1.25) after `gpucap land a100 1`, `scripts/qmem/ft_qc.sbatch 42`; reads chained afterok: `scripts/qmem/eval_qc.sbatch <expQ/qmem/ft_qc_s42/model> Q` with `--env MNT=512 --env PX=1003520`, `-p gpu-be --exclude 'homer-[005-009],homer-[011-014],homer-017,homer-019'`, `--time` from 196054 (1:10 for 3 sets → 6 sets incl. mixed ≈ 2:20, × 3 = 7:00), `--mem 16G`. Then seed 43 (pre-authorised once 42 is released). Mid-run: loss vs `expQ/rebuild/ft_P_s42/checkpoint-437/trainer_state.json` (step 10 .575, 20 .535, end ≈ .39); copy checkpoint-100 before step 300 |
| Q2 second rate | second owner checkpoint, outside the budget; rate 4 adds nothing in readback, rate 16 loses 13% of words | — |

## Health evidence this wake
- md5 unchanged from the 20:32 launches (no shared file edited; `git status` shows only campaign_qmem and docs edits).
- Verifier (20:32): 9/9 claims supported, no caveat to fix. CODEREVIEW.md (19:02): 0 findings on `ft_qc.sbatch`.
- Cells used: 11 of 30. GPU-h used: ≈ 3.9 of 40 (sacct elapsed of the 9 GPU cells).
- `expmon handoff tell` posted the zero-shot result to longread (news n63b657).

## Blockers / needs the owner
- BLOCKED.md "Owner checkpoint: train the question-as-slots model (seed 42)?" — recommendation A, ≈ 13 GPU-h now
  (≈ 26 with seed 43, inside the 40).
