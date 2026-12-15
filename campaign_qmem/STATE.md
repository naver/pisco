# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 22:32 (the twenty-ninth; woken by the owner's REQUEST 22:28 + GATE).
Previous: 2026-12-15 21:32 (the arm-QR data build 199391 failed on a bug of its own check; fixed; owner asked).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained.
**The owner's last round, arm QR = restate-then-answer at question rate 2 (seed 42), RESTARTED this wake** on the
owner's answer A (REQUEST 2026-12-15 22:28, "restart the question-as-slots training round"; job cap 30 → 32, 0 extra
GPU-hours): the data check re-runs (job 199516, CPU), the finetune (job 199517, ≈ 12 h on one A100) is chained on it
`afterok`. Both are held until the tick commits this wake, then released by the tick.

**Settled**
- Identity re-check across merge 9ac6bf7 — job 199242, closed: 0 / 5 sets at 100 / 100 identical predictions. Control
  with the question plain: photos 76, text 98, mixed 92 of 100; arm Q (rate 8, question slots): documents 85, text 96
  of 100. Same `<MEM>` count and prompt length on 100 / 100 rows of every read. Exit 3 = the launcher's FAIL verdict
  (not a crash); 19:30 on homer-018, 0 exceeds, 0 `Error 802: system`. Consequence (law, owner answer A): those sets
  are "not paired" across the merge. provisional (untested): the cause is rounding between runs on different nodes,
  not the merge (references from homer-016 / homer-010; the merge changed neither `pisco/model.py` nor
  `scripts/eval_mm_docqa.py`). The QR reads job will report fresh − recorded control and identical-prediction counts
  at n 1,500 / 1,500 / 500: more evidence, still not an isolated cause.
- provisional: Arm Q2 (rate 2) seed 42, gate 3 FAIL — job 198805, closed: documents .609 vs .650 = −4.1 pt
  [−6.4, −2.1] (102 / 164, p < .001), n 1,500; infovqa −7.6, mpdocvqa −2.6, slidevqa −2.2. Pairs across the merge on
  the documents identity (196494 and 195935: 100 / 100). Known positive uncompressed − control +17.4 [+15.1, +19.7].
  Health 6 / 6 PASS. Slot growth documents +2.1%.
- provisional, NOT PAIRED across the merge (199242), descriptive only — job 198805: guards photos −4.1 [−6.1, −1.9],
  text −4.7 [−6.7, −2.5], mixed (n 500) −2.2 [−5.6, +1.0]; rate 2 − rate 8 documents +2.5 [+0.3, +4.8], photos +1.3,
  text +2.1, mixed +2.0; same model question plain, text −1.8 [−3.7, +0.1].
- provisional: same Q2 model with the question plain, documents −0.5 [−2.5, +1.5] (job 198805; pairs via 196494).
- provisional: Q2 training — job 198503: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config 0 unexpected,
  last-10 loss .437 ≤ .480 (owner bar; control .392); held-out .346 vs control .369 (lower, unexplained).
- Q2 step-100 preview (6,400 rows) — job 198804, decides nothing: documents .601 vs .650 = −4.9 [−7.3, −2.7];
  finished − step 100 +0.8 [−1.2, +2.7] (n 1,500; both on today's code).
- provisional: A2 zero-shot at rate 2 — job 198504, decides nothing: documents −17.5 [−19.7, −15.1] (pairs via 196494);
  photos −10.9, text −13.2 and "vs zero-shot rate 8, documents +2.1" are NOT paired across the merge (n 1,500 each).
- provisional: Q2 gate-1 smoke — job 198502: plumbing ran (20 / 20 steps = 1,280 rows, config 0 unexpected, 0 NaN);
  its loss .731 / .641 sat ABOVE the control smoke's .515 / .519 (below arm Q's .809 / .724), so the law's "loss beside
  the control smoke" was not met literally; decides nothing.
- provisional: Arm Q (rate 8) seed 42, gate 2 FAIL — job 196240 (pre-merge, no merge issue): documents .583 vs .650 =
  −6.7 pt [−9.0, −4.5] (110 / 210), n 1,500; photos −5.3, text −6.7, mixed −4.2. Seed 43 never trained. Its training
  196239 missed the loss bar of the time (last-10 .480 vs .392), stays MISSED.
- provisional: Round 2 (job 196396, n 1,500 per set, one seed): D1 both models use the question (documents control
  −58.7, arm Q −53.7); D2 the START model's rate-8 slots keep it (documents −0.5 [−1.1, +0.1], text −0.9
  [−1.7, −0.2]); D4 page picking unchanged (pick@1 .987 vs .985). Limits: arm Q's own slots read back worse (D3, n 100,
  exact .21 vs .87, job 196395); D2 text's baseline and D1's arm-Q baseline are pre-merge files that 199242 found not
  bit-identical on re-read (text 98 / 100, arm-Q documents 85 / 100); D2 text's exact-copy subset (n 1,305, −0.2 pt)
  shows that run noise is small.
- G0 PASS (195934), arm A rate 8 (196054 / 196055: documents −19.5 / −20.7), probe R (196095, provisional, health
  missed on photos), unit tests 67 / 67 (195861), identity across 251acd8 (195935, documents 100 / 100).

**Open, and running**
- Arm QR data check — job 199516 (cell 30 of 32), PENDING/held: re-checks `data/qmem_restate_{docpages,natural}`
  (copy check + every one of the 28,000 rows through the finetune's own collator: prompt ≤ 1,024, label restated).
- Arm QR finetune seed 42 — job 199517 (cell 31 of 32), PENDING/held, `afterok:199516`: 0 of 28,000 rows.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199516 | QR data check relaunch (cell 30) | PENDING, held until the tick commits | 28,000 rows to check | ≈ 10 min after release (8:19 measured in 199391) | `-p gpu-be --gres gpu:0 -c 16 --mem 50G -t 0:30:00 -x homer-[005-009]`; restate_build.py f3403f14 (limit 131072); exit 0 releases 199517 |
| 199517 | QR finetune s42 (cell 31) | PENDING, held + `afterok:199516` | 0 of 28,000 (1 epoch = 437 steps of 64 rows) | ≈ 12-13 h after start (Q2 measured 99.6 s/step) | recipe of the voided 199392 unchanged: `scripts/qmem/ft_qr.sbatch 42` e048c7aa, `-p gpu -C gpu_a100 --gres gpu:1 -c 8 --mem 48G -t 16:00:00 --requeue`; the launcher copies the step-100 snapshot itself |
| 199391 | QR data build (cell 28) | FAILED exit 3, verdict closed "health" | copy 28,000 / 28,000 PASS; row check measured nothing | — | data kept and reused by 199516 |
| 199392 | QR finetune s42 (cell 29) | cancelled this wake (`expmon kill`), verdict void | 0 | — | never started: parent 199391 failed (afterok could never be met) |

## Adopted jobs
(none — 199247 / 199248 are campaign firstshot's finetunes, 199323-199325 campaign lowrate's evals, 195708 the
daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| QR (restate, gate 4) | data check + finetune queued | If 199516 fails: diagnose (log + exit + state); the finetune 199517 then sits `DependencyNeverSatisfied` — kill + void it; any QR relaunch beyond the 32 cells is an owner question. If 199516 PASSES (exit 0, row check: max prompt ≤ 1,024, label_bad 0): record its verdict; 199517 starts by itself. At 199517's end: health (437 / 437 steps = 28,000 rows, 0 NaN, config 0 unexpected with `data.training_dataset` = the two restate sets, last-10 ≤ .480 beside Q2's .437, step-100 snapshot present), read CODEREVIEW.md on `eval_qr.sbatch` / `restate_read.py`, then the reads job (cell 32): `expmon launch --exp qmem --stage QR_read --parent 199517 --env MNT=512 --env PX=1003520 --env QCR=2 -p gpu-be -x 'homer-[005-009]' --mem 16G -t 11:30:00 scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model` (dry-run first). Gate 4 then reads per CAMPAIGN.md. |

## Health evidence and edits this wake
- Owner REQUEST 2026-12-15 22:28 (answer A) executed exactly as BLOCKED.md wrote it:
  1. `expmon kill 199392` (PENDING `DependencyNeverSatisfied`, never ran), `expmon verdict 199392 void "never started:
     its parent build 199391 failed (afterok can never be met)"`.
  2. `expmon launch --exp qmem --stage QR_build --after-commit -p gpu-be --gres gpu:0 -c 16 --mem 50G -t 0:30:00
     -x 'homer-[005-009]' scripts/qmem/restate_build.sbatch` → 199516 (dry-run first; held until the tick commits).
  3. `expmon launch --exp qmem --stage QR --parent 199516 --dependency afterok:199516 --after-commit -p gpu -C gpu_a100
     --gres gpu:1 -c 8 --mem 48G -t 16:00:00 --requeue scripts/qmem/ft_qr.sbatch 42` → 199517 (`gpucap land a100 1`:
     yes, 2 free nodes; dry-run first).
  4. CAMPAIGN.md "Budget and caps": "Cells ≤ 30" → "Cells ≤ 32 (owner, for the QR check relaunch)".
  Then BLOCKED.md (its only question, now answered) and REQUEST deleted.
- Code state at launch: git 72a0df2, every listed path clean. md5 `train.py` 6edaec6d, `mm_collator.py` 5a8bb256,
  `model.py` 2a1cc007, `ft_mm_4b.sh` 2b2a9f00 (= arm Q2's 198503), `ft_qr.sbatch` e048c7aa, `restate_build.py`
  f3403f14, `restate_build.sbatch` 959cb24c, `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py`
  02bc8748, `paired_judge.py` b1b5135d.
- CODEREVIEW.md (21:32 wake's diff, `restate_build.py` 100000 → 131072): 0 findings. VERIFY.md (21:32): 14 claims,
  0 unsupported. The ALERT (verifier 19:02) is stale; left for the owner.
- Deliverable `docs/question_compression.md`: status line and gate-4 heading now say "restarted, jobs 199516 → 199517".
- known_issues.md: no new symptom (the multiple-of-64 / stuck-child row was added last wake).
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Q2 16.7 (incl. identity3). QR ≈ 16 planned, 0 spent so far.
  Cells 31 of 32 used (the reads job is the 32nd).

## Blockers / needs the owner
- None. Nothing needed from the owner until gate 4 reads (≈ 1 day).
