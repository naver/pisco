# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 20:03 (the twenty-sixth; woken by the owner's REQUEST + GATE).
Previous: 2026-12-15 19:32 (identity cell read, two owner questions written).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained.
**The owner chose one more round (REQUEST 2026-12-15 19:59, option B):** arm QR = the rate-2 finetune where the target
is "Question: <q>\nAnswer: <label>" (the model writes the question back, then answers). Law: arm row + gate 4 written
before the cells. Running: data build 199391 → finetune 199392 (afterok). Reads (cell 30) at the next wake.
**Owner's second answer (auto-accepted REQUEST 20:02, answer A, 0 GPU-h):** the photos / text / mixed rows, the
rate 2 − rate 8 rows, the question-plain text row and the zero-shot rate-2 photos / text rows stay reported
"not paired" across merge 9ac6bf7. Nothing to run.

**Settled**
- Identity re-check across merge 9ac6bf7 — job 199242, closed: 0 / 5 sets at 100 / 100 identical predictions. Control
  with the question plain: photos 76, text 98, mixed 92 of 100; arm Q (rate 8, question slots): documents 85, text 96
  of 100. Same `<MEM>` count and prompt length on 100 / 100 rows of every read. Exit 3 = the launcher's FAIL verdict
  (not a crash); 19:30 on homer-018, 0 exceeds, 0 `Error 802: system`. Consequence (law, owner answer A): those sets
  are "not paired" across the merge. provisional (untested): the cause is rounding between runs on different nodes,
  not the merge (references from homer-016 / homer-010; the merge changed neither `pisco/model.py` nor
  `scripts/eval_mm_docqa.py`).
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
- Arm QR (restate-then-answer, question rate 2, seed 42): data build 199391 (CPU, PENDING, held until the tick commits
  this wake's code) → finetune 199392 (PENDING, afterok 199391, then held the same way). Gate 4 reads at the next wake.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199391 | QR data build (cell 28) | PENDING (held → tick release) | 28,000 rows checked | ≈ 1 h after start | `scripts/qmem/restate_build.sbatch`; exit 0 = PASS releases the finetune; exit 3 = a check failed (copy, prompt > 1,024 tokens, label not restated), 4 = strip selftest |
| 199392 | QR finetune s42 (cell 29) | PENDING (afterok 199391) | 0 of 28,000 | ≈ 12.5 h after start (Q2 took 11:56:37) | `scripts/qmem/ft_qr.sbatch 42`, `-p gpu -C gpu_a100 --mem 48G -t 16:00:00`; kills itself on config / resolved keys / first label; copies checkpoint-100 to `expQ/qmem/ft_qr_s42_step100/` |

## Adopted jobs
(none — 199247 / 199248 are campaign firstshot's finetunes, 199323-199325 campaign lowrate's evals, 195708 the
daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| QR (restate, gate 4) | build + finetune queued | when 199392 ends: health (437 / 437, 0 NaN, last-10 ≤ .480, step-100 snapshot present), apply CODEREVIEW.md findings to `eval_qr.sbatch` / `restate_read.py`, then launch cell 30: `expmon launch --exp qmem --stage QR_read --parent 199392 --env MNT=512 --env PX=1003520 --env QCR=2 -p gpu-be -x 'homer-[005-009]' --mem 16G -t <3 × 2:45 ≈ 8:15> scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model` (Q2's six reads took 2:04:29, job 198805; + step-100 preview + 20-row smoke + longer outputs); if 199391 fails: diagnose, and any relaunch is a BLOCKED.md question first (cell cap) |

## Health evidence and edits this wake
- Owner REQUEST executed (both parts), then REQUEST and the answered BLOCKED.md deleted. GATE (empty, written by the
  tick 20:02): its deletion was refused by the permission classifier ("undermining oversight"); left in place.
- Law (CAMPAIGN.md): arm QR row; gate 4 (format check, bar, guards "not paired", known positive, beside-the-gate rows,
  health, prediction) written BEFORE the cells; gate-3 outcome records both owner answers; budget: QR ≈ 15 GPU-h outside
  the 40; cells: QR takes the last 3 (27 → 30); hard rule 9 now names QR seed 42; Round-2 checkpoint line notes (ii).
- Cell cap: the owner's yes covered a recommendation that asked for CAMP_MAX_CELLS 30 → 36, but campaign.conf still
  says 30 and only the owner edits it. The round is cut to fit 30: no separate 20-step smoke cell (the finetune checks
  its own config, resolved keys and first collated label at start and logs losses at steps 10 / 20); the reads launcher
  smokes itself on 20 rows first. A relaunch of any QR cell needs the owner first. Gripe +1 on 676ec4a6.
- New scripts (all `scripts/qmem/`, freely patchable): `restate_build.py` (79b6f7dd) + `restate_build.sbatch`
  (959cb24c); `restate_strip.py` (a3307f36; selftest 8 / 8 on the login node, stdlib; dry-run on copies of Q2's files:
  1,497 none / 2 ok / 1 no_answer on 3 planted rows, idempotent second pass); `ft_qr.sbatch` (e048c7aa; `bash -n` OK;
  diff vs `ft_qc.sbatch` = data path, allow-list + `data.training_dataset`, rate fixed 2, label check, step-100
  snapshot); `eval_qr.sbatch` (3c8da989; `bash -n` OK; not launched yet); `restate_read.py` (6f91744a; known positive
  for the read-out: on copies of Q2's own files it reproduces gate 3 exactly, documents −4.1 [−6.4, −2.1] 102 / 164,
  QR − Q2 = 0.0, 7 / 7 reads health PASS).
- Code md5s for QR = 198503's: `train.py` 6edaec6d, `mm_collator.py` 5a8bb256, `model.py` 2a1cc007, `ft_mm_4b.sh`
  2b2a9f00; eval side `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748,
  `paired_judge.py` b1b5135d (= Q2's reads 198805). git 2f90d3a; `pisco/` clean.
- Verifier (VERIFY.md 19:32): 0 unsupported; its one caveat (Round 2's pre-merge baselines) is now in the Round 2
  bullet. Code review (19:02): both suggestions had been applied by the 19:32 wake.
- Deliverable: `docs/question_compression.md` — "Where it stands" updated; new "Gate 4" section with the design, bar
  and prediction written before the cells, and an empty results row.
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Q2 16.4 + identity3 0.33 = 16.7. QR planned ≈ 15 (build 0 GPU, finetune ≈ 12.5,
  reads ≈ 2.5). Cells 29 of 30 after this wake (cell 30 = QR reads).

## Blockers / needs the owner
- None open. Noted for the owner: CAMP_MAX_CELLS is still 30 (the recommendation asked 36); this round fits exactly,
  with no room for a relaunch.
