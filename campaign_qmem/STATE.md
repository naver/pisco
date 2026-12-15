# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 21:32 (the twenty-eighth; woken by a failure: the arm-QR data build, job 199391).
Previous: 2026-12-15 20:32 (owner REQUEST 20:10 executed: the fresh control read joined arm QR's reads job).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained.
**The owner's last round (REQUEST 2026-12-15 19:59, option B), arm QR = restate-then-answer at question rate 2, is
PAUSED on an owner question.** Its data build (job 199391) wrote both training sets correctly (copy check PASS), but
its row-by-row check crashed on every row on a bug of the check itself (fixed, one line). The chained finetune (199392)
can never start. Restarting needs 2 jobs over the law's cap of 30 → BLOCKED.md (0 extra GPU-hours).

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

**Open, waiting on the owner**
- Arm QR (restate-then-answer, question rate 2, seed 42): data written and copy-checked; row check to re-run (CPU,
  ≈ 10 min) → finetune (≈ 12.5 h) → reads (one job, includes the fresh control read). Waits on BLOCKED.md.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199391 | QR data build (cell 28) | FAILED exit 3, 8:19 on homer-019, MaxRSS 32.8 GB; verdict closed "health" | copy 28,000 / 28,000 PASS; row check 0 / 28,000 measured | — | every row raised `ValueError: … truncation length (100000) is not a multiple of pad_to_multiple_of (64)`: the check's own collator limit. Data kept: `data/qmem_restate_docpages` 11G, `_natural` 538M |
| 199392 | QR finetune s42 (cell 29) | PENDING `DependencyNeverSatisfied` (parent 199391 failed) | 0 of 28,000 | never, as is | left in place: killing and relaunching it is step 1 of the BLOCKED.md recommendation (the law's pre-authorised table has no "kill a stuck child" row) |

## Adopted jobs
(none — 199247 / 199248 are campaign firstshot's finetunes, 199323-199325 campaign lowrate's evals, 195708 the
daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| QR (restate, gate 4) | paused: owner question | on the owner's REQUEST: execute BLOCKED.md's 4 steps exactly (kill 199392 + verdict void; check job `-t 0:30:00 --mem 50G`; finetune chained afterok, recipe of 199392; law cap 30 → 32). Then `wake-when job:<finetune>`; at its end: health (437 / 437, 0 NaN, last-10 ≤ .480, step-100 snapshot), CODEREVIEW.md on `eval_qr.sbatch` / `restate_read.py`, then the reads job: `expmon launch --exp qmem --stage QR_read --parent <finetune> --env MNT=512 --env PX=1003520 --env QCR=2 -p gpu-be -x 'homer-[005-009]' --mem 16G -t 11:30:00 scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model`. If the owner says close (option B): final grid, RETRO.md, standby |

## Health evidence and edits this wake
- Diagnosis of 199391 (state FAILED + exit 3 + log together): exit 3 = the script's "a check failed"; the log's PROBLEM
  lines are 28,000 rows "raised in the collator" + the same 28,000 "not restated" (the second is a consequence: an
  errored row has no supervised text). The error line is raised by transformers 5.5.0
  `tokenization_utils_base.py:2381-2391` (read in the pixi env) when truncation and padding are both on and
  `max_length % pad_to_multiple_of != 0`; `MultimodalFineTuningCollator` calls the decoder tokenizer with
  `padding="longest", truncation=True, max_length=decoder_max_length, pad_to_multiple_of=64` (`pisco/mm_collator.py:
  707-716`). The check's limit was 100000 (100000 % 64 = 32). The finetune's 1,024 % 64 = 0: training is not affected.
  Web search on the exact line: only the general HF padding / truncation docs, nothing specific.
- Patch (`scripts/qmem/` is freely patchable; 1 line): `scripts/qmem/restate_build.py` 79b6f7dd → f3403f14,
  `decoder_max_length=100000` → `131072` (= 2,048 × 64; padding stays "longest", so no extra memory). `py_compile` OK.
  Not smoke-run: any run is a QR relaunch (owner question); the full check (8:19, CPU) IS its own smoke. The tick
  commits it.
- Deliverable `docs/question_compression.md`: status line and gate-4 heading now say "paused, waits on the owner".
- known_issues.md: new row (measuring collator limit must be a multiple of 64; a failed parent leaves its afterok child
  stuck).
- ALERT (verifier 19:02) is stale: the latest VERIFY.md has 0 unsupported of 15 claims. Left in place for the owner.
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Q2 16.7 (incl. identity3). QR ≈ 16 planned, 0 spent (the build was CPU).
  Cells 29 of 30 used.

## Blockers / needs the owner
- BLOCKED.md: restart arm QR with 2 jobs over the cap (30 → 32), 0 extra GPU-hours. Recommendation A. NEXT: waiting-owner.
