# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 19:32 (the twenty-fifth; woken by the verifier ALERT + the end of the identity cell 199242).
Previous: 2026-12-15 19:02 (gate 3 read, BLOCKED.md written, identity cell launched).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained. The identity re-check (job 199242) failed on
every other set, so the photos / text / mixed rows and the rate-2 − rate-8 rows are "not paired" (law). Nothing runs.
**Two owner questions are open in BLOCKED.md:** (1) close, or one more round (recommended: restate-then-answer
finetune, ≈ 15 GPU-h, needs the cell cap raised 30 → 36); (2) report the unpaired rows as "not paired" (recommended,
0 GPU-h).

**Settled**
- Identity re-check across merge 9ac6bf7 — job 199242, closed: 0 / 5 sets at 100 / 100 identical predictions. Control
  with the question plain: photos 76, text 98, mixed 92 of 100; arm Q (rate 8, question slots): documents 85, text 96
  of 100. Same `<MEM>` count and prompt length on 100 / 100 rows of every read. Exit 3 = the launcher's FAIL verdict
  (not a crash); 19:30 on homer-018, 0 exceeds, 0 `Error 802: system`. Consequence (law): those sets are "not paired"
  across the merge. provisional (untested): the cause is rounding between runs on different nodes, not the merge
  (references from homer-016 / homer-010; the merge changed neither `pisco/model.py` nor `scripts/eval_mm_docqa.py`).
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
  [−1.7, −0.2]); D4 page picking unchanged (pick@1 .987 vs .985). Limit: arm Q's own slots read back worse (D3, n 100,
  exact .21 vs .87, job 196395).
- G0 PASS (195934), arm A rate 8 (196054 / 196055: documents −19.5 / −20.7), probe R (196095, provisional, health
  missed on photos), unit tests 67 / 67 (195861), identity across 251acd8 (195935, documents 100 / 100).

**Open, and running**
- Nothing runs. Waiting on the owner (BLOCKED.md, two sections).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| — | — | — | — | — | none in the queue |

## Adopted jobs
(none — 199247 / 199248 are campaign firstshot's finetunes, 199323-199325 campaign lowrate's evals, 195708 the
daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| next round | waiting on the owner (BLOCKED.md section 1) | on a REQUEST: B → build `data/qmem_restate_*` + strip script under `scripts/qmem/`, write the arm row + gate in CAMPAIGN.md BEFORE any cell, smoke → finetune → reads chain (if section 2 answer includes C, add a control read of photos / text / mixed in the same job as the arm's reads); A → final report, RETRO, `expmon campaign standby` |
| unpaired rows | waiting on the owner (BLOCKED.md section 2) | A (recommended, 0 GPU-h) → nothing to run, rows stay labelled; B → two pinned re-reads (`identity2.sbatch` with a READS subset, ≈ 0.2 GPU-h); C → only with the restate round |

## Health evidence and edits this wake
- Diagnosed the only ✗: 199242 `FAILED exit=3:0` = the launcher's identity FAIL verdict (`RESULT identity_pass=0/5`
  in `expQ/qmem/identity2_199242.out`), all 5 evals rc 0, 0 exceeds, 0 `Error 802: system`. Not transient, not a
  crash: a measured result. Cause analysis: inputs identical (mems / prompt tokens 100 / 100 every read); `git diff
  9ac6bf7^1 9ac6bf7` on the eval path = only a `raise` in `MultimodalFineTuningCollator.__call__` and an AE-window
  decode in the pretraining collator; `pisco/model.py`, `scripts/eval_mm_docqa.py`, `pixi.lock` unchanged; greedy
  decoding (`do_sample=False`). The photos / text control references were written by 195853 on homer-016 with the
  251acd8 code (EXPERIMENTS.md:1993), the others on homer-010. Node vs run-to-run is untested.
- Verifier fixes (VERIFY.md 19:02): the guards bullet is now "not paired" (backed by 199242); A2 and the gate-1 smoke are
  `provisional:` with the reasons stated; BLOCKED.md section 1 no longer says photos / text "lose the same" without
  the pairing caveat.
- Code review (CODEREVIEW.md 19:02, 2 suggestions, 0 critical) — both applied (freely patchable `scripts/qmem/`):
  `identity_read.py` PASS now also needs identical `<MEM>` counts and prompt tokens (md5 7b9c665a);
  `identity2.sbatch` turns "eval rc 0 but no output file" into rc 1 (md5 0cd67de0). `bash -n` OK, `py_compile` OK;
  re-run on the recorded files: documents control PASS exit 0, photos control FAIL 76 / 100 exit 3. Cell 199242 ran
  the old versions (20a95b8e / 48c9c571); its verdict is unchanged by the fix (mems and tokens were 100 / 100).
- Deliverable: `docs/question_compression.md` — "Where it stands", gate-3 verdict column, a "paired across the code
  update?" column on the beside-the-gate table, a pairing paragraph with the 5 identity numbers. `expmon display --exp
  qmem` refreshed (page has 28 rows; the printed "0 table rows" is gripe 43db294f, already ×22).
- Law: gate-3 outcome line in CAMPAIGN.md now records 199242's result. known_issues.md: one new row (identity below
  100 / 100 with identical inputs).
- Posted to firstshot / lowrate: `expmon handoff tell` news n8b1af1 (re-reads on another node are not bit-identical).
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Round 3 (Q2) 16.4 against ≈ 15 planned, + identity3 0.33 = 16.7. Cells 27 of 30.

## Blockers / needs the owner
- BLOCKED.md section 1 (2026-12-15): close, or one more round (recommended B: restate-then-answer finetune at rate 2,
  ≈ 15 GPU-h, plus `CAMP_MAX_CELLS` 30 → 36 in campaign.conf).
- BLOCKED.md section 2 (2026-12-15): the photos / text / mixed and rate-2 − rate-8 rows are "not paired" — accept that
  label (recommended, 0 GPU-h), tell node from code (≈ 0.2), or a fresh control read with the restate round (≈ 1.5).
