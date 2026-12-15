# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 19:02 (the twenty-fourth; woken by the unreviewed-code ALERT + idle, after 20 h held by the
login's usage limit). Previous: 2026-12-14 22:02, cut by the usage limit after launching the preview and the reads
(it wrote no STATE.md; its verdicts and launches are in the ledger).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained. Rate 2 beats rate 8 by +2.5 [+0.3, +4.8]
and plateaued by 0.23 epoch. **The law now asks the owner once (BLOCKED.md, 2026-12-15): close, or one more round
(recommended: restate-then-answer finetune, ≈ 15 GPU-h, needs the cell cap raised 30 → 36).** Running: the identity
cell 199242 that licenses the guard rows and the rate-2 − rate-8 rows across merge 9ac6bf7.

**Settled**
- provisional: Arm Q2 (rate 2) seed 42, gate 3 FAIL — job 198805, closed: documents .609 vs .650 = −4.1 pt
  [−6.4, −2.1] (102 / 164, p < .001), n 1,500; infovqa −7.6, mpdocvqa −2.6, slidevqa −2.2. Known positive
  uncompressed − control +17.4 [+15.1, +19.7]. Health 6 / 6 PASS. Slot growth documents +2.1%.
- provisional, guards (pair across the merge only after 199242): photos −4.1 [−6.1, −1.9], text −4.7 [−6.7, −2.5],
  mixed (n 500) −2.2 [−5.6, +1.0] — job 198805.
- provisional, beside gate 3 (deciding nothing; rate-8 rows also wait on 199242): rate 2 − rate 8 documents +2.5
  [+0.3, +4.8] p .031, photos +1.3 [−0.9, +3.5], text +2.1 [+0.1, +4.2], mixed +2.0 [−1.6, +5.8]; same model
  question plain documents −0.5 [−2.5, +1.5], text −1.8 [−3.7, +0.1] — job 198805.
- provisional: Q2 training — job 198503: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config 0 unexpected,
  last-10 loss .437 ≤ .480 (owner bar; control .392, arm Q .479); held-out .346 vs control .369 (lower, unexplained).
- Q2 step-100 preview (6,400 rows) — job 198804, decides nothing: documents .601 vs .650 = −4.9 [−7.3, −2.7];
  finished − step 100 +0.8 [−1.2, +2.7] (n 1,500).
- A2 zero-shot at rate 2 — job 198504, decides nothing: documents −17.5 [−19.7, −15.1], photos −10.9, text −13.2
  (n 1,500 each); vs zero-shot rate 8 documents +2.1 [+0.3, +3.9].
- Q2 gate-1 smoke — job 198502, plumbing PASS: 20 / 20 steps = 1,280 rows, config 0 unexpected, 0 NaN.
- provisional: Arm Q (rate 8) seed 42, gate 2 FAIL — job 196240: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210), n 1,500; photos −5.3, text −6.7, mixed −4.2. Seed 43 never trained. Its training 196239 missed the
  loss bar of the time (last-10 .480 vs .392), stays MISSED.
- Identity across merge 9ac6bf7 for DOCUMENTS with the question plain only — job 196494: 100 / 100 same predictions.
  Other sets and question-as-slots reads: job 199242 (running).
- provisional: Round 2 (job 196396, n 1,500 per set, one seed): D1 both models use the question (documents control
  −58.7, arm Q −53.7); D2 the START model's rate-8 slots keep it (documents −0.5 [−1.1, +0.1], text −0.9
  [−1.7, −0.2]); D4 page picking unchanged (pick@1 .987 vs .985). Limit: D2 tested the start model's slots; arm Q's
  own slots read back worse (D3, n 100, exact .21 vs .87, job 196395), so compressor drift is not ruled out.
- G0 PASS (195934), arm A rate 8 (196054 / 196055: documents −19.5 / −20.7), probe R (196095, provisional, health
  missed on photos), unit tests 67 / 67 (195861), identity across 251acd8 (195935).

**Open, and running**
- Identity cell, stage identity3 — job 199242 RUNNING on gpu-be since ≈ 19:20: the control on photos / text / mixed
  (question plain) and arm Q on documents / text (rate 8), 100 rows each, no judge, vs the files gate 3 pairs with.
  PASS per set = 100 / 100 identical predictions (`RESULT identity_pass=N/5` in `expQ/qmem/identity2_199242.out`).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199242 | identity3 | RUNNING gpu-be | 5 reads × 100 rows | ≈ 20:00-20:30 | `scripts/qmem/identity2.sbatch`, env MNT=512 PX=1003520, exclude homer-[005-009],[011-014],017,019, `--time 1:30:00` (= 4:53 of 195935 × 6 read-equivalents × 3) |

## Adopted jobs
(none — the other jobs in the queue belong to the daemon 195708 and project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×2, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| identity3 (199242) | running | read `RESULT identity_pass` and each `RESULT identity verdict=` line; `expmon verdict 199242 closed`; in docs/question_compression.md Gate 3 mark each guard row and each rate-2 − rate-8 row "paired" (100 / 100) or "not paired" (below); a set below 100 / 100 is never paired across the merge (law) |
| next round | waiting on the owner (BLOCKED.md) | on a REQUEST: execute it. B → build `data/qmem_restate_*` + strip script under `scripts/qmem/`, write the arm row + gate in CAMPAIGN.md BEFORE any cell, smoke → finetune → reads chain; A → final report, RETRO, `expmon campaign standby` |

## Health evidence and edits this wake
- Diagnosed: no ✗ for this campaign. 198502 / 198503 / 198504 / 198804 / 198805 all COMPLETED 0:0. The one
  `Error 802` match in `eval_qc_198805.out` is its own HEALTH line ("Error 802: 0"), not a fault.
- Gate 3 read: `python3 -I scripts/qmem/q2_read.py Q2 --json expQ/qmem/q2/q2_read.json` (stdlib, exit 0). Descriptive cut
  (by source, question slots, answer length — mean 14.8 characters for both models) done inline, decides nothing.
- md5 at launch of 199242 = those of 198805 (eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748,
  paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256); identity2.sbatch 20a95b8e, identity_read 48c9c571;
  git b9b35bf, these paths clean.
- CODE REVIEW: the 2026-12-14 review did not run (reviewer login out of quota); its 2 files are `scripts/qmem/q2_read.py`
  (ran clean this wake, numbers match `paired_judge.py` run by hand) and `scripts/qmem/identity2.sbatch` (checked by
  hand: each new file name matches `eval_mm_4b.sh:33-64` for its env, references exist). The tick retries the review.
- Law: gate-3 outcome written under Gate 3 (CAMPAIGN.md), slot-growth expectation marked (photos +19.8% vs ≈ +28%).
- Deliverable: docs/question_compression.md — "Where it stands", new Gate 3 section, rate table; compression-rate
  wording per the owner (known_issues row 1). `expmon display --exp qmem` refreshed (page has 28 rows; the printed
  "0 table rows" is gripe 43db294f, +1 logged).
- Posted to firstshot / longread / lowrate: `expmon handoff tell` news neb44d6 (keep the question plain).
- Points: closed `q-rows-seen` (28,000 / 28,000); recorded `gate-docs-lower-bound` = −0.064 (bar > −0.03).
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Round 3 (Q2) spent 16.4 against ≈ 15 planned (smoke 0.64, finetune 11.94,
  A2 1.23, preview 0.51, reads 2.07): 1.4 over, mostly the reads. identity3 ≈ 0.5 more. Cells 27 of 30.
- Efficiency line (usage limit held this loop 20 h): moving the loop to another login is the owner's
  (campaign.conf / `~/.claude`, which the wake may not edit); not asked, it does not block the plan.

## Blockers / needs the owner
- BLOCKED.md (2026-12-15): after gate 3 — close, or one more round (recommended B: restate-then-answer finetune at
  rate 2, ≈ 15 GPU-h, plus `CAMP_MAX_CELLS` 30 → 36 in campaign.conf). Nothing else waits on the owner.
