# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 17:02 (the twelfth; woken by the owner's REQUEST of 16:52). Question: can the question itself
reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed without it) at no loss of judge
accuracy, and at what question rate?

## TL;DR — where this leaves the question
**No at 8 tokens per slot after one epoch (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired); the owner did
not close it.** Owner 2026-12-11: "I would love a version with query compression. Should we change the training task?
The model?" This wake set up and queued the law's Round 2 inference probes (D1-D5, plus the three known_issues rows
of 2026-12-11): three chained cells, smoke → build the probe sets → reads, ≈ 6.7 GPU-h, results in ≈ 8 h. Then the
owner checkpoint (BLOCKED.md with one table and ranked next-round candidates). Nothing trains before a REQUEST.
18.4 of 40 GPU-h used before these cells (≈ 25 after); 17 of 30 cells.

**Settled**
- Arm Q seed 42, gate 2 FAIL — job 196240, closed (COMPLETED 0:0, 2:01:12, homer-010): question as slots (QC=1,
  rate 8) vs control ft_P_s42 plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210, p < .001; infovqa −7.8, mpdocvqa −4.6, slidevqa −7.6); photos .633 vs .686 = −5.3 [−7.7, −2.9];
  text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4], p .04. Known-positive:
  uncompressed .824 vs control = +17.4 [+15.1, +19.7] (bar +10, recovered). Seed floor at cap 512: documents 0.4,
  photos 0.7, text 0.1, mixed 1.8 pt. Eval health: every row judged, 0 unparseable, 0 `exceeds` and 0 Error 802 in
  the log, 0 empty, `compress_query` true on the 4 QC files, slots = control + question (documents +0.61%, photos
  +5.64%, text +3.83%, mixed +0.40%); md5 = arm A and the identity check (09ae66f9 / ef3c2b35 / 02bc8748 / a3cc13b2 /
  2a1cc007 / 8ca0cd51). Re-derived this wake by `scripts/qmem/round2_report.py` (same −6.7 [−9.0, −4.5]).
- Same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs control .650 = +0.7 [−1.3, +2.6]
  (112 / 102, p .54); text .743 vs .718 = +2.5 [+0.7, +4.2] (108 / 71, p .007). Finished vs step-100 copy (196289),
  documents: +4.5 [+2.5, +6.5]; finished vs zero-shot (196054): +12.9 [+10.5, +15.1].
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; owner REQUEST 2026-12-11 03:32).
- Law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") WRONG; G0 (median 2
  question slots at rate 8, +0.495% prompt growth, 195934) and arm A (≥ 10 pt loss: −19.5 / −20.7) predictions held.
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs finished control .650 = −11.2 pt
  [−13.4, −8.9] (80 / 248); vs zero-shot .455 = +8.3 [+5.9, +10.7].
- Arm A zero-shot — jobs 196054 / 196055, closed, n 1,500 per set: documents −19.5 [−21.9, −17.1] / −20.7
  [−23.1, −18.5]; photos −12.4 / −12.5; text −15.5 / −17.0.
- G0 feasibility PASS — job 195934, closed. Identity check PASS — job 195935, closed (100 / 100 identical across
  commit 251acd8). Unit tests 67 / 67 — job 195861, closed. Trials 195933 / 196053 closed.
- provisional: Arm Q seed 42 training — job 196239, closed: 3 of 4 health bars PASS (437 / 437 steps = 28,000 rows =
  1 epoch, 0 NaN, config check 4 differences 0 unexpected); the loss bar MISSED: last-10 logged loss .480 vs control
  .392; held-out gap at steps 100 / 200 / 300 / 400 / 437 = .148 / .099 / .062 / .111 / .085. Not relaunched.
- provisional: Probe R — job 196095, closed "health" (plain-text control 65 / 100 on photos): documents word recall
  at rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740, exact .92 / .89 / .40 / .31 (n 100). Decides nothing.
- provisional: Gate 1 smoke — job 196096, closed: 4 of 5 bars PASS; loss beside control smoke MISSED.
- provisional (descriptive, D5, decides nothing; cuts made after the result, from 196240's files): documents by
  question slots 1 (73) −15.1 [−26.0, −6.8] / 2 (764) −4.3 [−7.6, −1.2] / 3 (432) −8.1 [−12.5, −3.5] / 4+ (231)
  −9.1 [−15.2, −3.5]; by answer type number (723) −5.5, words (774) −7.8; text by source DROP −16.4, TextbookQA
  −12.8, DuoRC −5.6, BioASQ −4.0, RelationExtraction −2.0, RACE +0.4 (250 each). Table in
  `docs/question_compression.md` Round 2.

**Open, and running**
- Round 2 probes, chain of three cells (`scripts/qmem/round2.sbatch`), held until the tick commits this wake's code:
  smoke 196361 → build 196362 (afterok) → read 196363 (afterok). Nothing ran yet.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196361 | D_smoke | PENDING (held for commit) | 12 rows per set; D4 6 rows; 3 tiny judge reads | ≈ 20 min after release | every path once; exit ≠ 0 on any failure, which stops the chain |
| 196362 | D_build | PENDING (afterok 196361) | 1,500 documents + 1,500 text questions | ≈ 2.3 h | writes `eval_data/qmem_{swapq,reconq8,reconq32}_{docs,text}`, `expQ/qmem/round2/` (readbacks, D3, swap permutation, gold positions) |
| 196363 | D_read | PENDING (afterok 196362) | 1,500 per set; 9 judge reads + D4 | ≈ 4 h | D4, D1, D2, step-400; ends with `round2_report.py` → `expQ/qmem/round2/round2_report.json` |

Launch flags (all three): `--exp qmem --env MNT=512 --env PX=1003520 -p gpu-be -x 'homer-[005-009],homer-[011-014],homer-017,homer-019' --after-commit`;
`--time` 1:00 / 7:00 / 12:00 = estimate × 3 (smoke ≈ 20 min; build 7,200 readbacks × 1.1 s from probe R 196095 =
2.3 h; read 5 documents sets × 28 min + 4 text × 17 min + D4 25 min from 196240 = 3.9 h); `--mem` 24G / 24G / 16G
(MaxRSS 6.3 G on 196095 / 196240, ×1.5 plus the dataset writes). md5 at launch = gate 2's (eval_mm_4b 09ae66f9,
eval_mm_docqa ef3c2b35, judge 02bc8748, paired a3cc13b2, model 2a1cc007, mm_collator 8ca0cd51); git 7ed6ad1+dirty
(the new scripts are committed by the tick, then the cells are released).

## Adopted jobs
(none — longread's 196320 / 196321 / 196322, the firstshot / dedup jobs 196335-196338 and the daemon 195708 are
others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL, seed 43 never trained | — |
| Round 2 (D1-D5 + step-400 + graded D2 + D3 beside the control) | queued (196361 → 196362 → 196363) | when 196363 ends: verdicts per cell, `round2_report.py`, the checkpoint table in `docs/question_compression.md`, then BLOCKED.md (owner picks ONE next-round change; candidates i-vi of the law, ranked by what D1-D4 say) |
| Q2 (second question rate) | behind the owner checkpoint after Round 2, outside the budget | only if D2 says information is lost at compression |

## How to read Round 2 (written before the cells; the law's "Reading" plus this wake's implementation choices)
- D1: the swap is WITHIN a source (the law says only "another row's, never the same document"): a row receives the
  question of another row of the same source that shares no page (md5 of image bytes / non-empty document text) and
  has different question text; fixed derangement, `random.Random(0)`, permutation in `expQ/qmem/round2/swap_perm.json`.
  The judge sees the swapped question with the original answers (eval_mm_docqa writes the row's question); the
  known positive (control drops ≥ 20 pt on documents) tells whether that works.
- D2 decides only if the rate-32 rebuilt question drops the control (CI below 0) — known_issues 2026-12-11. Rows are
  also split exact copy vs altered (descriptive).
- D3 compares arm Q's readback with the CONTROL finetune's, not only with the start model; a model whose plain
  "repeat the question" misses 95% has a D3 number that decides nothing.
- D4 known positive: the control's pick@1 minus mean chance (|gold| / pages per row) ≥ 15 pt.
- The learning curve (step 100 / 400 / final, documents) sits beside the probes so a task change is not credited
  with what more of the same training would give.

## Health evidence and edits this wake
- REQUEST 2026-12-11 16:52 executed: not closed; Round 2 + the three known_issues rows queued; REQUEST deleted;
  BLOCKED.md (finer rate or close?) deleted as answered (none of A / B / C).
- New files: `scripts/qmem/round2.sbatch`, `round2_build.py`, `attn_probe.py`, `round2_report.py` (freely
  patchable path). Checks on the login node, stdlib only: `bash -n` and `py_compile` pass; the swap derangement
  tested on a synthetic 1,500-row set (3 sources, same-page groups up to 7, duplicate questions: 0 invalid rows);
  `round2_report.py` run on the existing files re-derives gate 2 exactly (documents −6.7 [−9.0, −4.5], text −6.7
  [−9.0, −4.5]) and gives D5. No model code ran on the login node; the smoke cell is the first GPU run.
- A symlink trap caught before launch (`zs_P_s42/model/..` resolves into `expQ/rebuild/`) → known_issues row.
- `docs/question_compression.md`: status paragraph rewritten, the post-hoc "where the loss sits" paragraph replaced
  by the Round 2 section (probe table, D5 table with CIs). CAMPAIGN.md not edited (an edit voids the question review).
- GPU-h used: 18.4 of 40 before these cells. Cells: 17 of 30.

## Blockers / needs the owner
- None now. The owner checkpoint comes after Round 2 (BLOCKED.md then).
