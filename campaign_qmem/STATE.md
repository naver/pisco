# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 17:32 (the thirteenth; woken by the code-review ALERT and the failed Round 2 smoke). Question: can
the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed without it)
at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**provisional: no at 8 tokens per slot after one epoch** (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired,
job 196240; provisional because its training run 196239 missed the law's loss-health bar and was not relaunched). The
owner did not close it (REQUEST 2026-12-11 16:52: "I would love a version with query compression. Should we change the
training task? The model?"). The Round 2 inference probes (D1-D5) are queued again: the first chain died in its smoke
after 10 s on a bug in the new builder script; this wake fixed it (2 lines) and relaunched smoke → build → read, held
until the tick commits the fix. ≈ 6.7 GPU-h, results ≈ 8 h after release. Then the owner checkpoint (BLOCKED.md with
one table and ranked next-round candidates). Nothing trains before a REQUEST. 18.4 of 40 GPU-h used; 20 of 30 cells.

**Settled**
- provisional: Arm Q seed 42, gate 2 FAIL — job 196240, closed (COMPLETED 0:0, 2:01:12, homer-010): question as slots
  (QC=1, rate 8) vs control ft_P_s42 plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210, p < .001; infovqa −7.8, mpdocvqa −4.6, slidevqa −7.6); photos .633 vs .686 = −5.3 [−7.7, −2.9];
  text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4], p .04. Known-positive:
  uncompressed .824 vs control = +17.4 [+15.1, +19.7] (bar +10, recovered). Seed floor at cap 512: documents 0.4,
  photos 0.7, text 0.1, mixed 1.8 pt. Eval health: every row judged, 0 unparseable, 0 `exceeds`, 0 Error 802, 0 empty,
  `compress_query` true on the 4 QC files, slots = control + question (documents +0.61%). md5 = arm A and the identity
  check (09ae66f9 / ef3c2b35 / 02bc8748 / a3cc13b2 / 2a1cc007 / 8ca0cd51). Provisional only through 196239's loss miss.
- Same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs control .650 = +0.7 [−1.3, +2.6]
  (112 / 102, p .54); text .743 vs .718 = +2.5 [+0.7, +4.2] (108 / 71, p .007). Finished vs step-100 copy (196289),
  documents: +4.5 [+2.5, +6.5]; finished vs zero-shot (196054): +12.9 [+10.5, +15.1].
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; documents lower bound −9.0 < −4).
- Law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") WRONG; G0 (median 2
  question slots at rate 8, +0.495% slot growth on documents, 195934) and arm A (≥ 10 pt loss: −19.5 / −20.7) held.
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
- provisional (descriptive, D5, decides nothing; cuts made after the result, from 196240's files, 95% bootstrap CI over
  questions, 2,000 resamples, `scripts/qmem/round2_report.py`): documents by question slots 1 (73) −15.1 [−26.0, −6.8] /
  2 (764) −4.3 [−7.6, −1.2] / 3 (432) −8.1 [−12.5, −3.5] / 4+ (231) −9.1 [−15.2, −3.5]; text by source (250 each)
  DROP −16.4 [−22.8, −10.0], TextbookQA −12.8 [−18.0, −7.6], DuoRC −5.6 [−12.0, +0.8], BioASQ −4.0 [−7.6, −0.4],
  RelationExtraction −2.0 [−6.4, +2.8], RACE +0.4 [−5.2, +6.4]. Table in `docs/question_compression.md` Round 2.
- Round 2 first chain — jobs 196361 / 196362 / 196363, closed, no result: the smoke FAILED exit 4 after 10 s
  (homer-010): `scripts/qmem/round2_build.py:95` `TypeError: 'pyarrow.lib.ChunkedArray' object is not callable` (a local
  `col` hid the `col()` helper; the code review of 17:02 had flagged it CRITICAL); build and read never ran.

**Open, and running**
- Round 2 probes, chain of three cells (`scripts/qmem/round2.sbatch`), held (`--after-commit`) until the tick commits
  this wake's fix: smoke 196394 → build 196395 (afterok) → read 196396 (afterok). Nothing ran yet.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196394 | D_smoke | PENDING (held for commit) | 12 rows per set; D4 6 rows; 3 tiny judge reads | ≈ 20 min after release | every path once; exit ≠ 0 on any failure stops the chain |
| 196395 | D_build | PENDING (afterok 196394) | 1,500 documents + 1,500 text questions | ≈ 2.3 h | writes `eval_data/qmem_{swapq,reconq8,reconq32}_{docs,text}`, `expQ/qmem/round2/` (readbacks, D3, swap permutation, gold positions) |
| 196396 | D_read | PENDING (afterok 196395) | 1,500 per set; 9 judge reads + D4 | ≈ 4 h | D4, D1, D2, step-400; ends with `round2_report.py` → `expQ/qmem/round2/round2_report.json` |

Launch flags (all three, same as the first chain): `--exp qmem --env MNT=512 --env PX=1003520 -p gpu-be -x
'homer-[005-009],homer-[011-014],homer-017,homer-019' --after-commit`; `--time` 1:00 / 7:00 / 12:00 = estimate × 3
(smoke ≈ 20 min; build 7,200 readbacks × 1.1 s from probe R 196095 = 2.3 h; read 5 documents sets × 28 min + 4 text ×
17 min + D4 25 min from 196240 = 3.9 h); `--mem` 24G / 24G / 16G (MaxRSS 6.3 G on 196095 / 196240, × 1.5 plus the
dataset writes). Shared-file md5s as gate 2 (eval_mm_4b 09ae66f9, eval_mm_docqa ef3c2b35, judge 02bc8748, paired
a3cc13b2, model 2a1cc007, mm_collator 8ca0cd51); the new chain's log prints the patched `round2_build.py` md5.

## Adopted jobs
(none — longread's 196320 / 196321 / 196322, the firstshot / dedup / codefix jobs 196335 / 196357 / 196358 / 196365 /
196366 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL (provisional via the training loss miss), seed 43 never trained | — |
| Round 2 (D1-D5 + step-400 + graded D2 + D3 beside the control) | queued (196394 → 196395 → 196396) | when 196396 ends: verdicts per cell, `round2_report.py`, the checkpoint table in `docs/question_compression.md`, then BLOCKED.md (owner picks ONE next-round change; candidates i-vi of the law, ranked by what D1-D4 say). If the smoke fails again: diagnose; a second patch on the same symptom is not allowed (BLOCKED.md) |
| Q2 (second question rate) | behind the owner checkpoint after Round 2, outside the budget | only if D2 says information is lost at compression |

## How to read Round 2 (law CAMPAIGN.md "Round 2" first; the added checks come from known_issues rows and are read IN ADDITION, never instead)
- D1, law known positive: the control drops ≥ 20 pt on swapped documents questions. Implementation: the swap is WITHIN
  a source; a row receives the question of another row of the same source that shares no page (md5 of image bytes /
  non-empty document text) and has different question text; fixed derangement, `random.Random(0)`, permutation in
  `expQ/qmem/round2/swap_perm.json`. The judge sees the swapped question with the original answers.
- D2, law known positive: the control on the TRUE question = its recorded file (.650 documents, n 1,500). Added
  (known_issues 2026-12-11): the rate-32 rebuilt question must drop the control (CI below 0), else "rebuilt ≈ control"
  is a reading an insensitive control gives for free. Rows also split exact copy vs altered (descriptive).
- D3, law known positive: the START model's readback at rate 8 reproduces probe R's documents word recall .988 (n 100,
  same rows i × 1,500 // 100) in the same job (`d3_start_docs_wrec`). Added: arm Q's readback is compared with the
  CONTROL finetune's, and a model whose plain "repeat the question" misses 95% has a D3 number that decides nothing.
- D4, law known positive: the control's pick@1 ≥ .40 (chance 25% with 4 pages + 15 pt). Also reported: pick@1 minus
  per-row chance (|gold| / pages), which is stricter on multi-gold rows.
- The learning curve (step 100 / 400 / final, documents) sits beside the probes so a task change is not credited
  with what more of the same training would give.

## Health evidence and edits this wake
- Diagnosis of 196361: state FAILED, exit 4:0, 10 s, log ends `round2_build.py line 95 … TypeError: 'pyarrow.lib.
  ChunkedArray' object is not callable` → our own bug (no web search needed: the traceback names the shadowed
  variable). Patch `scripts/qmem/round2_build.py` — `page_keys`: the local `col = split.data.column("doc_images")`
  renamed `imgs` (2 lines; Patchable, freely patchable path, 1 patch for this symptom). Checks on the login node,
  stdlib only: `py_compile` of the three round2 scripts passes; an AST scan finds no other local name hiding a
  module-level function or import in them. Both sets carry `doc_images` (checked in `dataset_info.json`); every helper
  `attn_probe.py` calls exists in `scripts/eval_mm_docqa.py` / `pisco/` (`_reset_rope_deltas`, `_build_chat_prompt`,
  `compress_sliced`, `example_chunks`, `query_chunks`, `mem_token_id`); its attention hook copies
  `eval_mm_docqa.mem_attention`. The smoke cell is the real test.
- 196362 / 196363 killed with `expmon kill` (DependencyNeverSatisfied; could never run), all three verdicts `closed`;
  the crashed smoke dir renamed `expQ/qmem/VOID_round2_smoke_196361`.
- Verifier findings of 17:02 addressed: the D5 text-by-source and text-by-slots differences now carry their CIs (here
  and in `docs/question_compression.md`); the known positives of D2 / D3 / D4 are now stated as the law writes them,
  the stricter checks listed as additions; the TL;DR "no" and the gate-2 bullet are prefixed provisional.
- `docs/question_compression.md`: Round 2 job ids → 196394 / 196395 / 196396, first chain noted, known-positive column
  aligned with the law, D5 text CIs added. CAMPAIGN.md not edited. known_issues: +1 row (crashed smoke, dead chain).
- Gripes: regression of b12e7cba (check prints `PENDING OK` on a DependencyNeverSatisfied child); +1 a8c573b8 (dead
  children count as cells); +1 7a147030 ("no n" warning on crash verdicts).
- GPU-h used: 18.4 of 40 (the crashed smoke used 10 s). Cells: 20 of 30.

## Blockers / needs the owner
- None now. The owner checkpoint comes after Round 2 (BLOCKED.md then).
