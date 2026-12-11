# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 20:32 (the fourteenth; woken by a law-file change: the owner's chat added a known_issues row after
merging the code-review fixes, commit 9ac6bf7 at 19:53). Question: can the question itself reach the decoder as `<MEM>`
slots (compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what rate?

## TL;DR — where this leaves the question
**provisional: no at 8 tokens per slot after one epoch** (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired,
job 196240; provisional because its training run 196239 missed the law's loss-health bar and was not relaunched). The
owner asked for probes on why (REQUEST 2026-12-11 16:52). Round 2 is half in: the smoke passed, the probe sets are
built, the attention probe D4 is done, the 9 judge reads are running (≈ 23:50 end). First reading, provisional: the
question slots find the answer page as well as the plain question (D4), but arm Q's own question slots copy back far
worse than the control's (D3). The merge of 19:53 changed two shared eval files under the running job, so this wake
launched the one identity cell the known_issues row asks before its reads are paired with older files. Then the owner
checkpoint (BLOCKED.md: one table, ranked next-round candidates). Nothing trains before a REQUEST.
≈ 24.6 of 40 GPU-h by the end of Round 2 (18.4 before it); 21 of 30 cells.

**Settled**
- provisional: Arm Q seed 42, gate 2 FAIL — job 196240, closed: question as slots (QC=1, rate 8) vs control ft_P_s42
  plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5] (110 / 210 discordant); photos .633 vs
  .686 = −5.3 [−7.7, −2.9]; text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4].
  Known positive: uncompressed vs control +17.4 pt (bar +10, recovered). Seed floor at cap 512: documents 0.4, photos
  0.7, text 0.1, mixed 1.8 pt. Slot growth documents +0.61%. Provisional only through 196239's loss-bar miss.
- Same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs .650 = +0.7 [−1.3, +2.6]; text
  .743 vs .718 = +2.5 [+0.7, …]. Finished vs step-100 copy (196289), documents +4.5 [+2.5, …]; vs zero-shot (196054)
  +12.9 [+10.5, …] (upper bounds in the 196239 verdict note).
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; documents lower bound −9.0 < −4).
- Law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") wrong on 196240's read
  (itself provisional, above); G0 (median 2 question slots at rate 8, +0.495% slot growth on documents, 195934) and
  arm A (≥ 10 pt loss: −19.5 / −20.7, 196054 / 196055) held.
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs finished control .650 = −11.2 pt
  [−13.4, −8.9]; vs zero-shot +8.3.
- Arm A zero-shot — jobs 196054 / 196055, closed, n 1,500 per set: documents −19.5 / −20.7; photos −12.4 / −12.5;
  text −15.5 / −17.0.
- G0 feasibility PASS — job 195934. Identity check across 251acd8 PASS — job 195935 (100 / 100). Unit tests 67 / 67 —
  job 195861.
- provisional: Arm Q seed 42 training — job 196239: 3 of 4 health bars PASS (437 / 437 steps = 28,000 rows = 1 epoch,
  0 NaN, 0 unexpected config differences); loss bar MISSED: last-10 .480 vs control .392. Not relaunched.
- provisional: Probe R — job 196095, closed "health" (plain-text control 65 / 100 on photos): documents word recall
  at rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740 (n 100). Decides nothing.
- provisional: Gate 1 smoke — job 196096: 4 of 5 bars PASS; loss beside control smoke MISSED. Plumbing only.
- provisional (descriptive, D5, decides nothing): documents by question slots 1 (73) −15.1 / 2 (764) −4.3 / 3 (432)
  −8.1 / 4+ (231) −9.1 (grid 196240 has the 1-3 cuts; 4+ and the text-by-source cuts with CIs are in
  `docs/question_compression.md` Round 2, from `scripts/qmem/round2_report.py` on 196240's files).
- Round 2 smoke — job 196394, closed, plumbing PASS (COMPLETED 0:0, 15:04, homer-010): every path ran on 12 rows per
  set, 3 smoke reads 12 / 12 judged, `compress_query` as launched, 0 exceeds, 0 Error 802.
- Round 2 build — job 196395, closed (COMPLETED 0:0, 1:47:43, homer-010): swapped-question sets 1,500 documents + 1,500
  text; questions rebuilt as text from the start model's slots, exact copy / word recall: documents rate 8 .872 / .988,
  rate 32 .211 / .672; text rate 8 .870 / .982, rate 32 .358 / .785; 0 empty.
- provisional: D3 (readback at rate 8, n 100 per set, job 196395): known positive reproduced (start model documents
  word recall .990 vs probe R .988). Exact copy / word recall, documents: start .87 / .990, control .77 / .981, arm Q
  .21 / .911; text: start .83 / .979, control .70 / .972, arm Q .44 / .946. Plain repeat ≥ .99 for every model.
  No CI yet (`round2_report.py` at the end of 196396).
- provisional: D4 (attention, n 1,500 documents, job 196396, ran before the merge, both models in one process): known
  positive PASS (control pick@1 .987 vs chance .26; gold pages spread over positions 0-3: 357 / 395 / 412 / 411).
  pick@1 control .987 vs arm Q .985 = −0.2 pt [−0.8, +0.4] (9 / 12, p .66); gold-page attention share .779 vs .780.
  Arm Q puts less attention on the question (.108 vs .147) and more on document slots (.485 vs .432).
- Round 2 first chain — jobs 196361 / 196362 / 196363, closed, no result (a bug in `round2_build.py`, fixed 17:3x).

**Open, and running**
- Round 2 reads — job 196396 (homer-010, started 19:45): D4 done; 9 `eval_mm_4b.sh` reads since 20:20 (D1 arm Q and
  control on swapped documents, D2 control on rate-8 and rate-32 rebuilt documents, arm Q step-400 on documents, then
  the same four on text), then `round2_report.py`. ≈ 3.5 h of reads → ≈ 23:50.
- Identity cell across the merge — job 196494 (homer-018): control ft_P_s42, question plain, first 100 documents rows,
  `JUDGE=0 MNT=512 PX=1003520`, fresh symlink `expQ/qmem/id_merge_P_s42/model` → file
  `expQ/qmem/id_merge_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m_lim100.json`. PASS = 100 / 100
  identical predictions vs `expQ/longread/ctl_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`
  (`python3 scripts/qmem/identity_read.py <new> <control>`, stdlib, login node OK). ≈ 5 min.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196396 | D_read | RUNNING | 1,500 per set; 9 judge reads after D4 | ≈ 23:50 | `--time 12:00`; reads after 19:53 ran the merged files (see Health) |
| 196494 | identity2 | RUNNING | 100 documents rows, no judge | ≈ 20:45 | `--time 0:20`, `--mem 16G`; the 195935 recipe in a fresh dir |

## Adopted jobs
(none — longread's 196320 / 196321 / 196322 / 196490, dedup 196450 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL (provisional via the training loss miss), seed 43 never trained | — |
| Round 2 (D1-D5 + step-400 + graded D2 + D3 beside the control) | smoke and build closed; D4 in; reads running (196396); identity cell running (196494) | when both end: `identity_read.py` on 196494 (FAIL → nothing of 196396's reads pairs with older files: BLOCKED.md); per-read health (1,500 rows judged, 0 unparseable, 0 exceeds in the log, `compress_query` as launched); verdict 196396; checkpoint table in `docs/question_compression.md`; then BLOCKED.md (owner picks ONE next-round change, candidates i-vi of the law, ranked by D1-D4) |
| Q2 (second question rate) | behind the owner checkpoint, outside the budget | only if D2 says information is lost at compression |

## How to read Round 2 (law CAMPAIGN.md "Round 2" first; the added checks come from known_issues rows, read IN ADDITION)
- D1, law known positive: the control drops ≥ 20 pt on swapped documents questions (swap within a source, never a
  shared page, permutation `expQ/qmem/round2/swap_perm.json`).
- D2, law known positive: the control on the TRUE question = its recorded file (.650 documents). Added: the rate-32
  rebuilt question must drop the control (CI below 0). Rows split exact copy vs altered (descriptive).
- D3: done above (known positive reproduced). Arm Q's readback is compared with the control finetune's.
- D4: done above (known positive PASS).
- Learning curve: step 100 / 400 / final, documents, beside the probes.
- Pairing: every 196396 read ran after the merge; the files it pairs with (longread's control 195853 and arm Q's
  196240) ran before. They pair only if 196494 passes (known_issues, merge row).

## Health evidence and edits this wake
- Why the identity cell: the merge 9ac6bf7 (19:53) changed `eval_mm_4b.sh` 09ae66f9 → b46cb720, `pisco/mm_collator.py`
  8ca0cd51 → 5a8bb256, `scripts/paired_judge.py` a3cc13b2 → b1b5135d. 196396's log header prints the OLD md5s (printed
  at 19:45), but its first read began at 20:20, after D4. The diff on the eval path: a judge failure now exits 4 (was
  0), new file-name suffixes for MINPX / CFG (unused here), a prompt-length guard in the finetune collator's batch
  call (the eval builds chunks through `example_chunks` / `query_chunks`, unchanged), `paired_judge.py` checks only
  (`round2_report.py` does not use it). So behaviour-neutral by reading; the cell checks it by measurement.
  md5 now: eval_mm_4b.sh b46cb720, eval_mm_docqa.py ef3c2b35, judge_mm_docqa.py 02bc8748, paired_judge.py b1b5135d,
  model.py 2a1cc007, mm_collator.py 5a8bb256; git 605eb5e.
- ALERT (code review 17:02, CRITICAL `round2_build.py:94` local `col` hid `col()`): fixed in the 17:32 wake; the fix
  is confirmed by the smoke (196394) and the full build (196395: `page_keys` ran on 1,500 documents + 1,500 text rows).
  Code review 17:32 (suggestion: the text set needs a `doc_images` column): it has one, the build swapped 1,500 text rows
  with no KeyError. No code edited this wake.
- `docs/question_compression.md`: Round 2 chain status, the merge / identity note, a "results in so far" table (D4, D3,
  D2 inputs). known_issues: +1 row (a long job's md5 header is stale when a merge lands while it runs).
- Gripes: +1 of 4f3a3b49 (merge changed md5s under a running job), +1 of 5cb246fa ("woken because: law" does not name
  the file). Hand-off tell to longread: D4 / D3 (provisional).
- GPU-h: 18.4 before Round 2; smoke 0.25, build 1.8, reads ≈ 4.2, identity ≈ 0.1 → ≈ 24.6 of 40. Cells 21 of 30.

## Blockers / needs the owner
- None now. The owner checkpoint comes after Round 2's reads (BLOCKED.md then).
