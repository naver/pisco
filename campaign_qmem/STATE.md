# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-12 06:02 (the eighteenth; scheduled; the read job had restarted at 05:03).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what rate?

## TL;DR — where this leaves the question
**provisional: no at 8 tokens per slot after one epoch** (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired,
job 196240; provisional because its training run 196239 missed the law's loss-health bar and was not relaunched).
Round 2 (owner's "why?" probes) has its documents half in, provisional: the start model's rate-8 question slots KEEP the
question (D2 −0.5 pt), both models USE the question (D1), and question slots find the right page (D4). By the law's
reading this puts the loss in READING the slots → a next round changes the training task.
The read job restarted at 05:03 (after its 23:32 preemption): 8 of 9 reads done, the last (control on text questions
rebuilt from rate-32 slots) at 900 / 1,500 at 06:04, ≈ 30 min left with judge and report. Then the
owner checkpoint (BLOCKED.md: one table, ranked next-round candidates, incl. the owner's three additions: about 8
question slots, a reranking read, a plain-text enrichment ceiling). Nothing trains before a REQUEST.
≈ 26 of 40 GPU-h by the end of Round 2 (18.4 before it); 21 of 30 cells.

**Settled**
- Identity across merge 9ac6bf7 PASS — job 196494, closed: control ft_P_s42, question plain, first 100 documents rows,
  100 / 100 same predictions, same `<MEM>`s, same prompt tokens vs longread's control file. Round 2 reads pair with
  older files. Campaign firstshot reproduced the same on all 1,500 documents rows at both seeds (jobs 196714 / 196715,
  judge .6500 / .6460 = the recorded values; their news, not re-derived here).
- provisional: Arm Q seed 42, gate 2 FAIL — job 196240, closed: question as slots (QC=1, rate 8) vs control ft_P_s42
  plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5] (110 / 210 discordant); photos .633 vs
  .686 = −5.3 [−7.7, −2.9]; text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4].
  Known positive: uncompressed vs control +17.4 pt (bar +10, recovered). Seed floor at cap 512: documents 0.4, photos
  0.7, text 0.1, mixed 1.8 pt. Slot growth documents +0.61%. Provisional only through 196239's loss-bar miss.
- provisional: same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs .650 = +0.7
  [−1.3, +2.6]; text .743 vs .718 = +2.5 [+0.7, …]. Finished vs step-100 copy (196289), documents +4.5 [+2.5, …]; vs
  zero-shot (196054) +12.9 [+10.5, …]. Same provisional status as gate 2 (same model).
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; documents lower bound −9.0 < −4).
- provisional: law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") wrong on
  196240's read (itself provisional); G0 (median 2 question slots at rate 8, +0.495% slot growth on documents, 195934)
  and arm A (≥ 10 pt loss: −19.5 / −20.7, 196054 / 196055) held.
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs control .650 = −11.2 pt [−13.4, −8.9].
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
  `docs/question_compression.md`, from `scripts/qmem/round2_report.py` on 196240's files).
- Round 2 smoke — job 196394, closed, plumbing PASS. Round 2 build — job 196395, closed: swapped-question sets 1,500
  documents + 1,500 text; rebuilt questions exact copy / word recall: documents rate 8 .872 / .988, rate 32 .211 /
  .672; text rate 8 .870 / .982, rate 32 .358 / .785; 0 empty.
- provisional: D3 (readback at rate 8, n 100 per set, job 196395): known positive reproduced (start model documents
  word recall .990 vs probe R .988). Exact copy / word recall, documents: start .87 / .990, control .77 / .981, arm Q
  .21 / .911; text: start .83 / .979, control .70 / .972, arm Q .44 / .946. Plain repeat ≥ .99 for every model. No CI.
- provisional: D4 (attention, n 1,500 documents, job 196396): known positive PASS (control pick@1 .987 vs chance .26;
  gold pages over positions 0-3: 357 / 395 / 412 / 411). pick@1 control .987 vs arm Q .985 = −0.2 pt [−0.8, +0.4]
  (9 / 12, p .66); gold-page attention share .779 vs .780. Arm Q: less attention on the question (.108 vs .147), more on
  document slots (.485 vs .432).
- provisional: D1 documents (job 196396 probe `d1_*`, n 1,500): another row's question − own question: control .063 vs
  .650 = −58.7 pt [−61.4, −56.0] (29 / 909); arm Q .046 vs .583 = −53.7 [−56.6, −51.0] (27 / 833); arm Q drop −
  control drop +4.9 [+2.3, +7.5] (mostly because arm Q starts 6.7 pt lower). Known positive (control drops ≥ 20 pt)
  PASS. Text, arm Q: −56.2 [−59.1, −53.5].
- provisional: D2 documents (job 196396 probe `d2_*`, n 1,500): control on the question rebuilt as text from the START
  model's rate-8 slots (the law's design; arm Q's own compressor is read only through D3) .645 vs .650 = −0.5 pt
  [−1.1, +0.1] (8 / 16, p .15); 1,308 exact copies −0.1, 192 altered −3.6 [−8.9, +1.0]. Graded known positive: rate 32
  .410 vs .650 = −24.0 [−26.4, −21.7] — PASS.
- provisional: learning curve, documents with slots − control (job 196396 probe `curve_*`): step 400 (25,600 rows)
  .579 = −7.1 pt [−9.5, −4.8]; final (28,000 rows) − step 400, same model, +0.5 [−0.7, +1.6]. Flat over the last 37
  steps only (2,400 rows, 0.085 epoch) at the tail of a decaying learning rate: it does not show that a longer run
  could not close more.
- Round 2 read health, 6 of 9 reads — job 196396 probe `health_*` (`scripts/qmem/round2_health.py`, this wake): 6 / 6
  PASS: 1,500 / 1,500 judged, 0 unparseable, `compress_query` as launched; answers possibly at the 512 cap ≤ 5 / 1,500
  = 0.33% (predictions ≥ 512 characters, an upper bound; bar 5%); `<MEM>` totals row for row = the control's document
  slots (+ the question's own slots for a slots read, equal to arm Q's own file for that question) on 1,500 / 1,500.
- Round 2 first chain — jobs 196361 / 196362 / 196363, closed, no result (a bug in `round2_build.py`, fixed 17:3x).

**Open, and running**
- Round 2 reads — job 196396: D4 + reads 1-6 done and healthy before the 23:32 preemption; restarted 05:03 on
  homer-010, reads 7 (control, swapped text questions) and 8 (control, text questions rebuilt from rate-8 slots)
  finished rc 0 (health not yet checked); read 9 (rate-32 rebuilt text) at 900 / 1,500 at 06:04, then judge and
  `round2_report.py` ≈ 30 min.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 196396 | D_read | RUNNING since 05:03 (restart after preemption) | read 9 of 9 at 900 / 1,500 | ≈ 06:35 | `--time 12:00`; restart md5s = the post-merge set the 6 reads used |

## Adopted jobs
(none — longread's 196320 / 196321 / 196322 / 196490, firstshot's 196714-196757 and 196755, instr's 196758-196760 and
the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×2, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL (provisional via the training loss miss), seed 43 never trained | — |
| Round 2 (D1-D5 + step-400 + graded D2 + D3) | documents read and healthy; text reads 7-8 done, 9 running in 196396 | when 196396 ends: `python3 -I scripts/qmem/round2_health.py` (all 9 PASS?); `round2_report.py --json expQ/qmem/round2/round2_report.json` (the job runs it); probes + verdict 196396; rewrite the Round 2 table in `docs/question_compression.md`; `expmon handoff tell` to firstshot / instr / longread; then BLOCKED.md = owner checkpoint |
| Q2 (second question rate) | behind the owner checkpoint, outside the budget | listed at the checkpoint (below) |

## The owner checkpoint (BLOCKED.md, after the text reads) — what it must list
One table probe | number | CI | what it says (D1-D5, D3, curve), then the ranked candidates of CAMPAIGN.md Round 2, ONE
per round: training-task changes first (i distillation from the plain-question teacher, ii restate-then-answer rows,
iii question-slot rows in stage 2, iv first words plain), then the owner's three additions (known_issues.md rows 1, 3, 4;
CAMPAIGN.md (vii)-(ix)): **about 8 question slots** (rate 2, `+collator_kwargs.query_compr_rate=2` / `QCR=2`, ≈ 6-7 slots
for a 11.5-token question; Reranking's fixed 8 slots cost −4.3 pt zero-shot and −3.0 trained vs our −20 / −6.7 with ~2
slots; listed beside rate 4, whatever D2 says); **a reranking read** of arm Q in project Reranking's harness (inference;
its scorer must compress the question = a hand-off to /beegfs/scratch/user/hdejean/Reranking, sent only if the owner picks
it); **E. plain-text enrichment ceiling** (inference only, ≈ 2-3 GPU-h, needs new `scripts/qmem/` code: a local LLM writes
one ≤ 128-token expansion per question of the documents and text sets; PRF text = the top page's transcription where one
exists; the control `ft_P_s42` reads question + expansion and question + PRF in plain text vs the plain question, paired,
n 1,500 per set (PRF: its n); the judge must see only the ORIGINAL question; bar ≥ +3 pt with the CI above 0, else the
enrichment direction closes for answering; PRF for retrieval is the Reranking project's, hand-off already filed by the
owner). Any new question-as-slots finetune needs the owner's word on the loss-health bar first (CAMPAIGN.md, tightened
2026-12-11). Each candidate gets its GPU-h (a finetune ≈ 11 h + 2 h reads per seed). Budget left after Round 2 ≈ 14 of 40
GPU-h, 9 of 30 cells.

## Health evidence and edits this wake
- No ✗ for this campaign. 196396 restarted 05:03 (no partition widening needed); reads 7-8 rc 0; probe `reads_done=8/9`.
- Verifier (VERIFY.md 02:08): every claim matched the grid; every provisional stays provisional. Nothing to fix.
- Code review 00:41: 0 findings on `scripts/qmem/round2_health.py`. No code edited this wake.
- md5 now (unchanged since the merge): eval_mm_4b.sh b46cb720, eval_mm_docqa.py ef3c2b35, judge_mm_docqa.py 02bc8748,
  paired_judge.py b1b5135d, model.py 2a1cc007, mm_collator.py 5a8bb256.
- GPU-h: 18.4 before Round 2; smoke 0.25, build 1.8, reads 3.8 before preemption + ≈ 1.6 after restart, identity 0.08
  → ≈ 26 of 40. Cells 21 of 30. Nothing launched this wake.

## Blockers / needs the owner
- None now. The owner checkpoint comes after the three text reads (BLOCKED.md then).
