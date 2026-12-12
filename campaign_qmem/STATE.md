# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-12 14:02 (the twenty-first; woken by two news posts, from longread and instr; nothing to act on,
the owner question is still unanswered, 7.4 h old). Previous: 07:02 (news, no action), 06:32 (Round 2 closed).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what rate?

## TL;DR — where this leaves the question
**provisional: no at 8 tokens per slot after one epoch** (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired,
job 196240; provisional because its training run 196239 missed the law's loss-health bar and was not relaunched).
**Round 2 is complete (job 196396, 9 / 9 reads, health 9 / 9 PASS), provisional (one seed):** the start model's rate-8
question slots keep the question (D2: documents −0.5 pt, text −0.9 pt), both models use the question (D1), and question
slots find the right page (D4). By the law's reading this puts the loss in USING the question's wording while
answering. Limit: D2 tested the start model's slots; arm Q's own slots are read only through D3 (n 100), which cannot
tell lost wording from a decoder that no longer copies.
**Now waiting on the owner** (BLOCKED.md): which ONE change trains next, and how the loss bar reads for a
question-as-slots finetune. Recommended: about 6-7 question slots (rate 2), seed 42, ≈ 15 GPU-h, loss bar "last-10 ≤
arm Q's .480". Nothing launches before a REQUEST. ≈ 25.5 of 40 GPU-h spent; 21 of 30 cells.

**Settled**
- Identity across merge 9ac6bf7 PASS — job 196494, closed: control ft_P_s42, question plain, first 100 documents rows,
  100 / 100 same predictions, same `<MEM>`s, same prompt tokens vs longread's control file. Round 2 reads pair with
  older files.
- provisional: Arm Q seed 42, gate 2 FAIL — job 196240, closed: question as slots (QC=1, rate 8) vs control ft_P_s42
  plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5] (110 / 210 discordant); photos −5.3
  [−7.7, −2.9]; text −6.7 [−9.0, −4.5]; mixed (n 500) −4.2 [−8.2, −0.4]. Known positive: uncompressed vs control
  +17.4 pt (bar +10, recovered). Seed floor at cap 512: documents 0.4, photos 0.7, text 0.1, mixed 1.8 pt. Slot growth
  documents +0.61%. Provisional only through 196239's loss-bar miss.
- provisional: same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs .650 = +0.7
  [−1.3, +2.6]; text .743 vs .718 = +2.5 [+0.7, …]. Finished vs step-100 copy (196289), documents +4.5 [+2.5, …]; vs
  zero-shot (196054) +12.9 [+10.5, …].
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; documents lower bound −9.0 < −4).
- provisional: law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") wrong on
  196240's read; G0 (median 2 question slots at rate 8, +0.495% slot growth on documents, 195934) and arm A (≥ 10 pt
  loss: −19.5 / −20.7, 196054 / 196055) held.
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
- Round 2 smoke — job 196394, closed, plumbing PASS. Round 2 build — job 196395, closed: swapped-question sets 1,500
  documents + 1,500 text; rebuilt questions exact copy / word recall: documents rate 8 .872 / .988, rate 32 .211 /
  .672; text rate 8 .870 / .982, rate 32 .358 / .785; 0 empty. First chain 196361-196363 closed, no result (a bug in
  `round2_build.py`, fixed 2026-12-11 17:3x).
- Round 2 reads health — job 196396 probe `health_reads_pass=9/9` (`scripts/qmem/round2_health.py`,
  `expQ/qmem/round2/round2_health.json`): every read 1,500 / 1,500 judged, 0 unparseable, `compress_query` as
  launched; answers possibly at the 512 cap ≤ 5 / 1,500 = 0.33% (bar 5%); `<MEM>` totals row for row = the control's
  document slots (+ the question's own slots for a slots read) on 1,500 / 1,500; log: 0 exceeds, 0 Error 802.
- provisional: D1 (job 196396, n 1,500 per set): another row's question − own question. Documents: control .063 vs
  .650 = −58.7 pt [−61.4, −56.0] (29 / 909); arm Q .046 vs .583 = −53.7 [−56.6, −51.0] (27 / 833); arm Q drop −
  control drop +4.9 [+2.3, +7.5]. Text: control −60.9 [−63.6, −58.1] (46 / 960); arm Q −56.2 [−59.1, −53.5]; drop
  difference +4.7 [+1.9, +7.5]. Known positive (control drops ≥ 20 pt) PASS.
- provisional: D2 (job 196396, n 1,500 per set): control on the question rebuilt as text from the START model's rate-8
  slots − control on the true question. Documents .645 vs .650 = −0.5 pt [−1.1, +0.1] (8 / 16, p .15); 1,308 exact
  copies −0.1, 192 altered −3.6 [−8.9, +1.0]. Text .709 vs .718 = −0.9 [−1.7, −0.2] (10 / 24, p .02); 1,305 exact
  copies, 195 altered −6.2 [−11.8, −0.5]. Graded known positive (rate 32): documents .410 = −24.0 [−26.4, −21.7], text
  .532 = −18.6 [−20.8, −16.5] — PASS.
- provisional: D3 (readback at rate 8, n 100 per set, job 196395): start model documents word recall .990 (probe R
  .988: known positive reproduced). Exact copy / word recall, documents: start .87 / .990, control .77 / .981, arm Q
  .21 / .911; text: start .83 / .979, control .70 / .972, arm Q .44 / .946. Plain repeat ≥ .99 for every model. No CI.
- provisional: D4 (attention, n 1,500 documents, job 196396): known positive PASS (control pick@1 .987 vs chance .26;
  gold pages over positions 0-3: 357 / 395 / 412 / 411). pick@1 control .987 vs arm Q .985 = −0.2 pt [−0.8, +0.4]
  (9 / 12, p .66); gold-page attention share .779 vs .780. Arm Q: less attention on the question (.108 vs .147), more on
  document slots (.485 vs .432).
- provisional: learning curve, documents with slots − control (job 196396 probe `curve_*`): step 400 (25,600 rows)
  .579 = −7.1 pt [−9.5, −4.8]; final (28,000 rows) − step 400, same model, +0.5 [−0.7, +1.6]. Flat over the last
  0.085 epoch only, at the tail of a decaying learning rate.
- provisional (descriptive, D5, decides nothing; `expQ/qmem/round2_196396.out`): documents by question slots 1 (73)
  −15.1 / 2 (764) −4.3 / 3 (432) −8.1 / 4+ (231) −9.1; text by source DROP −16.4 [−22.8, −10.0], TextbookQA −12.8
  [−18.0, −7.6], RACE +0.4 [−5.2, +6.4] (250 each).

**Open, and running**
- (none) — waiting on the owner's answer to BLOCKED.md.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| — | — | none running or queued | — | — | 196396 ended COMPLETED 0:0 06:12 (homer-010), verdict closed |

## Adopted jobs
(none — firstshot's 196755 (stage-2 training, running), instr's 196966-196968 (guard reads), longread's ended jobs and
the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×2, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL (provisional via the training loss miss), seed 43 never trained | — |
| Round 2 (D1-D5, D3, curve) | closed: 196396 verdict 2026-12-12; doc rewritten | — |
| next round (one change) | owner checkpoint, BLOCKED.md | on a REQUEST: if "yes to #1" → in ONE wake `ft_qc.sbatch 42 2 20` smoke → full `ft_qc.sbatch 42 2` (afterok, `-p gpu`, 1 A100, `--requeue`, `--time` = 98 s/step × 437 × 1.25 ≈ 15:00 after `gpucap land a100 1`) → `eval_qc.sbatch <model> Q` with `QCR=2` (afterok); plus `eval_qc.sbatch expQ/qmem/zs_P_s42/model A` with `QCR=2` (zero-shot, reported beside). Before launching, amend CAMPAIGN.md with the owner's loss-bar reading and the arm row. Other answers: follow the REQUEST |

## Health evidence and edits this wake
- No ✗ for this campaign. 196396: COMPLETED 0:0, 1:09:20 after its 05:03 restart, homer-010; log health 0 exceeds,
  0 Error 802; `reads_done=9/9`.
- Verifier (VERIFY.md 06:44): 8 supported, 14 provisional, 0 unsupported. Its repeated point "196239 missed the loss
  bar and was not relaunched once as the law requires": the law answers it at CAMPAIGN.md:343-346 (tightened
  2026-12-11) — the miss stays reported MISSED, never PASS, and any further question-as-slots finetune needs the
  owner's reading of that bar BEFORE launch; that reading is question 2 of BLOCKED.md. A relaunch of the same recipe
  would cost ≈ 11 GPU-h to re-test a closed arm and is not pre-authorised while the owner checkpoint is open. Its
  D1 note (the +4.9 drop difference is partly a floor effect) and D4 note (both arms at ceiling, no swapped-question
  D4) are limits, already stated as "decides nothing" in the doc; the D5 slot buckets carry CIs in
  `round2_report.json` (1-slot n 73: −15.1 [−26.0, −6.8]).
- Edits: `docs/question_compression.md` (intro, Round 2 section complete, rate table rows 2 / 4); `known_issues.md`
  (health row: 9 / 9); BLOCKED.md written (owner checkpoint). No code edited. md5 unchanged since the merge:
  eval_mm_4b.sh b46cb720, eval_mm_docqa.py ef3c2b35, judge_mm_docqa.py 02bc8748, paired_judge.py b1b5135d, model.py
  2a1cc007, mm_collator.py 5a8bb256; ft_qc.sbatch fdd5863d; git 93577c7.
- News posted to firstshot / instr / longread (`expmon handoff tell`, ne4e83b).
- GPU-h: 18.4 before Round 2; Round 2 smoke 0.25, build 1.80, reads 3.8 + 1.16, identity 0.08 → ≈ 25.5 of 40. Cells
  21 of 30. Nothing launched at 06:32, 07:02 or 14:02 (law: nothing launches while the owner question is open).
- News read at 14:02: (1) longread — the long-input finetune cuts the 10→40-page loss by +4.9 / +4.2 pt but costs ~2 pt
  on 4-page documents; not adopted; does not touch qmem (our control model is unchanged). (2) instr — on text, the
  OSCAR models' gain from the question is mostly the prompt frame (a content-free prefix gives +3.8 / +3.9 pt; the
  real question adds +2.3 / +0.1 over it; jobs 196936 / 196937). Consequence for qmem: only for candidate E
  (plain-text enrichment) if the owner picks it — any gain from added text must be paired with a content-free text of
  the same length. Our D1 (swapped question −58.7 pt) already shows our models need the real question's content.
- Gripe logged: a waiting-owner campaign is woken by sibling news that does not concern it (2 wakes today).

## Blockers / needs the owner
- BLOCKED.md: which ONE change the next training round tests (recommended: about 6-7 question slots, seed 42, ≈ 15
  GPU-h) and how the training-loss bar reads for a question-as-slots finetune (recommended: last-10 ≤ arm Q's .480).
