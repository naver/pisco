# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-16 11:32 (the thirtieth; woken because job 199517, the arm-QR finetune, left the queue).
Previous: 2026-12-15 22:32 (owner REQUEST 22:28: arm QR data check relaunched, finetune chained on it).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained.
**The owner's last round, arm QR = restate-then-answer at question rate 2 (seed 42), is TRAINED and healthy** (data
check 199516 PASS, finetune 199517 health PASS on every bar). **Its reads job 199780 (cell 32 of 32, the last) started
this wake** on homer-010; gate 4 is read when it ends (≈ 4-5 h of reads, wall cap 11:30).

**Settled**
- QR data check — job 199516, closed: PASS. COMPLETED 0:0 in 6:56 on homer-019. All 28,000 rows through the
  finetune's own collator (question as slots, rate 2): documents 20,000 rows, prompt median 579 / max 697 decoder
  tokens (limit 1,024), 0 over, 0 labels not restated; photos 8,000 rows, median 131 / max 253, 0 over, 0 not restated.
- QR finetune seed 42 — job 199517, closed: training health PASS on every bar. 437 / 437 steps = 28,000 rows = 1 epoch,
  COMPLETED 0:0 in 12:00:17 on homer-019 (no restart), 0 NaN in 43 logged loss points, 0 `Error 802`; config check 6
  differences, 0 unexpected (allow-list + `data.training_dataset` = exactly the two restate sets); resolved collator
  `compress_query: true`, `query_compr_rate: 2`; first collated label `Question: <q>\nAnswer: <label>`. Last-10
  training loss .160 ≤ .480 (owner bar; it includes the restated tokens, so it is printed beside Q2's .437, never
  compared). Held-out loss .179 / .182 / .169 / .167 / .167 at steps 100 / 200 / 300 / 400 / 437. Step-100 snapshot
  present: `expQ/qmem/ft_qr_s42_step100/checkpoint-100`. Model `expQ/qmem/ft_qr_s42/model`.
- Identity re-check across merge 9ac6bf7 — job 199242, closed: 0 / 5 sets at 100 / 100 identical predictions. Control
  with the question plain: photos 76, text 98, mixed 92 of 100; arm Q (rate 8, question slots): documents 85, text 96
  of 100. Same `<MEM>` count and prompt length on 100 / 100 rows of every read. Exit 3 = the launcher's FAIL verdict
  (not a crash); 19:30 on homer-018, 0 exceeds, 0 `Error 802: system`. Consequence (law, owner answer A): those sets
  are "not paired" across the merge. provisional (untested): the cause is rounding between runs on different nodes,
  not the merge. The QR reads job reports fresh − recorded control with identical-prediction counts at n 1,500 /
  1,500 / 500: more evidence, still not an isolated cause.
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
- Arm QR reads — job 199780 (cell 32 of 32), RUNNING on homer-010 since 11:45: 20-row smoke of the whole chain, then
  10 reads (below), then `restate_read.py` (RESULT line, `expQ/qmem/ft_qr_s42/eval/restate_read.json`).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199780 | QR reads (cell 32) | RUNNING, homer-010 | 0 of 10 reads (+ 20-row smoke) | ≈ 4-5 h (Q2's reads job 198805: 6 reads in 2:04:29 = 20.7 min per read; 10 reads + smoke, + restated output tokens) | `scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model`, env `MNT=512 PX=1003520 QCR=2`, `-p gpu-be -x homer-[005-009] --mem 16G -t 11:30:00` (20.7 min × 11 × 3, law: inference wall × 3); `--requeue` in the script, eval_mm_4b.sh markers resume a preempted read |
| 199517 | QR finetune s42 (cell 31) | COMPLETED 0:0, verdict closed (health PASS) | 28,000 / 28,000 | — | model `expQ/qmem/ft_qr_s42/model`, log `expQ/qmem/ft_qr_199517.out` |
| 199516 | QR data check (cell 30) | COMPLETED 0:0, verdict closed (PASS) | 28,000 / 28,000 checked | — | log `expQ/qmem/restate_build_199516.out` |

Reads inside 199780, in order: (1) QR documents, question as slots at rate 2 (decides gate 4); (2) photos, (3) text
CML 4096, (4) mixed TOPK 8 CML 2048, same; (5-7) the CONTROL `ft_P_s42` read fresh, question plain, on photos / text /
mixed through the symlink `expQ/qmem/ctl_qr_P_s42/model` (owner REQUEST 2026-12-15 20:10); (8-9) QR documents / text
with the question plain (QC=0, decides nothing); (10) step-100 preview on documents. Arm reads: generation → 
`restate_strip.py` → `--rescore` → the unchanged judge.

## Adopted jobs
(none — 199776 / 199777 are campaign lowrate's evals, 195708 the daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| QR (restate, gate 4) | trained (health PASS); reads job 199780 running | At 199780's end: state + exit + log together. Health per read (n judged 1,500 / 1,500 / 1,500 / 500, `judge_unparseable` 0, 0 `exceeds` and 0 `Error 802` in the LOG, raw generations ≥ 512 characters ≤ 5%, `restate_strip` present, a QC=1 read carrying EXACTLY Q2's `<MEM>` count per row) and fresh-control health (n, unparseable 0, question plain, `<MEM>` rows equal to the recorded control) from `restate_read.json`. Then gate 4 per CAMPAIGN.md: format check FIRST (documents restated ≥ 90%, else NOT TESTED); then documents QR − control lower bound vs −3 / −4 and each paired guard vs −3. Outcomes: PASS → BLOCKED.md (seed 43 needs cells beyond 32); guard fail or [−4, −3] → one owner question; below −4 → arm QR closed AND the campaign closes (final report, RETRO, `expmon campaign standby`). A failed read (health) is `closed "health"`; any relaunch is beyond the 32 cells → BLOCKED.md first. Mark the prediction (≥ 95% restated, ≥ 85% word for word, documents ≈ −2 with the lower bound near −4, QR − Q2 ≈ +2). Post the gate-4 number to firstshot / lowrate with `expmon handoff tell` before NEXT. |

## Health evidence and edits this wake
- Diagnosed every ✗ in the brief: none for this campaign (0 problems). The ALERT (verifier 2026-12-15 19:02) is stale:
  the 22:32 verify found 15 claims, 0 unsupported; left for the owner.
- CODEREVIEW.md (21:32 wake, `restate_build.py`): 0 findings. `eval_qr.sbatch`'s last change (commit e77f031, the
  20:32 wake: the fresh control read, reads 5-7, and its health block in `restate_read.py`) had no tick code review
  (no `2026-12-15_2032.codereview.log`; the 20:03 review of the earlier version found 0). Read by this wake before
  launch: eval_mm_4b.sh sets `RUN_DIR=$(dirname "$CKPT")` with no realpath (eval_mm_4b.sh:28), so the control's files
  land in `expQ/qmem/ctl_qr_P_s42/eval/`, never in the recorded `expQ/rebuild/ft_P_s42/`; the file names the launcher
  expects match eval_mm_4b.sh's naming (lines 53, 61-64); QC=0 reads unset QC / QCR.
- Code state at launch of 199780: git cffe947, every listed path clean. md5 `eval_qr.sbatch` 03bc2649,
  `restate_strip.py` a3307f36, `restate_read.py` 27d44123, `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35,
  `judge_mm_docqa.py` 02bc8748, `paired_judge.py` b1b5135d, `model.py` 2a1cc007, `mm_collator.py` 5a8bb256 (same as
  arm Q2's reads 198805, so QR − Q2 pairs on the same code).
- Deliverable `docs/question_compression.md`: status line → "trained, reads running (199780)"; gate-4 section gains the
  training-health paragraph. The gate-4 table stays "running" until the reads end.
- known_issues.md: no new symptom.
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Q2 16.7 (incl. identity3). QR: build 0 (CPU), finetune 12.0, reads ≈ 4-5
  planned (≈ 16 budgeted). Cells 32 of 32 used: nothing more may be launched without the owner.
- Brief's SPEED line (the login's usage limit held this loop 7.0 h of the last 24): moving the loop to another login
  is the owner's change; not asked in BLOCKED.md because the campaign has at most two wakes of work left (read gate 4,
  then close or ask), each waiting on a job, so a held wake costs hours of delay, not results.

## Blockers / needs the owner
- None now. Gate 4 reads in ≈ 5 h; any outcome other than "below −4 → close" comes back as one owner question.
