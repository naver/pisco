# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 20:32 (the twenty-seventh; woken by GATE, which the tick touched when it put back the owner's
REQUEST of 20:10 that the 20:03 wake had removed unread).
Previous: 2026-12-15 20:03 (owner REQUEST 19:59 executed: arm QR written into the law and its build + finetune queued).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — where this leaves the question
**provisional: NO at question compression rates 8 and 2 after one finetune epoch (seed 42 each).** Rate 2 (median 8
question slots on documents): documents .609 vs control .650 = −4.1 pt [−6.4, −2.1], n 1,500 paired, job 198805 →
arm Q2 CLOSED on seed 42 (law: lower bound below −4), seed 43 not trained.
**The owner chose one more round (REQUEST 2026-12-15 19:59, option B):** arm QR = the rate-2 finetune where the target
is "Question: <q>\nAnswer: <label>" (the model writes the question back, then answers). Law: arm row + gate 4 written
before the cells. Queued (not running yet): data build 199391 → finetune 199392 (afterok). Reads = cell 30, after the
finetune ends.
**Owner's answers on the unpaired rows:** REQUEST 20:02 (auto-accepted, answer A): gate 3's photos / text / mixed rows,
the rate 2 − rate 8 rows, the question-plain text row and the zero-shot rate-2 photos / text rows stay "not paired"
across merge 9ac6bf7. REQUEST 20:10 (the owner's words: "not paired, plus the control read"): **executed this wake** —
the arm QR reads job now also reads the control fresh on photos / text / mixed (same code, job and node), so gate 4's
guards pair. No new cell: it runs inside cell 30.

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

**Open, and queued**
- Arm QR (restate-then-answer, question rate 2, seed 42): data build 199391 (CPU cell, PENDING for Resources, SLURM's
  estimated start 2026-12-16 02:26) → finetune 199392 (PENDING, afterok 199391, ≈ 12.5 h once it starts) → reads
  (cell 30, not launched; now includes the fresh control read). Gate 4 reads when the reads end, ≈ 1 day from now.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 199391 | QR data build (cell 28) | PENDING (Resources; est. start 2026-12-16 02:26) | 28,000 rows checked | ≈ 1 h after start | `scripts/qmem/restate_build.sbatch`; exit 0 = PASS releases the finetune; exit 3 = a check failed (copy, prompt > 1,024 tokens, label not restated), 4 = strip selftest. Pre-authorised: if still PENDING for Resources > 6 h (after ≈ 02:20), lower `--mem` / time only downward |
| 199392 | QR finetune s42 (cell 29) | PENDING (Dependency on 199391) | 0 of 28,000 | ≈ 12.5 h after start (Q2 took 11:56:37) | `scripts/qmem/ft_qr.sbatch 42`, `-p gpu -C gpu_a100 --mem 48G -t 16:00:00`; kills itself on config / resolved keys / first label; copies checkpoint-100 to `expQ/qmem/ft_qr_s42_step100/` |

## Adopted jobs
(none — 199247 / 199248 are campaign firstshot's finetunes, 199323-199325 campaign lowrate's evals, 195708 the
daemon, 198427 project Reranking; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×3, A, R, gate 1, step-100 previews ×2, Q (rate 8), Round 2, Q2 (rate 2), A2 | closed | — |
| QR (restate, gate 4) | build + finetune queued | when 199392 ends: health (437 / 437, 0 NaN, last-10 ≤ .480, step-100 snapshot present), apply any CODEREVIEW.md finding on `eval_qr.sbatch` / `restate_read.py`, then launch cell 30: `expmon launch --exp qmem --stage QR_read --parent 199392 --env MNT=512 --env PX=1003520 --env QCR=2 -p gpu-be -x 'homer-[005-009]' --mem 16G -t 11:30:00 scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model`. `--time` = measured (Q2's six reads 2:04:29, job 198805 + step-100 preview 30:20, job 198804 + control photos 19:29 / text 16:47 / mixed 13:50 from 198805's file times ≈ 3:25) × 1.1 for the restated outputs × 3. If 199391 fails: diagnose; any relaunch is a BLOCKED.md question first (cell cap) |

## Health evidence and edits this wake
- Owner REQUEST 20:10 executed ("not paired, plus the control read"): it had arrived while the 20:03 wake ran and that
  wake deleted REQUEST without reading it; the tick put it back. New known_issues row (re-read REQUEST before deleting
  it); gripe filed (gap: a REQUEST block appended mid-wake is lost by a plain delete).
- `scripts/qmem/eval_qr.sbatch` (3c8da989 → 03bc2649; `bash -n` OK): reads 5-7 = the control `ft_P_s42` through the
  new symlink `expQ/qmem/ctl_qr_P_s42/model` (→ `expQ/rebuild/ft_P_s42/model`; `config.json` resolves), question plain,
  photos TOPK 4 / text CML 4096 / mixed TOPK 8 CML 2048 = the env of the recorded control files and of identity cell
  199242; plain `eval_mm_4b.sh` chain with the judge in one call, no strip. Order: the arm's four gate reads, then the
  three control reads, then the question-plain reads and the step-100 preview. The launcher refuses to start without
  the symlink. 10 reads + the 20-row smoke.
- `scripts/qmem/restate_read.py` (6f91744a → 27d44123): health of the fresh control (n judged, 0 unparseable, question
  plain, `<MEM>` count = recorded control row for row); a guard pairs with the fresh read only when that health passes,
  else falls back to "not paired"; paired guards with a lower bound below −3 pt turn a documents PASS / PROMISING into
  `GUARD_FAIL`; beside: identical predictions vs the recorded control, fresh − recorded, Q2 − fresh. Tested (stdlib, on
  copies in `/tmp/qrtest_qmem`, a copy of the recorded control standing in for the fresh read): reproduces gate 3
  exactly (documents −4.1 [−6.4, −2.1], 102 / 164; photos −4.1, text −4.7, mixed −2.2 now `paired`); fresh − recorded
  0.0 with 1,500 / 1,500 / 500 identical; health PASS 10 / 10. Fresh control missing → guards `_notpaired`,
  `health=FAIL(0 bad, 3 missing)`. Documents tied to the control → `gate4=GUARD_FAIL guard_break=photos,text,mixed`.
- Law (CAMPAIGN.md), all written before the cells: arm QR row (reads include the fresh control read; budget ≈ 15 → ≈ 16);
  the owner's one exception to "this campaign never launches a control"; identity paragraph and gate-3 outcome cite
  REQUEST 20:10; gate 4: the guards pair on the fresh read, gate 2's guard bar then applies, GUARD FAIL defined (one
  owner question), seed 43 would need its own fresh seed-43 control read; budget line.
- Deliverable `docs/question_compression.md`: gate-4 bar and the photos / text / mixed rows (running).
- Code md5s for QR training = 198503's (`train.py` 6edaec6d, `mm_collator.py` 5a8bb256, `model.py` 2a1cc007,
  `ft_mm_4b.sh` 2b2a9f00); eval side `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py`
  02bc8748, `paired_judge.py` b1b5135d (= Q2's reads 198805); `restate_strip.py` a3307f36. `pisco/` clean.
- ALERT (verifier 19:02, one unsupported claim) was fixed by the 19:32 wake; the 20:03 verifier found 0 unsupported.
  ALERT and the empty GATE (the tick's wake signal) are left in place: deleting GATE was refused at 20:03.
- GPU-h: rounds 1-2 ≈ 25.5 of the 40. Q2 16.7 (incl. identity3). QR planned ≈ 16 (build 0 GPU, finetune ≈ 12.5,
  reads ≈ 2.5, fresh control ≈ 0.9). Cells 29 of 30 (cell 30 = QR reads, which now holds the control read).

## Blockers / needs the owner
- None open. NEXT: wake-when job:199392 max 24h (build est. start 02:26 + ≈ 1 h + finetune ≈ 12.5 h ≈ 16:00 tomorrow; a failed build wakes the campaign as a new failure). Noted for the owner: CAMP_MAX_CELLS is still 30 (the recommendation asked 36); this round fits exactly,
  with no room for a relaunch.
