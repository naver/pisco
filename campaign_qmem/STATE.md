# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 14:32 (the tenth; woken because the seed-42 reads, job 196240, ended). Question: can the
question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed without it) at
no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**No, at 8 tokens per slot.** After one finetune epoch with the question as slots, seed 42 loses 6.7 pt on documents
(95% CI −9.0 to −4.5, n 1,500 paired) against the same recipe with the question in plain text, and loses on every
guard (photos −5.3, text −6.7, mixed −4.2). The lower bound is under −4 pt, so by the law the trained arm closes on
seed 42 alone and seed 43 is never trained. The same trained model given the question back in plain text ties the
control (documents +0.7). Waiting on the owner (BLOCKED.md): try a finer question rate (4 tokens per slot, outside
the budget) or close here; recommendation: close (0 GPU-h). 18.4 of 40 GPU-h used, 14 of 30 cells.

**Settled**
- Arm Q seed 42, gate 2 FAIL — job 196240, closed (COMPLETED 0:0, 2:01:12, homer-010): question as slots (QC=1,
  rate 8) vs control ft_P_s42 plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210, p < .001; infovqa −7.8, mpdocvqa −4.6, slidevqa −7.6); photos .633 vs .686 = −5.3 [−7.7, −2.9];
  text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4], p .04. Known-positive:
  uncompressed .824 vs control = +17.4 [+15.1, +19.7] (bar +10, recovered). Seed floor at cap 512: documents 0.4,
  photos 0.7, text 0.1, mixed 1.8 pt. Health: every row judged, 0 unparseable, 0 `exceeds` and 0 Error 802 in the
  log, 0 empty, longest answer 938 characters (none near 512 tokens), `compress_query` true on the 4 QC files, slots =
  control + question (documents +0.61%, photos +5.64%, text +3.83%, mixed +0.40%); md5 = arm A and the identity
  check (09ae66f9 / ef3c2b35 / 02bc8748 / a3cc13b2 / 2a1cc007 / 8ca0cd51).
- Same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs control .650 = +0.7 [−1.3, +2.6]
  (112 / 102, p .54); text .743 vs .718 = +2.5 [+0.7, +4.2] (108 / 71, p .007). Question as slots vs plain on the same
  model: documents −7.3 [−9.4, −5.5]. Finished vs step-100 copy (196289), documents: +4.5 [+2.5, +6.5]; finished vs
  zero-shot (196054): +12.9 [+10.5, +15.1].
- Arm Q seed 42, training health PASS — job 196239, closed (COMPLETED 0:0, 11:59:18, homer-009): 437 / 437 steps =
  28,000 rows = 1 epoch, 0 NaN, config check 4 differences 0 unexpected; last-10 logged loss .480 vs control .392;
  held-out loss gap to the control at steps 100 / 200 / 300 / 400 / 437 = .148 / .099 / .062 / .111 / .085 (the
  mid-run narrowing did not hold).
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; owner REQUEST 2026-12-11 03:32).
- Law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") WRONG; marked in
  CAMPAIGN.md "The wake owns the science". G0, arm A and probe R predictions held.
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs finished control .650 = −11.2 pt
  [−13.4, −8.9] (80 / 248); vs zero-shot .455 = +8.3 [+5.9, +10.7].
- Arm A zero-shot — jobs 196054 / 196055, closed, n 1,500 per set: documents −19.5 [−21.9, −17.1] / −20.7
  [−23.1, −18.5]; photos −12.4 / −12.5; text −15.5 / −17.0.
- G0 feasibility PASS — job 195934, closed (80 / 80 rows: document slots unchanged, train prompt = eval prompt;
  documents question slots median 4 / 2 / 1 / 1 at rates 4 / 8 / 16 / 32). Identity check PASS — job 195935, closed
  (100 / 100 identical across commit 251acd8). Unit tests 67 / 67 — job 195861, closed. Trials 195933 / 196053
  closed.
- provisional: Probe R readback — job 196095, closed "health" (its plain-text control missed 95% on photos, 65 / 100;
  not relaunched): documents word recall at rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740, exact .92 / .89 /
  .40 / .31 (n 100). Decides nothing.
- provisional: Gate 1 smoke — job 196096, closed: 4 of 5 bars PASS; loss beside control smoke MISSED (.809 / .724
  vs .515 / .519 at steps 10 / 20); the owner released the full run.
- Descriptive, decides nothing (a new cut with no known-positive): documents loss by question slots: 1 slot (73)
  −15.1, 2 slots (764) −4.3, 3 slots (432) −8.1, 4+ (231) −8.9; photos questions over 25 words (301) −15.0.

**Open, and running**
- Nothing running. Arm Q2 (a second question rate) waits on the owner checkpoint (BLOCKED.md).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| — | — | — | — | — | none in the queue; all 14 cells ended with a verdict |

## Adopted jobs
(none — longread's 196288 and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL, seed 43 never trained | — |
| Q2 (second question rate) | owner checkpoint, outside the budget | owner answer in BLOCKED.md: A close (recommended, 0 GPU-h) / B rate 4 seed 42 (`scripts/qmem/ft_qc.sbatch 42 4` + `eval_qc.sbatch … Q` with `--env QCR=4`, ≈ 14 GPU-h) / C 100-step rate-4 probe (≈ 3 GPU-h). On A: final report, `expmon campaign report`, retro, `expmon campaign standby` |

## Health evidence this wake
- 196239: `=== NaN lines === 0` in `expQ/qmem/ft_qc_196239.out`, 0 Error 802, `[config_check] 4 difference(s), 0
  unexpected -> OK`, resolved `compress_query: true`, 437/437 steps, EXIT 0.
- 196240: 6 sets rc 0, `exceeds: 0`, `Error 802: 0`, `unparseable: 0` per set; result JSONs re-read (n, judge on
  every row, `mems_used` totals vs the control twins, longest prediction in characters).
- Pairs run with `scripts/paired_judge.py` (stdlib) against `expQ/longread/ctl_P_s42/eval/*_mnt512_*` and
  `expQ/qcomp/ctl_P_s42/eval/*slotcheck_docqa_imgtext_500.json`.
- Edits this wake: `docs/question_compression.md` (status, gate-2 tables, rate table, mid-run section),
  `campaign_qmem/CAMPAIGN.md` (prediction marked wrong; gate-2 outcome under "Arm Q mid-run"),
  `campaign_qmem/known_issues.md` (+2 rows), `campaign_qmem/BLOCKED.md` (new). No code touched.
- News posted to longread (nb6e099). Gripe +1 on af99bb93 (no paired-compare step in expmon).
- GPU-h used: 18.4 of 40 (sacct over the 14 cells). Cells: 14 of 30.

## Blockers / needs the owner
- BLOCKED.md: finer question rate (arm Q2) or close the question here.
