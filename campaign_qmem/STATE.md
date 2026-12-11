# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 15:32 (the eleventh; woken by a news post from campaign longread, nothing for this campaign to
launch). Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still
compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**No, at 8 tokens per slot.** After one finetune epoch with the question as slots, seed 42 loses 6.7 pt on documents
(95% CI −9.0 to −4.5, n 1,500 paired) against the same recipe with the question in plain text, and loses on every
guard (photos −5.3, text −6.7, mixed −4.2). The lower bound is under −4 pt, so by the law the trained arm closes on
seed 42 alone and seed 43 is never trained. The same trained model given the question back in plain text ties the
control (documents +0.7). One training-health bar missed (loss .480 vs the control's .392, the arm's own effect, not
relaunched), so the gate's training-health part is provisional. Waiting on the owner (BLOCKED.md): try a finer
question rate (4 tokens per slot, outside the budget) or close here; recommendation: close (0 GPU-h).
18.4 of 40 GPU-h used, 14 of 30 cells.

**Settled**
- Arm Q seed 42, gate 2 FAIL — job 196240, closed (COMPLETED 0:0, 2:01:12, homer-010): question as slots (QC=1,
  rate 8) vs control ft_P_s42 plain, n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210, p < .001; infovqa −7.8, mpdocvqa −4.6, slidevqa −7.6); photos .633 vs .686 = −5.3 [−7.7, −2.9];
  text .651 vs .718 = −6.7 [−9.0, −4.5]; mixed (n 500) .622 vs .664 = −4.2 [−8.2, −0.4], p .04. Known-positive:
  uncompressed .824 vs control = +17.4 [+15.1, +19.7] (bar +10, recovered). Seed floor at cap 512: documents 0.4,
  photos 0.7, text 0.1, mixed 1.8 pt. Eval health: every row judged, 0 unparseable, 0 `exceeds` and 0 Error 802 in
  the log, 0 empty, `compress_query` true on the 4 QC files, slots = control + question (documents +0.61%, photos
  +5.64%, text +3.83%, mixed +0.40%); md5 = arm A and the identity check (09ae66f9 / ef3c2b35 / 02bc8748 / a3cc13b2 /
  2a1cc007 / 8ca0cd51).
- Same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs control .650 = +0.7 [−1.3, +2.6]
  (112 / 102, p .54); text .743 vs .718 = +2.5 [+0.7, +4.2] (108 / 71, p .007). Question as slots vs plain on the same
  model: documents −7.3 [−9.4, −5.5]. Finished vs step-100 copy (196289), documents: +4.5 [+2.5, +6.5]; finished vs
  zero-shot (196054): +12.9 [+10.5, +15.1].
- Arm Q seed 43: never trained (law, CAMPAIGN.md "Arm Q mid-run" Outcome; owner REQUEST 2026-12-11 03:32).
- Law prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") WRONG; G0 (median 2
  question slots at rate 8, +0.495% prompt growth, 195934) and arm A (≥ 10 pt loss: −19.5 / −20.7) predictions held.
  Marked in CAMPAIGN.md "The wake owns the science".
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs finished control .650 = −11.2 pt
  [−13.4, −8.9] (80 / 248); vs zero-shot .455 = +8.3 [+5.9, +10.7].
- Arm A zero-shot — jobs 196054 / 196055, closed, n 1,500 per set: documents −19.5 [−21.9, −17.1] / −20.7
  [−23.1, −18.5]; photos −12.4 / −12.5; text −15.5 / −17.0.
- G0 feasibility PASS — job 195934, closed (80 / 80 rows: document slots unchanged, train prompt = eval prompt;
  documents question slots median 4 / 2 / 1 / 1 at rates 4 / 8 / 16 / 32). Identity check PASS — job 195935, closed
  (100 / 100 identical across commit 251acd8). Unit tests 67 / 67 — job 195861, closed. Trials 195933 / 196053
  closed.
- provisional: Arm Q seed 42 training — job 196239, closed (COMPLETED 0:0, 11:59:18, homer-009): 3 of 4 health bars
  PASS (437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config check 4 differences 0 unexpected); the loss bar MISSED:
  last-10 logged loss .480 vs control .392 (+.087); held-out gap to the control at steps 100 / 200 / 300 / 400 / 437 =
  .148 / .099 / .062 / .111 / .085. Not relaunched (same seed and rows repeat it; QC=0 read ties the control, so the
  run is not broken). Verdict corrected this wake (it said PASS before).
- provisional: Probe R prediction ("verbatim at rates 4 and 8, content words drop at 16-32") — shape as predicted,
  not verbatim: job 196095, closed "health" (its plain-text control missed 95% on photos, 65 / 100; not relaunched):
  documents word recall at rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740, exact .92 / .89 / .40 / .31 (n 100).
  Decides nothing.
- provisional: Gate 1 smoke — job 196096, closed: 4 of 5 bars PASS; loss beside control smoke MISSED (.809 / .724
  vs .515 / .519 at steps 10 / 20); the owner released the full run.
- provisional: descriptive cut, decides nothing (made after the result, no CI): documents loss by question slots,
  job 196240 grid: 1 slot (73) −15.1, 2 slots (764) −4.3, 3 slots (432) −8.1.

**Open, and running**
- Nothing running. Arm Q2 (a second question rate) waits on the owner checkpoint (BLOCKED.md).

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| — | — | — | — | — | none in the queue; all 14 cells ended with a verdict |

## Adopted jobs
(none — longread's 196320 / 196321 / 196322 (held) and the daemon 195708 are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity, A, R, gate 1, step-100 preview | closed | — |
| Q (rate 8) | closed: seed 42 FAIL, seed 43 never trained | — |
| Q2 (second question rate) | owner checkpoint, outside the budget | owner answer in BLOCKED.md: A close (recommended, 0 GPU-h) / B rate 4 seed 42 (`scripts/qmem/ft_qc.sbatch 42 4` + `eval_qc.sbatch … Q` with `--env QCR=4`, ≈ 14 GPU-h; needs the owner's word on the training loss bar first, CAMPAIGN.md) / C 100-step rate-4 probe (≈ 3 GPU-h). On A: final report, `expmon campaign report`, retro, `expmon campaign standby` |

## Health evidence and edits this wake
- Verifier (VERIFY.md 2026-12-11 14:32): 8 supported, 5 provisional, 0 unsupported. Fixed: training-health verdict of
  196239 re-recorded as "3 of 4 bars PASS, loss bar MISSED"; probe R taken out of "predictions held" (CAMPAIGN.md);
  the length cut keeps only the grid's three buckets (the 4+ and photos-over-25-words figures were not in the grid,
  dropped); BLOCKED.md evidence labelled solid / provisional / descriptive and option B now names the loss bar.
- Answers at the 512 cap on 196240: bounded by characters (longest 938), not by the tokenizer count the law asks;
  the verifier calls it minor; not re-run (a 938-character answer is far from 512 tokens).
- Edits: `campaign_qmem/CAMPAIGN.md` (probe R marked provisional; tightened: the loss bar stands for a
  question-as-slots finetune, owner decides how it is read before any arm Q2 training), `campaign_qmem/known_issues.md`
  (the loss-above-control row rewritten: report MISSED, never PASS), `campaign_qmem/BLOCKED.md` (evidence labels,
  option B health note; heading, options and recommendation unchanged). No code touched, nothing launched.
- News from longread (arm T seed 42 long-input finetune result): our control files ctl_P_s42 / ctl_P_s42_m2 are
  unchanged, so nothing here changes.
- GPU-h used: 18.4 of 40 (sacct over the 14 cells). Cells: 14 of 30.

## Blockers / needs the owner
- BLOCKED.md: finer question rate (arm Q2) or close the question here.
