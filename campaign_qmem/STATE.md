# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-16 18:02 (the thirty-first; woken because the arm-QR reads job 199780 left the queue).
Previous: 2026-12-16 11:32 (arm-QR finetune health PASS, reads job launched).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what question compression rate?

## TL;DR — CAMPAIGN CLOSED (law, gate 4: documents lower bound below −4 pt)
**provisional (one seed per recipe): NO.** After one finetune epoch, no recipe tried reaches "no loss" (documents
95% lower bound above −3 pt vs the plain-question control .650, n 1,500 paired):
rate 8 −6.7 pt [−9.0, −4.5] (196240) → rate 2 −4.1 [−6.4, −2.1] (198805) → rate 2 + restate-then-answer
−3.2 [−5.3, −1.3] (199780). Report `docs/question_compression.md`; RETRO `campaign_qmem/RETRO.md`; stand-by written.

**Settled**
- provisional: Arm QR (restate-then-answer, question rate 2) seed 42, gate 4 FAIL — job 199780, closed: documents
  .618 vs .650 = −3.2 pt [−5.3, −1.3] (89 / 137, p .002), n 1,500, pairs via 196494. Format check PASS: restated
  100.0%, word for word 98.5%. Per source: infovqa −6.6, mpdocvqa −1.6, slidevqa −1.4. Guards paired on the fresh
  control read of the same job: photos −2.1 [−3.9, −0.3], text −2.9 [−4.9, −0.7], mixed (n 500) −2.0 [−5.2, +1.2].
  QR − Q2 (the one change): documents +0.9 [−1.3, +3.1], photos +1.9 [−0.3, +4.1], text +1.8 [−0.7, +4.1], mixed
  +0.2 [−3.2, +3.8]. Known positive uncompressed − control +17.4 [+15.1, +19.7]. Same QR model question plain:
  documents −1.1 [−3.1, +0.7], text −3.4 [−5.3, −1.4]. Step-100 preview documents −4.9 [−7.2, −2.9]. Health 10 / 10
  reads PASS (COMPLETED 0:0 6:22:32 homer-010, 0 exceeds, 0 `Error 802: system`).
- Fresh control read (inside job 199780): `ft_P_s42`, question plain, today's code, homer-010: predictions identical
  to the recorded control files on 1,500 / 1,500 photos, 1,500 / 1,500 text, 500 / 500 mixed (fresh − recorded 0.0).
  So merge 9ac6bf7 does not change the control's reads; identity cell 199242's 76 / 98 / 92 of 100 came from that
  cell (homer-018, 100-row limit), cause inside it untested. Q2's gate-3 guards against this fresh read are the same
  numbers as before: photos −4.1 [−6.1, −1.9], text −4.7 [−6.7, −2.5], mixed −2.2 [−5.6, +1.0].
- QR finetune seed 42 — job 199517, closed: health PASS (437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config 0
  unexpected, last-10 loss .160 ≤ .480). QR data check — job 199516, closed: PASS.
- provisional: Arm Q2 (rate 2) seed 42, gate 3 FAIL — job 198805: documents .609 vs .650 = −4.1 pt [−6.4, −2.1]
  (102 / 164), n 1,500; seed 43 not trained. Same model question plain documents −0.5 [−2.5, +1.5].
- provisional: Arm Q (rate 8) seed 42, gate 2 FAIL — job 196240: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]
  (110 / 210), n 1,500; photos −5.3, text −6.7, mixed −4.2. Seed 43 never trained.
- provisional: Round 2 (job 196396, n 1,500 per set, one seed): D1 both models use the question (documents control
  −58.7, arm Q −53.7); D2 the start model's rate-8 slots keep it (documents −0.5 [−1.1, +0.1]); D4 page picking
  unchanged (pick@1 .987 vs .985).
- Zero-shot (untrained decoder): rate 8 documents −19.5 / −20.7 (196054 / 196055); rate 2 −17.5 (198504).
- G0 PASS (195934), unit tests 67 / 67 (195861), identity across 251acd8 and 9ac6bf7 on documents (195935, 196494:
  100 / 100).

**Open, and running**
- (none) — every arm has a verdict; no job of this campaign is queued or running.

## Owned jobs
| job | arm | state | note |
|---|---|---|---|
| 199780 | QR reads (cell 32 of 32) | COMPLETED 0:0, verdict closed (gate 4 FAIL) | `expQ/qmem/ft_qr_s42/eval/restate_read.json`, log `expQ/qmem/eval_qr_199780.out` |

## Adopted jobs
(none — the jobs in the queue belong to campaign lowrate, project Reranking, other chats and the daemon; never touched)

## Health evidence and edits this wake
- 199780: state COMPLETED, exit 0:0, log ends with the RESULT line and HEALTH block (exceeds 0, `Error 802 system` 0).
  The three fresh control reads generated anew (980 / 715 / 604 s, "wrote" lines), not reused files.
- No ✗ for this campaign in the brief. The ALERT (verifier 2026-12-15_1902) is stale: the 2026-12-16_1132 verify found
  0 unsupported. Left for the owner; +1 on gripe 63e2afb4 (a stale verifier ALERT is not cleared by a later clean pass).
- Edits: `docs/question_compression.md` (final answer table at the top, gate-4 section with its table and marked
  prediction, gate-3 pairing note, rate table); CAMPAIGN.md gate 4 (prediction marked, outcome); known_issues.md
  (identity row rewritten with the full-read evidence). Point `gate-docs-lower-bound` set to −0.053 and closed.
  News posted to firstshot / lowrate (nb6026f). Display refreshed. No code changed this wake.
- GPU-h (SLURM, campaign report): 56.8 over 32 runs. Arm QR: finetune 12.0 + reads 6.4 = 18.4 vs ≈ 16 planned (the
  reads took 6:22 h, not the 4-5 h estimated from Q2's reads: restatements lengthen every generation).

## Blockers / needs the owner
- None. The campaign is closed by its law; the owner runs `expmon campaign disarm` when convenient and pastes
  `campaign_qmem/SYNC.md` into `~/.claude/SYNC.md` if the retro wrote one.
