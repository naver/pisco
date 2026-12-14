# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Campaign closed 2026-12-14 on the owner's answer: no training round.** Round 1 (reading existing models, no
training) found that a fixed instruction does not make a page's slots better. Gate 1 FAILS at both seeds: no
instruction reaches +3 pt on documents over the same model read with no prefix. Its words do no better than a
content-free sentence in the same place (instruction − content-free, documents −0.3 / +0.9, both CIs inside ±3 pt).
On photos it changes nothing (−0.1 / −0.1, CIs inside ±3 pt). On mixed pages it loses nothing (−1.6 / +0.0), but
n 500 cannot rule out a 3-pt effect. On text the question-trained (OSCAR) models gain from the content-free sentence
(+3.8 / +3.9); the instruction gains less (+2.9, and +1.7 with p .06 at seed 43): that is the prompt frame they were
trained with, not the instruction. No guard lost. Nothing is running; nothing is left to launch or decide.
What stays unmeasured: a compressor TRAINED with a fixed instruction (arm T, 26 GPU-h, not run by owner decision).

**Settled** (judge accuracy, cap 512, paired per question with `scripts/paired_judge.py` b1b5135d; every job below
COMPLETED 0:0, 0 unparseable, 0 `exceeds`; instruction answers at the cap 0 except photos 1 and 2 / 1,500)
- Owner decision (REQUEST 2026-12-14 17:37, pisco chat, "as recommended"): option A — do not train arm T, close the campaign. 0 of round 2's 26 GPU-h spent.
- Gate 1 documents (`mm_docqa_1500_1m`, n 1,500), OSCAR s42 (job 196760, closed): known positive question − no prefix **+15.1 [+12.8, +17.3]** (.770 vs .619, bar ≥ +10, holds). I0 +0.5 [−1.5, +2.5]; I1 +0.2 [−1.5, +2.0]; I2 −2.1 [−4.1, +0.1] p .047. I1 − I0 −0.3 [−1.7, +1.1]. FAIL.
- Gate 1 documents, OSCAR s43 (job 196868, closed): known positive **+7.9 [+6.0, +9.8]** (.702 vs .623, bar ≥ +5, holds). I0 +0.6 [−0.9, +2.2]; I1 +1.5 [−0.2, +3.1] p .077; I2 −0.7 [−2.3, +0.9]. I1 − I0 +0.9 [−0.1, +1.9]. FAIL. A gain under 3 pt is not ruled out for I1 here (CI reaches +3.1).
- Gate 1b documents, ordinary finetunes (never trained with a prefix): s42 (job 196869) .650, I0 −0.9 [−2.5, +0.9], I1 −1.4 [−3.1, +0.3], I2 −1.2 [−3.0, +0.5]; s43 (job 196870) .646, I0 −0.5 [−2.2, +1.2], I1 −0.9 [−2.6, +1.0], I2 −0.3 [−2.1, +1.5]. No CI wholly below 0. I1 − I0: −0.5 [−1.7, +0.6] / −0.4 [−1.8, +1.0].
- Guard text (`text_mrqa_ood_1500`, n 1,500), OSCAR s42 (job 196936, closed): question − no prefix **+6.1 [+4.1, +7.9]** (.766 vs .705); I0 +3.8 [+1.9, +5.6]; I1 +2.9 [+1.2, +4.7]; I1 − I0 −0.9 [−2.7, +0.9]; question − I0 +2.3 [+0.4, +4.3]. No guard loss; a format effect.
- Guard text, OSCAR s43 (job 196937, closed): question − no prefix **+4.0 [+2.1, +5.9]** (.748 vs .708); I0 +3.9 [+2.1, +5.6]; I1 +1.7 [+0.0, +3.3] p .060; I1 − I0 **−2.3 [−4.1, −0.4]** p .017; question − I0 +0.1 [−1.7, +1.9]. No guard loss; I0 is a format effect.
- Guard photos (`mm_naturalqa_1500`, n 1,500), OSCAR s42 (job 196966, closed): I1 − no prefix −0.1 [−1.7, +1.6] (.676 vs .677), McNemar 80 / 81 p 1.00. No guard loss, CI inside ±3 pt. Uncompressed decoder .707 on the same questions.
- Guard photos, OSCAR s43 (job 196967, closed): I1 − no prefix −0.1 [−1.5, +1.4] (.679 vs .680), McNemar 60 / 61 p 1.00. No guard loss, CI inside ±3 pt.
- Guard mixed (`slotcheck_docqa_imgtext_500`, n 500), OSCAR s42 (job 196938, closed): I1 − no prefix −1.6 [−4.8, +1.6] (.666 vs .682). No guard loss (CI not wholly below 0); the CI is wider than ±3 pt, so not "no effect".
- Guard mixed, OSCAR s43 (job 196968, closed): I1 − no prefix +0.0 [−3.2, +3.0] (.672 vs .672), McNemar 30 / 30. No guard loss; CI just wider than ±3 pt.
- Slot growth with a prefix (`scripts/instr/gate1_stats.py`): documents I0 / I1 / I2 / question +1.80 / +1.94 / +1.86 / +2.52%; text I0 / I1 / question +3.23 / +3.97 / +3.89%; photos I1 +3.94% (82,445 vs 79,322 slots); mixed I1 +2.61%. All inside ±5%.
- Identity (stdlib check 2026-12-12 13:40, ledger): the six documents no-prefix and question reads equal the recorded files on 1,500 / 1,500 predictions AND verdicts. Text no-prefix / question reads differ from the recorded qcomp files on 54-75 / 1,500 predictions (older eval code dfe32aa0; known_issues row).
- G0 feasibility PASS (job 196759) and its smoke (196758): the reader with the row's own question = `eval_mm_4b.sh QD=1` on 100 / 100.
- No arm is PROMISING under the law's repeat rule: no instruction − no prefix on documents has p < 0.05 and a positive sign at both seeds; the text gains are format effects (I0 is the control, never an arm).
- provisional (new metric, decides nothing): numeric answers on documents (614 / 1,500): no prefix .550 / .547 vs uncompressed .805; I2 −2.3 / −0.5; I1 +0.2 / +2.3 [0.0, +4.9]. Photos numeric (142 / 1,500): I1 +2.1 / +2.1, CIs from −2.8 to +7.0.

**Open, and running**
- Nothing running, nothing open. Campaign stood down (STAND-DOWN). The owner runs `expmon campaign disarm` when convenient.

## Done this wake (2026-12-14 17:40)
- Executed the owner's REQUEST (option A): no launch; ledger note; deleted REQUEST and the answered BLOCKED.md.
- Fixed the verifier's provisional TL;DR: mixed pages now read "no loss, CI too wide for no effect" (here and in `docs/instruction_compression.md`).
- Rewrote `docs/instruction_compression.md` for the close (answer final, Table 2 "not run: owner chose A").
- `expmon campaign report` (REPORT.md), `expmon campaign retro` (RETRO.md, Lessons rewritten, SYNC.md written for the owner), retro gripe, `expmon display --exp instr` (13 table rows in the HTML; the "0 table rows" message is gripe be8057a1), news n3cb50f to the sibling campaigns, then `expmon campaign standby`.
- Gripe +1 of 6b0a2e21: the report calls the 50 h owner wait "idle with work outstanding".

## Owned jobs
(none)

## Adopted jobs
(none — every running job belongs to other loops or the daemon)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | PASS (196759) | — |
| A0 anchors | known positive holds at both seeds, documents and text | — |
| I. instructions on OSCAR s42 + s43, documents | **FAIL** (196760, 196868) | — |
| C. instructions on ordinary finetunes, documents | flat, no CI wholly below 0 (196869, 196870) | — |
| G. guards | **no loss** on text, photos and mixed at both seeds (196936-196938, 196966-196968) | — |
| T. instruction finetune | **not run** — owner decision 2026-12-14 (option A) | — |

## Budget
GPU-h used ≈ 12.9 of round 1's 15 (G0 0.3 + documents reads 8.1 + text and mixed s42 guards 2.6 + photos and mixed s43 guards 1.85); report: 12.8 over 12 runs. Cells: 12 of 25. Round 2 (26 GPU-h) not spent.

## Health evidence this wake
- No job ran this wake. Grid: all 12 cells ended and closed.

## Blockers / needs the owner
- None. Optional: `expmon campaign disarm` (removes the cron tick); paste `campaign_instr/SYNC.md` into `~/.claude/SYNC.md` if retro wrote one.
