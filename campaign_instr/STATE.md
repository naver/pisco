# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**A fixed instruction does not help, on any set.** Round 1 (reading existing models, no training) is complete.
Gate 1 FAILS at both seeds: no instruction reaches +3 pt on documents over the same model read with no prefix. Its
words do no better than a content-free sentence in the same place (instruction − content-free, documents −0.3 / +0.9,
both CIs inside ±3 pt). On photos and mixed pages it changes nothing (−0.1 / −0.1, −1.6 / +0.0). On text the
question-trained (OSCAR) models gain from the content-free sentence (+3.8 / +3.9); the instruction gains less
(+2.9, and +1.7 with p .06 at seed 43): that is the prompt frame they were trained with, not the instruction. No guard
lost. Nothing is running. The training round (arm T, 26 GPU-h) is the owner's question in BLOCKED.md, recommended:
do not train.

**Settled** (judge accuracy, cap 512, paired per question with `scripts/paired_judge.py` b1b5135d; every job below
COMPLETED 0:0, 0 unparseable, 0 `exceeds`; instruction answers at the cap 0 except photos 1 and 2 / 1,500)
- Gate 1 documents (`mm_docqa_1500_1m`, n 1,500), OSCAR s42 (job 196760, closed): known positive question − no prefix **+15.1 [+12.8, +17.3]** (.770 vs .619, bar ≥ +10, holds). I0 +0.5 [−1.5, +2.5]; I1 +0.2 [−1.5, +2.0]; I2 −2.1 [−4.1, +0.1] p .047. I1 − I0 −0.3 [−1.7, +1.1]. FAIL.
- Gate 1 documents, OSCAR s43 (job 196868, closed): known positive **+7.9 [+6.0, +9.8]** (.702 vs .623, bar ≥ +5, holds). I0 +0.6 [−0.9, +2.2]; I1 +1.5 [−0.2, +3.1] p .077; I2 −0.7 [−2.3, +0.9]. I1 − I0 +0.9 [−0.1, +1.9]. FAIL. A gain under 3 pt is not ruled out for I1 here (CI reaches +3.1).
- Gate 1b documents, ordinary finetunes (never trained with a prefix): s42 (job 196869) .650, I0 −0.9 [−2.5, +0.9], I1 −1.4 [−3.1, +0.3], I2 −1.2 [−3.0, +0.5]; s43 (job 196870) .646, I0 −0.5 [−2.2, +1.2], I1 −0.9 [−2.6, +1.0], I2 −0.3 [−2.1, +1.5]. No CI wholly below 0. I1 − I0: −0.5 [−1.7, +0.6] / −0.4 [−1.8, +1.0].
- Guard text (`text_mrqa_ood_1500`, n 1,500), OSCAR s42 (job 196936, closed): question − no prefix **+6.1 [+4.1, +7.9]** (.766 vs .705); I0 +3.8 [+1.9, +5.6]; I1 +2.9 [+1.2, +4.7]; I1 − I0 −0.9 [−2.7, +0.9]; question − I0 +2.3 [+0.4, +4.3]. No guard loss; a format effect.
- Guard text, OSCAR s43 (job 196937, closed): question − no prefix **+4.0 [+2.1, +5.9]** (.748 vs .708); I0 +3.9 [+2.1, +5.6]; I1 +1.7 [+0.0, +3.3] p .060; I1 − I0 **−2.3 [−4.1, −0.4]** p .017; question − I0 +0.1 [−1.7, +1.9]. No guard loss; I0 is a format effect.
- Guard photos (`mm_naturalqa_1500`, n 1,500), OSCAR s42 (job 196966, closed): I1 − no prefix −0.1 [−1.7, +1.6] (.676 vs .677), McNemar 80 / 81 p 1.00. No guard loss. Uncompressed decoder .707 on the same questions.
- Guard photos, OSCAR s43 (job 196967, closed): I1 − no prefix −0.1 [−1.5, +1.4] (.679 vs .680), McNemar 60 / 61 p 1.00. No guard loss.
- Guard mixed (`slotcheck_docqa_imgtext_500`, n 500), OSCAR s42 (job 196938, closed): I1 − no prefix −1.6 [−4.8, +1.6] (.666 vs .682). No guard loss.
- Guard mixed, OSCAR s43 (job 196968, closed): I1 − no prefix +0.0 [−3.2, +3.0] (.672 vs .672), McNemar 30 / 30. No guard loss.
- Slot growth with a prefix (`scripts/instr/gate1_stats.py`): documents I0 / I1 / I2 / question +1.80 / +1.94 / +1.86 / +2.52%; text I0 / I1 / question +3.23 / +3.97 / +3.89%; photos I1 +3.94% (82,445 vs 79,322 slots); mixed I1 +2.61%. All inside ±5%.
- Identity (stdlib check 2026-12-12 13:40, ledger): the six documents no-prefix and question reads equal the recorded files on 1,500 / 1,500 predictions AND verdicts. Text no-prefix / question reads differ from the recorded qcomp files on 54-75 / 1,500 predictions (older eval code dfe32aa0; known_issues row).
- G0 feasibility PASS (job 196759) and its smoke (196758): the reader with the row's own question = `eval_mm_4b.sh QD=1` on 100 / 100.
- No arm is PROMISING under the law's repeat rule: no instruction − no prefix on documents has p < 0.05 and a positive sign at both seeds; the text gains are format effects (I0 is the control, never an arm).
- provisional (new metric, decides nothing): numeric answers on documents (614 / 1,500): no prefix .550 / .547 vs uncompressed .805; I2 −2.3 / −0.5; I1 +0.2 / +2.3 [0.0, +4.9]. Photos numeric (142 / 1,500): I1 +2.1 / +2.1, CIs from −2.8 to +7.0.

**Open, and running**
- Nothing running.
- Owner question: train arm T or stop (BLOCKED.md). Recommendation: stop, 0 GPU-h.

## Done this wake (2026-12-12 15:10)
- Read the last three guard reads: sacct COMPLETED 0:0, Restarts 0, homer-018 (photos s42 0:40:38, photos s43 0:43:07, mixed s43 0:27:17). Logs: HEALTH 0, `unparseable: 0` on every read, EXIT CODE 0. Paired each with `paired_judge.py` (10,000 boot) and closed 196966 / 196967 / 196968 with verdicts.
- Side numbers with `gate1_stats.py` (photos, mixed): slot growth, at-cap counts, numeric split.
- Updated BLOCKED.md with the photo and mixed rows; fixed the text wording the verifier flagged ("every prefix helps" → the instruction gains less, p .06 at s43); answered the verifier's process gap: option B now names ONE instruction, I1 (best mean of the two seeds on documents).
- Rewrote `docs/instruction_compression.md` (answer now covers all four sets; Table 1b complete). One known_issues row (git SHA in the log header differs between reads of one wake; pair on md5s). Refreshed `expmon display --exp instr` ("0 table rows" again: gripe be8057a1, already +1'd). Told the sibling campaigns the round-1 result (`expmon handoff tell`, news n9ae97e).

## Owned jobs
(none running)

## Adopted jobs
(none — every running job belongs to firstshot or the daemon)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | PASS (196759) | — |
| A0 anchors | known positive holds at both seeds, documents and text | — |
| I. instructions on OSCAR s42 + s43, documents | **FAIL** (196760, 196868) | — |
| C. instructions on ordinary finetunes, documents | flat, no CI wholly below 0 (196869, 196870) | — |
| G. guards | **no loss** on text, photos and mixed at both seeds (196936-196938, 196966-196968) | — |
| T. instruction finetune | not started; `ft_instr.sbatch` not written | owner answer in BLOCKED.md. If A (stop): `expmon campaign report`, retro, Lessons, retro gripe, `expmon campaign standby`. If B: write `ft_instr.sbatch` with I1 (+ the mixed guard reads, known_issues), smoke 20 steps, seed 42 behind `gpucap land a100 1`. If C: needs a budget raise (≈ 48 GPU-h > 41). |

## Budget
GPU-h used ≈ 12.9 of round 1's 15 (G0 0.3 + documents reads 8.1 + text and mixed s42 guards 2.6 + photos and mixed s43 guards 1.85). Cells: 12 of 25. Round 2 (26 GPU-h) not spent.

## Health evidence this wake
- sacct: 196966 / 196967 / 196968 COMPLETED 0:0, Restarts 0, homer-018.
- Logs: `=== HEALTH (exceeds lines in this log; must be 0) ===` followed by 0 in all three; every read `unparseable: 0`; I1 at cap 1 / 1,500, 2 / 1,500 (photos), 0 / 500 (mixed).
- Code: the md5 header of all three logs equals every earlier read's (eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, eval_instr ffecc1f6, instr_collator 5eaace5b, instructions e7d68c79). The git SHAs differ (c0a1b56 / 3b0a2d8 / c8dd9fc): sibling tick commits between launch and start.
- Pairing: n paired 1,500 / 1,500 / 500 = both sides' n.

## Blockers / needs the owner
- BLOCKED.md: train arm T (26 GPU-h, instruction I1) or stop. Recommendation: stop (0 GPU-h).
