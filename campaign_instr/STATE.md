# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**A fixed instruction does not help, on documents or on text.** Gate 1 FAILS at both seeds: no instruction reaches
+3 pt on documents over the same model read with no prefix. Its words do no better than a content-free sentence in
the same place (instruction − content-free, documents −0.3 / +0.9, both CIs inside ±3 pt). On text every prefix helps
the question-trained (OSCAR) models, but the content-free sentence helps as much or more: that is the prompt frame
they were trained with, not the instruction. No guard has lost so far. Photos (both seeds) and mixed seed 43 are
running. The training round (arm T, 26 GPU-h) is now the owner's question in BLOCKED.md, recommended: do not train.

**Settled** (judge accuracy, cap 512, paired per question with `scripts/paired_judge.py` b1b5135d; every job below
COMPLETED 0:0, 0 unparseable, 0 `exceeds`, 0 instruction answers at the cap)
- Gate 1 documents (`mm_docqa_1500_1m`, n 1,500), OSCAR s42 (job 196760, closed): known positive question − no prefix **+15.1 [+12.8, +17.3]** (.770 vs .619, bar ≥ +10, holds). I0 +0.5 [−1.5, +2.5]; I1 +0.2 [−1.5, +2.0]; I2 −2.1 [−4.1, +0.1] p .047. I1 − I0 −0.3 [−1.7, +1.1]. FAIL.
- Gate 1 documents, OSCAR s43 (job 196868, closed): known positive **+7.9 [+6.0, +9.8]** (.702 vs .623, bar ≥ +5, holds). I0 +0.6 [−0.9, +2.2]; I1 +1.5 [−0.2, +3.1] p .077; I2 −0.7 [−2.3, +0.9]. I1 − I0 +0.9 [−0.1, +1.9]. FAIL. A gain under 3 pt is not ruled out for I1 here (CI reaches +3.1).
- Gate 1b documents, ordinary finetunes (never trained with a prefix): s42 (job 196869) .650, I0 −0.9 [−2.5, +0.9], I1 −1.4 [−3.1, +0.3], I2 −1.2 [−3.0, +0.5]; s43 (job 196870) .646, I0 −0.5 [−2.2, +1.2], I1 −0.9 [−2.6, +1.0], I2 −0.3 [−2.1, +1.5]. Flat. I1 − I0: −0.5 [−1.7, +0.6] / −0.4 [−1.8, +1.0].
- Guard text (`text_mrqa_ood_1500`, n 1,500), OSCAR s42 (job 196936, closed): question − no prefix **+6.1 [+4.1, +7.9]** (.766 vs .705); I0 +3.8 [+1.9, +5.6]; I1 +2.9 [+1.2, +4.7]; I1 − I0 −0.9 [−2.7, +0.9]; question − I0 +2.3 [+0.4, +4.3]. No guard loss; a format effect.
- Guard text, OSCAR s43 (job 196937, closed): question − no prefix **+4.0 [+2.1, +5.9]** (.748 vs .708); I0 +3.9 [+2.1, +5.6]; I1 +1.7 [+0.0, +3.3]; I1 − I0 **−2.3 [−4.1, −0.4]** p .017; question − I0 +0.1 [−1.7, +1.9]. No guard loss; a format effect.
- Guard mixed (`slotcheck_docqa_imgtext_500`, n 500), OSCAR s42 (job 196938, closed): I1 − no prefix −1.6 [−4.8, +1.6] (.666 vs .682). No guard loss.
- Slot growth with a prefix (`scripts/instr/gate1_stats.py`): documents I0 / I1 / I2 / question +1.80 / +1.94 / +1.86 / +2.52%; text I0 / I1 / question +3.23 / +3.97 / +3.89%; mixed I1 +2.61%. All inside ±5%.
- Identity (stdlib check this wake, ledger note 13:40): the six documents no-prefix and question reads equal the recorded files on 1,500 / 1,500 predictions AND verdicts (OSCAR s42 / s43 vs `expQ/qcomp/ft_qd_s4*/eval`; ordinary s42 / s43 vs `expQ/longread/ctl_P_s4*/eval`). Text no-prefix / question reads differ from the recorded qcomp files on 54-75 / 1,500 predictions (older eval code dfe32aa0; known_issues row).
- G0 feasibility PASS (job 196759) and its smoke (196758): the reader with the row's own question = `eval_mm_4b.sh QD=1` on 100 / 100.
- No arm is PROMISING under the law's repeat rule: no instruction − no prefix on documents has p < 0.05 and a positive sign at both seeds; the text gains are format effects (I0 is the control, never an arm).
- provisional (new metric, decides nothing): numeric answers on documents (614 / 1,500): no prefix .550 / .547 vs uncompressed .805; I2 −2.3 / −0.5; I1 +0.2 / +2.3 [0.0, +4.9].

**Open, and running**
- Photos guard (`mm_naturalqa_1500`, n 1,500), OSCAR s42 — no prefix / I1 — job 196966, PENDING (Resources).
- Photos guard, OSCAR s43 — no prefix / I1 — job 196967, PENDING (Priority).
- Mixed guard, OSCAR s43 — no prefix / I1 (n 500) — job 196968, PENDING (Priority).
- Owner question: train arm T or stop (BLOCKED.md). Recommendation: stop, 0 GPU-h.

## Done this wake (2026-12-12 13:40)
- Read the text and mixed guards: sacct COMPLETED 0:0 on homer-018 (1:04, 1:03, 0:27), HEALTH footer 0, every prefix `unparseable: 0`, `at_cap 0.0000`. Paired every read; closed 196936 / 196937 / 196938 with verdicts.
- Answered the verifier: (1) the TL;DR no longer says "carry nothing usable"; the "no effect" claim is now made only for instruction − I0 (both CIs inside ±3 pt), and I1 s43's CI reaching +3.1 is written out; (2) identity of the no-prefix reads re-derived for all six documents files (predictions and verdicts, ledger note); (3) the numeric split stays provisional.
- Code review suggestion (gate1_stats.py:45): confirmed the `eval_instr.py` file names match the glob and label regex (`mm_docqa_instr-I1_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json` → I1, and the `_k8_` mixed name); added a WARNING line when no instruction file matches (2 lines, stats only, no cell uses it).
- Launched the last guards: photos 196966 / 196967 (`--time 1:55` = 2 reads × 19 min measured — qcomp 195793 photos .099 + .488 s per question × 1,500 = 880 s, + ~4 min load and judge — × 3), mixed s43 196968 (`--time 1:21` = 196938's 26:52 × 3). Same md5s as every earlier read (eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, eval_instr ffecc1f6, instr_collator 5eaace5b, instructions e7d68c79, read_instr 4a5e90e7), git c0a1b56, same exclude list.
- Wrote BLOCKED.md (arm-T owner checkpoint, the law's table, recommendation A: do not train). Rewrote `docs/instruction_compression.md` (answer, Table 1b guards). Two known_issues rows. Refreshed `expmon display --exp instr` (the HTML has the rows; its "0 table rows" line is gripe be8057a1, +1). Told the sibling campaigns the text format-effect fact (`expmon handoff tell`).

## Owned jobs
| job | arm | state | rows | note |
|---|---|---|---|---|
| 196966 | guard photos, OSCAR s42 | PENDING (Resources) | 2 × 1,500 | none, I1; ≈ 0:40 expected |
| 196967 | guard photos, OSCAR s43 | PENDING (Priority) | 2 × 1,500 | same |
| 196968 | guard mixed, OSCAR s43 | PENDING (Priority) | 2 × 500 | none, I1; ≈ 0:27 |

## Adopted jobs
(none — every other running job belongs to firstshot, longread or the daemon)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | PASS (196759) | — |
| A0 anchors | known positive holds at both seeds, documents and text | — |
| I. instructions on OSCAR s42 + s43, documents | **FAIL** (196760, 196868) | — |
| C. instructions on ordinary finetunes, documents | **flat** (196869, 196870) | — |
| G. guards | text both seeds + mixed s42: no loss (196936-196938); photos both seeds + mixed s43 queued | when they end: pair I1 − none, close; a loss ≥ 3 pt with CI wholly below 0 is a guard failure (only strengthens the stop recommendation) |
| T. instruction finetune | not started; `ft_instr.sbatch` not written | owner answer in BLOCKED.md. If A (stop): close the campaign after the guards (report, retro, standby). If B: write `ft_instr.sbatch`, smoke 20 steps, seed 42 behind `gpucap land a100 1`. |

## Budget
GPU-h used ≈ 11.0 (G0 0.3 + documents reads 8.1 + text and mixed guards 2.6). Queued ≈ 1.8 (photos 2 × 0.65, mixed 0.45). Round 1 total ≈ 12.8 of 15. Cells: 12 of 25.

## Health evidence this wake
- sacct: 196936 / 196937 / 196938 COMPLETED 0:0, Restarts 0, homer-018.
- Logs: `=== HEALTH (exceeds lines in this log; must be 0) ===` followed by 0 in all three; every prefix `unparseable: 0`; instruction reads `at_cap 0.0000`.
- Result jsons: n 1,500 (text) / 500 (mixed), same query_ids as the no-prefix twin (gate1_stats.py checks the row sets).

## Blockers / needs the owner
- BLOCKED.md: train arm T (26 GPU-h) or stop. Recommendation: stop (0 GPU-h).
