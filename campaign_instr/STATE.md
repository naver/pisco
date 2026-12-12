# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Answer on documents: a fixed instruction does not help.** Gate 1 FAILS at both seeds: no instruction reaches +3 pt
over the same model read with no prefix. The real question in the same place still gives +15.1 / +7.9 pt, so the
measurement works; the fixed words carry nothing usable. Guards on text and mixed pages are queued; photos next.
The training round (arm T, 26 GPU-h) is not started; the owner question goes out once the text guard is read.

**Settled** (documents `mm_docqa_1500_1m`, n 1,500 paired, cap 512, judge accuracy; all four jobs COMPLETED 0:0 on homer-010, 0 unparseable, 0 `exceeds`, 0 / 1,500 instruction answers at the cap)
- Gate 1, OSCAR model s42 (job 196760, verdict closed): known positive question − no prefix **+15.1 [+12.8, +17.3]** (.770 vs .619, bar ≥ +10, holds). Instruction − no prefix: I0 +0.5 [−1.5, +2.5] p .63; I1 +0.2 [−1.5, +2.0] p .89; I2 −2.1 [−4.1, +0.1] p .047. Format control I1 − I0 −0.3 [−1.7, +1.1]. FAIL.
- Gate 1, OSCAR model s43 (job 196868, verdict closed): known positive **+7.9 [+6.0, +9.8]** (.702 vs .623, bar ≥ +5, holds). I0 +0.6 [−0.9, +2.2] p .50; I1 +1.5 [−0.2, +3.1] p .077; I2 −0.7 [−2.3, +0.9] p .47. I1 − I0 +0.9 [−0.1, +1.9]. FAIL.
- Gate 1b, ordinary finetunes (never trained with a prefix): s42 (job 196869) no prefix .650, I0 −0.9 [−2.5, +0.9], I1 −1.4 [−3.1, +0.3], I2 −1.2 [−3.0, +0.5]; s43 (job 196870) .646, I0 −0.5 [−2.2, +1.2], I1 −0.9 [−2.6, +1.0], I2 −0.3 [−2.1, +1.5]. Flat: no CI wholly below 0, no gain.
- OSCAR model with I1 vs ordinary finetune read plain: s42 −2.9 [−5.0, −0.7], s43 −0.7 [−2.9, +1.3] (196760 / 196868 vs 196869 / 196870).
- Every no-prefix read equals the recorded one on 1,500 / 1,500 verdicts (OSCAR s42 / s43 vs `expQ/qcomp/ft_qd_s4*/eval`, ordinary s42 / s43 vs `expQ/longread/ctl_P_s4*/eval`).
- Slots per document page: no prefix 107.7, I0 +1.80%, I1 +1.94%, I2 +1.86%, question +2.52% (inside the ±5% band).
- provisional (new metric, decides nothing): numeric answers (614 / 1,500, `scripts/instr/gate1_stats.py`): no prefix .550 / .547 (OSCAR) vs uncompressed .805; I2 does not help them (−2.3 [−5.7, +1.0] / −0.5 [−3.3, +2.3]); I1 +0.2 / +2.3 [0.0, +4.9].
- G0 feasibility PASS (job 196759) and its smoke (196758): unchanged from the last wake.

**Open, and running**
- Text guard, OSCAR s42 — no prefix / question / I0 / I1 — job 196936, PENDING (Resources, est. start 23:07).
- Text guard, OSCAR s43 — same four — job 196937, PENDING (Priority, est. start 02:30).
- Mixed image + text guard, OSCAR s42 — no prefix / I1 (n 500) — job 196938, PENDING (Priority, est. start 05:45).
- Still to launch: photos s42 + s43 (no prefix / I1), mixed s43 (no prefix / I1) — 3 jobs, next wake.

## Done this wake (2026-12-12 11:40)
- Read the four documents jobs: all COMPLETED 0:0 (sacct), health 0 in every log (the `grep -c exceeds` count of 1 is the HEALTH header itself, known_issues row added), 1,500 / 1,500 judged, 0 unparseable.
- Paired every read with `scripts/paired_judge.py` (b1b5135d): numbers above. Closed 196760 / 196868 / 196869 / 196870 with verdicts.
- Wrote `scripts/instr/gate1_stats.py` (stdlib, 17 s on small JSON): slot growth, answers at the cap (instruction reads only), share of the question's gain filled, numeric vs non-numeric with paired bootstrap.
- Rewrote `docs/instruction_compression.md` with Table 1 (documents) and the numeric breakdown. Refreshed `expmon display --exp instr`.
- Marked the law's prediction (CAMPAIGN.md "The wake owns the science"): G0 right; OSCAR band half wrong; I2-best-on-numbers WRONG; ordinary finetunes flat right; I0 ≈ none right. Tightened the guard plan there (I1, with question + I0 on text).
- Launched the guards: 196936 / 196937 (text, `--time 3:15` = 4 × 16 min measured × 3), 196938 (mixed s42, `--time 1:25` = 2 × 14 min × 3). Same md5s as the documents reads (eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, eval_instr ffecc1f6, instr_collator 5eaace5b, instructions e7d68c79, read_instr 4a5e90e7), git bfc8571, same exclude list.

## Owned jobs
| job | arm | state | rows | note |
|---|---|---|---|---|
| 196936 | guard text, OSCAR s42 | PENDING (Resources) | 4 × 1,500 | none, query, I0, I1; ≈ 1:05 expected |
| 196937 | guard text, OSCAR s43 | PENDING (Priority) | 4 × 1,500 | same; ≈ 1:05 |
| 196938 | guard mixed, OSCAR s42 | PENDING (Priority) | 2 × 500 | none, I1; ≈ 0:30 |

## Adopted jobs
(none — every other running job belongs to firstshot, longread, qmem or the daemon)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | PASS (196759) | — |
| A0 anchors | known positive holds at both seeds | — |
| I. instructions on OSCAR s42 + s43, documents | **FAIL** (196760, 196868) | — |
| C. instructions on ordinary finetunes, documents | **flat** (196869, 196870) | — |
| G. guards text / mixed / photos | text both seeds + mixed s42 queued | when they end: pair (I1 − none, I1 − I0, question − none on text); launch photos s42 / s43 + mixed s43 |
| T. instruction finetune | not started; `ft_instr.sbatch` not written | owner checkpoint: BLOCKED.md once the text guard is read. Planned recommendation: do NOT train (0 GPU-h) — zero-shot is flat on both model kinds, and arm T as written has no content-free (I0) training control, so even a PASS would only show "a fixed prefix in training", not "the words help" (known_issues row 1). |

## Budget
GPU-h used ≈ 8.4 (G0 0.3 + documents reads 2:17 + 2:13 + 1:48 + 1:46). Queued ≈ 2.6 (text 2 × 1.1, mixed 0.5). Planned ≈ 1.8 (photos 2 × 0.7, mixed s43 0.5). Round 1 total ≈ 12.8 of 15. Cells: 9 of 25.

## Health evidence this wake
- sacct: 196760 / 196868 / 196869 / 196870 COMPLETED 0:0, Restarts 0, all on homer-010.
- Every result json: n 1,500, `judge_unparseable` 0; instruction reads carry `instruction`, `instruction_md5` (I0 10f6fa5f, I1 0b2ff444, I2 50c0b1c2), `n_mems_consistent_all`, `answer_tokens` (0 at the cap).
- Answers at the cap for the no-prefix / question reads (eval_mm_4b.sh files store no token count): not counted here; the same models' pre-merge reads had 0 / 1,500 (qcomp health 195797 / 195798) and these reads equal them verdict for verdict.

## Blockers / needs the owner
(none yet — the arm-T question goes out after the text guard)
