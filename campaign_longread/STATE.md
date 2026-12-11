# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 20:21-20:45. Woken by: a law-file edit (a pisco chat added a known_issues row after merging the code-review fixes, commit 9ac6bf7 at 19:53, which changed the md5 of `eval_mm_4b.sh`, `pisco/mm_collator.py`, `scripts/paired_judge.py`). Outcome: the seed-43 gate would have paired new-code arm files with old-code control files, which the law forbids; launched one cell (196490) that re-reads control s43 on photos / text / 10 / 40 pages at the new code. Seed 43 training on track. NEXT `wake-when job:196321,196322,196490 max 30h` + `full`.

## TL;DR — where this leaves the question
**Settled**
- Arm T seed 42 gate read (cap 512, PX 1,003,520, paired per question) — job 196288, closed:
  - Δ_drop = (T p40 − T p10) − (control s42 p40 − control s42 p10) = **+4.9 pt [+2.3, +7.5]**, sign test 190 / 125, p = .0003, n 1,407 (`expQ/longread/length/T_s42_Ddrop_judge.{json,txt}`, length_effect.py 2ef82f2c `--strip_bucket`). T p10 .525 / p40 .488 (drop −3.7 pt) vs control .505 / .419 (−8.6 pt). Per size: p40 +6.9 [+4.8, +9.1] (171 / 74), p10 +2.0 [−0.1, +4.1] (125 / 97).
  - Guards (paired_judge.py a3cc13b2, 10,000 resamples, `expQ/longread/length/T_s42_guard_{docs,photos,text}.txt`): house documents .630 vs control re-read `ctl_P_s42_m2` .650 = **−2.0 [−3.9, −0.1]**, McNemar 99 / 129 p .055 (infovqa −3.6, mpdocvqa −1.4, slidevqa −1.0) → by the law's reading ("≥ 1 pt with its CI wholly below 0") the documents guard FAILS at seed 42; photos .677 vs .686 = −0.9 [−2.3, +0.6] held; text .703 vs .718 = −1.5 [−3.1, +0.1] held.
  - Health: COMPLETED 0:0 5:41:41 homer-010, 6 / 6 sets rc 0, every row judged, 0 unparseable, answers at the cap ≤ 1.49%, `mems_used` = audit 1,689,350 / 6,757,206; md5 09ae66f9 / ef3c2b35 / 02bc8748 / 2a1cc007 on every set (= control sets 2-5 and the re-read). Control documents re-read .650 = recorded .650.
- Arm T seed 42 training health PASS — job 195856, closed: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, 16:07 wall homer-018; last-10 loss .399 vs control .392; config check 3 differences, 0 unexpected; slot histogram = audit 195788 (15% of document rows at ≥ 1,198 slots, p50 2,395, max 4,843).
- Arm C yardstick at answer cap 512, house sets, n 1,500 per set, health PASS (all judged, 0 unparseable, answers at the cap ≤ 2 / 1,500) — health job 195859: control s42 documents / photos / text .650 / .686 / .718 (195853); control s43 .646 / .679 / .719 (195854); uncompressed .824 / .707 / .807 (195855).
- Arm C long-document sets (10 / 40 consecutive pages of one PDF), n 1,407 per file, health PASS (answers at the cap ≤ 2.91%, `mems_used` = audit) — job 195988: control s42 .505 / .419 (−8.6 pt), control s43 .514 / .444 (−7.0 pt), uncompressed .672 / .659 (−1.4 pt; recorded files 192287 / 192267).
- Re-run check PASS: uncompressed 10-page set at cap 512 reproduces recorded 192287 on 1,407 / 1,407 answers — job 195857.
- Arm F feasibility PASS — audit 195788 and smoke 195790 (130.5 s/step, 58.6 GiB peak).
- Δ_drop known-positive control PASS: arm U's D +.0284 / +.0334 recovered, self-pair 0 — job 195792.
- Plumbing: 195785-195791, 195858; node-fault launches 195757-195762, 195767-195769.
- provisional (decides nothing): cap 32 → 512, uncompressed decoder, house documents, paired n 1,500: .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost (22 on SlideVQA). The cap-32 file `expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520_mm_docqa_1500_1m.json` was written 2026-10-20 22:22 and carries no job marker or md5, so it cannot meet the same-md5 rule (`expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`).

**Open, and running**
- Arm T seed 43 finetune — 196320 RUNNING homer-007: step 127 of 437 at 4:46 (0.29 epoch, ≈ 8,100 rows), 123 s/step, 0 NaN; loss at step 120 .455 vs seed 42 .464, held-out eval loss at step 100 .373 vs seed 42 .383 (probe recorded). Expect end ≈ 2026-12-12 07:00.
- Arm T seed 43 eval — 196321 PENDING `afterok:196320`: group 1 control s43 house documents re-read (`ctl_P_s43_m2`), group 2 T s43 on documents, photos, text, 10 pages, 40 pages. Runs entirely on the post-merge code. Expect ≈ 6 h after training.
- **NEW** control s43 re-read at the post-merge code — 196490 RUNNING homer-018 (`ctl_P_s43_m2` on photos, text `CML=4096`, 10 and 40 pages `CML=1024 DML=5612 TOPK=1000`, `MNT=512 PX=1003520` = 196321 group 2 minus documents, `--time 14:30:00` = 3 × 4:50 from 196288's per-set walls). Expect ≈ 2026-12-12 01:30.
- Reported rows (decide nothing) — 196322 RUNNING homer-010: group 1 T s42 on house documents padded to 40 pages (`XD=36 TOPK=40 DML=8192`) done, judge **.604** (infovqa .456, mpdocvqa .668, slidevqa .688); group 2 control s42 same set at 1,110 / 1,500 rows; then both on `longdoc_text_1500` (`CML=1024 DML=5232 TOPK=1000`). Groups 1-2 run the old code 09ae66f9, groups 3-4 will run b46cb720: each pair sits on one side of the merge.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 196320 | T | RUNNING | seed 43 finetune, 1 epoch | ≈ 2026-12-12 07:00 | loaded pre-merge code at 15:35; a requeue would load the new train.py / mm_collator (default training batch identical by test, long rows peak 5,134 < 6,144 so the new prompt-length check cannot fire) |
| 196321 | T_eval | PENDING (afterok 196320) | ctl s43 documents re-read + T s43 on 5 sets | ≈ 2026-12-12 13:00 | post-merge code |
| 196490 | T_eval | RUNNING | ctl s43 re-read on photos / text / p10 / p40 | ≈ 2026-12-12 01:30 | post-merge code; pairs with 196321's T s43 sets 2-5 |
| 196322 | T_rows | RUNNING | T s42 + ctl s42 on 40-page house documents and long text | ≈ 2026-12-12 04:00 | decides nothing |
| 196288 | T_eval | closed | seed 42 gate read | — | verdict above |
| 195856 | T | closed | seed 42 finetune | — | model `expQ/longread/T_docpages_v1_s42/model` |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 | — | — |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, smoke, controls | — | — |

## Code versions: pair PER SET (law: same md5s)
- Before the merge (seed 42 and all arm-C files): eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007, mm_collator.py 8ca0cd51, paired_judge a3cc13b2.
- Since merge 9ac6bf7 (2026-12-11 19:53; git e8e37c3 at launch of 196490): eval_mm_4b.sh **b46cb720**, mm_collator.py **5a8bb256**, paired_judge **b1b5135d**, judge_prompts 1bf05bc8; eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007 unchanged. Other tools: length_effect 2ef82f2c, eval_multi edab1109, eval_seq a0a2a212.
- Why a re-read and not the chat's identity cell: known_issues row 1 (rewritten this wake). The law's same-md5 rule wins over a known-issues row, as the previous wake ruled for commit 251acd8.
- CODEREVIEW.md (2026-12-10) suggestions on eval_multi.sbatch are both already in the file: exit 1 when fewer sets judged than run (`NS` check), and a group-level `MNT=` is refused.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C, F | done | nothing |
| T seed 42 | read: Δ_drop +4.9 (bar met), documents guard −2.0 [−3.9, −0.1] (fails by the law's reading) | nothing until seed 43 |
| T seed 43 | training at 0.29 epoch; eval chained; control re-read running | when 196321 and 196490 end: health of both (exit 0, all judged, 0 unparseable, at the cap < 5%, `mems_used` = audit, md5 lines per set = b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 on BOTH sides). Then on the frontend (stdlib, seconds; SAVE every output under `expQ/longread/length/T_s43_*`): `length_effect.py --strip_bucket --json …` (T s43 p40/p10 vs **`ctl_P_s43_m2/eval`** p40/p10), `paired_judge.py --boot 10000` documents / photos / text, all vs **`ctl_P_s43_m2`**. Also report the control re-read vs the recorded `ctl_P_s43` files (should agree). Arm verdict per the law: PASS needs Δ_drop ≥ +3 with CI > 0 at both seeds AND no guard ≥ 1 pt with CI wholly below 0. If the documents guard fails again, the arm does not pass; closing it or offering it as a trade-off (long inputs better, short documents worse) is the owner's end checkpoint (BLOCKED.md, "Stop rule"). If Δ_drop misses at s43 by < 1 pt → PROMISING → mixed repeat is ONE owner question (18 GPU-h, outside the 90) |
| reported rows | 196322 running | read in the same wake: T vs control s42 on 40-page house documents (old code both) and on long text (new code both); report beside the gate, decide nothing |

## Budget
- GPU-hours: 43.9 on 30 runs (`expmon campaign report`, running jobs counted to now). Projected: seed 43 training ≈ 10.5 more + its eval ≈ 6 + control re-read ≈ 4.8 + reported rows ≈ 7.7 more → ≈ 73 of 90.
- **Cells: 30 of 30 used** (196490 took the last one). Any further cell, including a relaunch of a failed seed-43 training or eval, needs BLOCKED.md first (law: "Over either: BLOCKED.md"). 196320 runs with `--requeue`, so a preemption does not need a new cell.

## Hand-offs / news
- Nothing settled this wake, so nothing posted to qmem. The control s43 re-read files at the new code will sit in `expQ/longread/ctl_P_s43_m2/eval/` (qmem may use them; tell it at the read wake).
- No hand-off open.

## Blockers / needs the owner
- None open now. Expected at the seed-43 wake: the law's end checkpoint (Stop rule), likely with a trade-off question if the documents guard fails again.
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; still excluded from this campaign's GPU cells.
