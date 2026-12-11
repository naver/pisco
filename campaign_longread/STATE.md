# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-12 06:51-07:05. Woken by: `expmon check` flagging control re-read 196490 as "starved util=0% over 428m". Diagnosis: benign (known_issues row "40-page eval starved"): the job was preempted at 23:41 and requeued at 05:16; the 428-min window includes the 5.5 h it sat PENDING (gripe 8bd028a9 +1). Its 40-page set regenerates at the seed-42 twin's pace, GPU 39% / 46 GB. Nothing launched (cells 30 / 30 used). NEXT `wake-when job:196321,196490 max 14h` + `full`.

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
- provisional (decides nothing): cap 32 → 512, uncompressed decoder, house documents, paired n 1,500: .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost (22 on SlideVQA). The cap-32 file `expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520_mm_docqa_1500_1m.json` carries no job marker or md5, so it cannot meet the same-md5 rule (`expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`).

**Open, and running**
- Arm T seed 43 finetune — 196320 RUNNING homer-007: step 410 of 437 at 15:13 wall (0.94 epoch ≈ 26,200 rows), ≈ 123 s/step, 0 NaN. Same point as seed 42: loss at step 400 .420 vs .435, held-out eval loss at step 400 **.321 vs .340**; one grad-norm spike 5.75 at step 400 (seed 42 had 2.63 there), back to .53 at step 410 (probe recorded). Expect end ≈ 2026-12-12 08:00.
- Arm T seed 43 eval — 196321 PENDING `afterok:196320`: group 1 control s43 house documents re-read (`ctl_P_s43_m2`), group 2 T s43 on documents, photos, text, 10 pages, 40 pages. Post-merge code. `--time 17:06:00`.
- Control s43 re-read at the post-merge code — 196490 RUNNING homer-010 (`ctl_P_s43_m2` on photos, text `CML=4096`, 10 and 40 pages `CML=1024 DML=5612 TOPK=1000`, `MNT=512 PX=1003520`). Preempted 2026-12-11 23:41 after 3:16 on homer-018 with photos, text and 10 pages generated and judged; requeued 05:16 on homer-010, those three reused by the per-set markers, 40 pages regenerating: row 660 / 1,407 at 5,586 s (seed-42 twin 196288: 4,986 s at the same row). Set-4 md5 b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007, no Error 802. Expect end ≈ 2026-12-12 09:00.
- Reported rows (decide nothing) — 196322 PENDING (Priority, scheduler start ≈ 2026-12-12 17:15), preempted twice (2026-12-11 23:32, 2026-12-12 05:16). Kept by the per-set markers:
  - group 1 T s42 on house documents padded to 40 pages (`XD=36 TOPK=40 DML=8192`): judge **.604** (infovqa .456, mpdocvqa .668, slidevqa .688); generated pre-merge 09ae66f9.
  - group 2 control s42 on the same set: generated and judged pre-merge 09ae66f9 in the first run; number not read yet.
  - group 3 T s42 on long text `longdoc_text_1500` (`CML=1024 DML=5232 TOPK=1000`): judge **.401**, n 2,246, 0 unparseable (4k .399 / 8k .402 / 16k .401 / 32k .402); post-merge b46cb720.
  - group 4 control s42 on long text: regenerates from row 0 at b46cb720 (was at 100 / 2,246).
  - Each pair sits on one side of the merge (groups 1-2 old code, 3-4 new code). The previous wake's verifier confirmed md5 09ae66f9 in groups 1 and 2 of the first run's log; the requeued log no longer holds those lines.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 196320 | T | RUNNING | seed 43 finetune, 1 epoch | ≈ 2026-12-12 08:00 | loaded pre-merge code at 15:35; a requeue would load the new train.py / mm_collator (default batch identical by test) |
| 196321 | T_eval | PENDING (afterok 196320) | ctl s43 documents re-read + T s43 on 5 sets | ≈ 6 h after it starts | post-merge code |
| 196490 | T_eval | RUNNING (restart 1) | ctl s43 re-read on photos / text / p10 / p40 | ≈ 2026-12-12 09:00 | post-merge code; pairs with 196321's T s43 sets 2-5 |
| 196322 | T_rows | PENDING (restart 2) | T s42 + ctl s42 on 40-page house documents and long text | ≈ 3.5 h after it starts | decides nothing |
| 196288 | T_eval | closed | seed 42 gate read | — | verdict above |
| 195856 | T | closed | seed 42 finetune | — | model `expQ/longread/T_docpages_v1_s42/model` |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 | — | — |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, smoke, controls | — | — |

## Code versions: pair PER SET (law: same md5s)
- Before the merge (seed 42 and all arm-C files): eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007, mm_collator.py 8ca0cd51, paired_judge a3cc13b2.
- Since merge 9ac6bf7 (2026-12-11 19:53): eval_mm_4b.sh **b46cb720**, mm_collator.py **5a8bb256**, paired_judge **b1b5135d**, judge_prompts 1bf05bc8; eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007 unchanged. Other tools: length_effect 2ef82f2c, eval_multi edab1109, eval_seq a0a2a212.
- Why seed 43 re-reads its control instead of pairing across the merge: known_issues row 1. Campaign firstshot has since shown the merge inert on the compressed read path (9,000 / 9,000 identical predictions and verdicts, jobs 196714 / 196715); longread still keeps the law's same-md5 line, and the re-read is already paid for.
- CODEREVIEW.md (2026-12-10) suggestions on eval_multi.sbatch are both already in the file: exit 1 when fewer sets judged than run (`NS` check), and a group-level `MNT=` is refused.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C, F | done | nothing |
| T seed 42 | read: Δ_drop +4.9 (bar met), documents guard −2.0 [−3.9, −0.1] (fails by the law's reading) | nothing until seed 43 |
| T seed 43 | training at 0.94 epoch; eval chained; control re-read on its last set | when 196321 and 196490 end: training health of 196320 (437 / 437 steps, 0 NaN, last-10 loss vs control s43 .400, config check 0 unexpected) and `expmon verdict`; eval health of both (exit 0, all judged, 0 unparseable, at the cap < 5%, `mems_used` = audit, md5 lines per set = b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 on BOTH sides). Then on the frontend (stdlib, seconds; SAVE every output under `expQ/longread/length/T_s43_*`): `length_effect.py --strip_bucket --json …` (T s43 p40/p10 vs **`ctl_P_s43_m2/eval`** p40/p10), `paired_judge.py --boot 10000` documents / photos / text, all vs **`ctl_P_s43_m2`**. Also report the control re-read vs the recorded `ctl_P_s43` files (should agree). Arm verdict per the law: PASS needs Δ_drop ≥ +3 with CI > 0 at both seeds AND no guard ≥ 1 pt with CI wholly below 0. If the documents guard fails again, the arm does not pass; closing it or offering it as a trade-off (long inputs better, short documents worse) is the owner's end checkpoint (BLOCKED.md, "Stop rule"). If Δ_drop misses at s43 by < 1 pt → PROMISING → mixed repeat is ONE owner question (18 GPU-h, outside the 90). Then write `docs/longread.md` (Deliverable) and `expmon display --exp longread`, and post the result to qmem / firstshot / instr with `expmon handoff tell` |
| reported rows | 196322 pending, groups 1-3 done | when it ends: paired_judge T s42 vs control s42 on the 40-page house documents (both 09ae66f9) and on long text (both b46cb720); report beside the gate, decide nothing |

## Budget
- GPU-hours: 51.1 on 30 runs (`expmon campaign report`, running jobs counted to now). Projected: seed 43 training ≈ 1 more + its eval ≈ 6 + control re-read ≈ 2.5 more + reported rows ≈ 3.5 more → ≈ 64 of 90. The two preemptions of 196322 and one of 196490 cost ≈ 4 GPU-h of regenerated sets.
- **Cells: 30 of 30 used.** Any further cell, including a relaunch of a failed seed-43 training or eval, needs BLOCKED.md first (law: "Over either: BLOCKED.md"). All four jobs run with `--requeue`, so a preemption does not need a new cell.
- Pre-authorised if a cell pends > 6 h on gpu-be for Priority: move it to `gpu,gpu-be` after `gpucap land a100 1` (trainings + this ≤ 8 GPUs on `gpu`). 196322 has pended since 05:16; check at the next wake.

## Hand-offs / news
- Nothing settled this wake, so nothing posted to qmem / firstshot / instr. The control s43 re-read files at the new code will sit in `expQ/longread/ctl_P_s43_m2/eval/` (tell qmem at the read wake).
- No hand-off open.

## Blockers / needs the owner
- None open now. Expected at the seed-43 wake: the law's end checkpoint (Stop rule), likely with a trade-off question if the documents guard fails again.
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; still excluded from this campaign's GPU cells.
