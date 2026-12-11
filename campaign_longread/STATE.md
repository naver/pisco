# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 15:21-15:45. Woken by: the wait ended (arm T seed 42 gate read 196288 left the queue, COMPLETED 0:0). Outcome: seed 42 meets the Δ_drop bar but fails the house-documents guard by the law's reading; seed 43 launched (pre-authorised by the +1.2 pt rule) with its eval chained; the descriptive rows of seed 42 launched. NEXT `wake-when job:196321,196322 max 30h` + `full`.

## TL;DR — where this leaves the question
**Settled**
- Arm T seed 42 gate read (cap 512, PX 1,003,520, paired per question) — job 196288, closed:
  - Δ_drop = (T p40 − T p10) − (control s42 p40 − control s42 p10) = **+4.9 pt [+2.3, +7.5]**, sign test 190 / 125, p = .0003, n 1,407 (`expQ/longread/length/T_s42_Ddrop_judge.{json,txt}`, length_effect.py 2ef82f2c `--strip_bucket`). T p10 .525 / p40 .488 (drop −3.7 pt) vs control .505 / .419 (−8.6 pt). Per size: p40 +6.9 [+4.8, +9.1] (171 / 74), p10 +2.0 [−0.1, +4.1] (125 / 97).
  - Guards (paired_judge.py a3cc13b2, 10,000 resamples, `expQ/longread/length/T_s42_guard_{docs,photos,text}.txt`): house documents .630 vs control re-read `ctl_P_s42_m2` .650 = **−2.0 [−3.9, −0.1]**, McNemar 99 / 129 p .055 (infovqa −3.6, mpdocvqa −1.4, slidevqa −1.0) → by the law's reading ("≥ 1 pt with its CI wholly below 0") the documents guard FAILS at seed 42; photos .677 vs .686 = −0.9 [−2.3, +0.6] held; text .703 vs .718 = −1.5 [−3.1, +0.1] held.
  - Health: COMPLETED 0:0 5:41:41 homer-010, 6 / 6 sets rc 0, every row judged, 0 unparseable, answers at the cap ≤ 1.49%, `mems_used` = audit 1,689,350 / 6,757,206; md5 09ae66f9 / ef3c2b35 / 02bc8748 / 2a1cc007 on every set (= control sets 2-5 and the re-read). Control documents re-read .650 = recorded .650.
- Arm T seed 42 training health PASS — job 195856, closed: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, 16:07 wall homer-018; last-10 loss .399 vs control .392; config check 3 differences, 0 unexpected; slot histogram = audit 195788 (15% of document rows at ≥ 1,198 slots, p50 2,395, max 4,843).
- Arm C yardstick at answer cap 512, house sets, n 1,500 per set, health PASS (all judged, 0 unparseable, answers at the cap ≤ 2 / 1,500) — health job 195859: control s42 documents / photos / text .650 / .686 / .718 (195853); control s43 .646 / .679 / .719 (195854); uncompressed .824 / .707 / .807 (195855).
- Arm C long-document sets (10 / 40 consecutive pages of one PDF), n 1,407 per file, health PASS (answers at the cap ≤ 2.91%, `mems_used` = audit) — job 195988: control s42 .505 / .419 (−8.6 pt), control s43 .514 / .444 (−7.0 pt), uncompressed .672 / .659 (−1.4 pt; recorded files 192287 / 192267).
- Cap 32 → 512, uncompressed decoder, house documents, paired (n 1,500, paired_judge.py a3cc13b2, 10,000 resamples; output saved this wake `expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`): .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost, McNemar p < .001; 22 of the 23 on SlideVQA (+4.4 pt), 1 on InfoVQA. Files 195855 and the recorded cap-32 file.
- Re-run check PASS: uncompressed 10-page set at cap 512 reproduces recorded 192287 on 1,407 / 1,407 answers — job 195857.
- Arm F feasibility PASS — audit 195788 and smoke 195790 (130.5 s/step, 58.6 GiB peak).
- Δ_drop known-positive control PASS: arm U's D +.0284 / +.0334 recovered, self-pair 0 — job 195792.
- Plumbing: 195785-195791, 195858; node-fault launches 195757-195762, 195767-195769.

**Open, and running** (all three held until the tick commits, then released)
- Arm T seed 43 finetune — 196320 (`ft_long.sbatch 43`, exact copy of 195856's flags: `-p gpu --constraint gpu_a100 --time 20:00:00 --mem 66G`). Expect ≈ 16 h.
- Arm T seed 43 eval — 196321, `afterok:196320`: group 1 control s43 house documents re-read in fresh dir `expQ/longread/ctl_P_s43_m2` (its recorded documents file ran old code 3bc52a92 / dfe32aa0); group 2 arm T s43 on 195854's 5 sets. `--time 17:06:00` (3 × 196288's wall). Expect ≈ 6 h after training.
- Reported rows (decide nothing) — 196322, 4 groups: T s42 and control s42 on house documents padded to 40 pages (`XD=36 TOPK=40 DML=8192`, full 1,500 Q: eval_seq passes no row limit), then on `longdoc_text_1500` (`CML=1024 DML=5232 TOPK=1000`, longdoc's settings; uncompressed recorded 192266). `--time 37:40:00`. Expect ≈ 12.5 h.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 196320 | T | PENDING (held) | seed 43 finetune, 1 epoch | ≈ 2026-12-12 08:00 | mm_collator 8ca0cd51 vs s42's 12d80001: off-by-default option only (known_issues row 1) |
| 196321 | T_eval | PENDING (held, afterok 196320) | ctl s43 documents re-read + T s43 on 5 sets | ≈ 2026-12-12 14:00 | read md5 lines per set before pairing |
| 196322 | T_rows | PENDING (held) | T s42 + ctl s42 on 40-page house documents and long text | ≈ 2026-12-12 04:00 | decides nothing |
| 196288 | T_eval | closed | seed 42 gate read | — | verdict above |
| 195856 | T | closed | seed 42 finetune | — | model `expQ/longread/T_docpages_v1_s42/model` |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 | — | — |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, smoke, controls | — | — |

## Code versions: pair PER SET (law: same md5s)
- Today: eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007, mm_collator.py 8ca0cd51, paired_judge a3cc13b2, length_effect 2ef82f2c, eval_multi edab1109, eval_seq a0a2a212, ft_long f8f766d0, ft_mm_4b 4522a9fc, train.py c208fd69, mm_utils c3ddfd97, config_check 29ad1852; git b7054e9.
- Control s43's recorded sets 2-5 ran 09ae66f9 / ef3c2b35 (pair with T s43's sets 2-5); its documents set ran old code → T s43 documents pair with the re-read `ctl_P_s43_m2`.
- CODEREVIEW.md (2026-12-10) suggestions on eval_multi.sbatch are both already in the file: exit 1 when fewer sets judged than run (`NS` check), and a group-level `MNT=` is refused.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C, F | done | nothing |
| T seed 42 | read: Δ_drop +4.9 (bar met), documents guard −2.0 [−3.9, −0.1] (fails by the law's reading) | nothing until seed 43 |
| T seed 43 | training + eval chained | when 196321 ends: health (exit 0, all judged, 0 unparseable, at the cap < 5%, mems_used = audit, md5 per set), then on the frontend (stdlib, seconds; SAVE every output under `expQ/longread/length/T_s43_*`): `length_effect.py --strip_bucket --json …` (T s43 p40/p10 vs `ctl_P_s43/eval` p40/p10), `paired_judge.py --boot 10000` documents vs `ctl_P_s43_m2`, photos and text vs `ctl_P_s43`. Arm verdict per the law: PASS needs Δ_drop ≥ +3 with CI > 0 at both seeds AND no guard ≥ 1 pt with CI wholly below 0. If the documents guard fails again, the arm does not pass; whether it is "closed" or goes to the owner as a trade-off (long inputs +, short documents −) is an owner question (BLOCKED.md, end checkpoint per "Stop rule"). If Δ_drop misses at s43 by < 1 pt → PROMISING → mixed repeat is ONE owner question (18 GPU-h, outside the 90) |
| reported rows | 196322 running | read at the same wake: paired T vs control on 40-page house documents and long text; report beside the gate, decide nothing |

## Budget
- GPU-hours: 34.1 on 29 runs (`expmon campaign report`, includes 3 pending at 0). Projected: seed 43 ≈ 16 + its eval ≈ 6 + reported rows ≈ 12.5 → ≈ 69 of 90.
- **Cells: 29 of 30 used.** Cell 30 is the only spare (one node-fault relaunch). Any further cell → BLOCKED.md (law).

## Hand-offs / news
- Posted to qmem this wake (news n528078): arm T s42 result, control files unchanged.
- No hand-off open.

## Blockers / needs the owner
- None open now. Expected at the seed-43 wake: the law's end checkpoint (Stop rule), likely with a trade-off question if the documents guard fails again.
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; still excluded from this campaign's GPU cells.
