# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 09:51-10:15. Woken by: the wait ended (long-file health 195988 and arm T seed 42 training 195856 both left the queue). Outcome: arm C (yardstick at cap 512) is complete; arm T seed 42 trained one healthy epoch; its gate read 196288 runs (ends ≈ 16:00). Nothing launched. NEXT `wake-when job:196288 max 10h` + `full`.

## TL;DR — where this leaves the question
**Settled**
- Arm C yardstick at answer cap 512, house sets, n 1,500 per set, health PASS (all rows judged, 0 unparseable, answers at the cap ≤ 2 / 1,500) — health job 195859, closed:
  - control finetune s42 documents / photos / text .650 / .686 / .718 — job 195853, closed;
  - control finetune s43 .646 / .679 / .719 — job 195854, closed;
  - uncompressed decoder .824 / .707 / .807 — job 195855, closed.
- Arm C yardstick at answer cap 512, long-document sets (10 / 40 consecutive pages of one PDF), n 1,407 per file, health PASS (all judged, 0 unparseable, answers at the cap control s42 1.14% / 2.91%, s43 1.14% / 2.49%, uncompressed 0.57% / 1.00%, all < 5%, so no set moves to cap 1,024; `mems_used` = audit 1,689,350 / 6,757,206) — job 195988, closed:
  - control s42 .505 / .419 (40 − 10 pages = −8.6 pt) — job 195853; control s43 .514 / .444 (−7.0 pt) — job 195854; uncompressed .672 / .659 (−1.4 pt), recorded files 192287 / 192267.
- Cap 32 → 512, uncompressed decoder, house documents, paired (n 1,500, `scripts/paired_judge.py` a3cc13b2, run this wake on the frontend): .809 → .824 = +1.5 pt [+0.9, +2.2], 23 questions gained / 0 lost, exact McNemar p < .001, all on SlideVQA (+4.4 pt, 22 / 0). Files `expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520{,_mnt512}_mm_docqa_1500_1m.json` (195855 and the recorded cap-32 file). Controls move ≤ 0.2 pt (.649 → .650, .645 → .646; descriptive, not paired). Uncompressed lead on house documents +17.4 / +17.8 pt.
- Re-run check PASS: uncompressed decoder on the 10-page set at cap 512 reproduces recorded 192287 on 1,407 / 1,407 answers, judge .6724 both — job 195857, closed.
- Arm T seed 42 training health PASS — job 195856, closed: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, exit 0, 16:07 wall on homer-018; last-10 logged loss (steps 340-430) .399 vs control .392; config check 3 differences, 0 unexpected; slot histogram = audit 195788 (3,000 of 20,000 document rows = 15% at ≥ 1,198 slots, p50 2,395, max 4,843). Held-out loss .383 / .345 / .355 / .340 / .354 at 0.23 / 0.46 / 0.69 / 0.92 / 1.0 epoch.
- Arm F feasibility PASS — audit job 195788 (0 `<MEM>`-count errors on 3,000 long rows; slots p50 2,395, max 4,843; 0 prompts over 6,144; 200 / 200 untouched rows equal; gold depth 9.6-10.8% per tenth) and smoke 195790 (60,054 MiB peak, 130.5 s/step, no NaN; the law's "40-page rows first" was not run, owner accepted, REQUEST 2026-12-10 17:11).
- Δ_drop known-positive control PASS: arm U's D +.0284 / +.0334 recovered, n 1,407; self-pair exactly 0 — job 195792, closed.
- Plumbing: long-row build `data/longread_docpages_v1` (195787), launcher config check (195789), smoke build / audit (195785 / 195786), health wrapper smoke (195858); first three arm C launches died of node faults (195757-195762, 195767-195769).
- provisional: the 64 held-out rows are likely the same questions in arm T and the control: the split at `pisco/train.py:197` is unseeded, but `train.py:259` sets the numpy global seed to 42 before `main()` and HF datasets draws the split seed from it; both runs load 20,000 + 8,000 rows shuffled with seed 42. Not verified by listing the rows; decides nothing (loss is not the gate metric).

**Open, and running**
- Arm T seed 42 gate read — 196288 on homer-010, started 09:32, 0 `Error 802`. Group 1: control s42 house documents re-read at today's md5s (fresh dir `expQ/longread/ctl_P_s42_m2`), 1,220 / 1,500 rows at 09:52. Group 2: arm T s42 on the 5 sets of 195853 (documents, photos, text `CML=4096`, 10 and 40 pages `CML=1024 DML=5612 TOPK=1000`), `MNT=512 PX=1003520`. Health runs inside the cell. Ends ≈ 15:30-16:00 (limit 19:45).

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 196288 | T_eval | RUNNING | control s42 documents re-read + arm T s42 on 5 sets | ≈ 16:00 | md5s at set 1 = arm C sets 2-5 |
| 195856 | T | closed | arm T s42 finetune, 1 epoch | ended 09:32 | model `expQ/longread/T_docpages_v1_s42/model`; checkpoint-100 copy `expQ/longread/T_docpages_v1_s42_step100` |
| 195853, 195854 | C | closed | controls s42 / s43, 5 sets each | — | — |
| 195988, 195859 | C_health | closed | health long / house files | — | — |
| 195855, 195857 | C | closed | uncompressed house sets; re-run check | — | — |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, config check, smoke, Δ_drop control, health smoke | — | — |
| 195757-195762, 195767-195769 | C | closed | first 3 launches of arm C | — | node faults |

## Code versions: pair PER SET (law: same md5s)
- Arm C set 1 (house documents) of 195853 / 195854 / 195855 ran eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, mm_collator.py 12d80001; sets 2-5 (incl. 195853's set 5 regenerated 05:24) ran 09ae66f9 / ef3c2b35, judge 02bc8748, model.py 2a1cc007.
- 196288 set 1 printed 09ae66f9 / ef3c2b35 / 02bc8748 / 2a1cc007. So arm T's documents pair with group 1 (control documents re-read), and its other 4 sets pair with the recorded control files. Re-check the md5 lines at each arm-T set's start in the 196288 log before pairing.
- Arm T s42 trained with mm_collator 12d80001 loaded at 17:24 (before commit 251acd8); the change adds an off-by-default option only (known_issues row 1).

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | DONE | nothing |
| F. feasibility | PASSED | nothing |
| T. seed 42 | trained; gate read running (196288) | when 196288 ends: check its health line (exit 0, every set judged, 0 unparseable, at the cap < 5%, `mems_used` = audit), then read on the frontend (stdlib, seconds): `python3 -I scripts/longdoc/length_effect.py --strip_bucket` for Δ_drop (arm T p10/p40 vs control s42 p10/p40 under `expQ/longread/ctl_P_s42/eval/`), `scripts/paired_judge.py` for the 3 guards (documents vs `ctl_P_s42_m2`, photos and text vs `ctl_P_s42`); verdict 196288; docs/longread.md table 3; `expmon handoff tell` to qmem |
| T. seed 43 | waits for seed 42's Δ_drop | pre-authorised only if s42 Δ_drop ≥ +1.2 pt: `gpucap land a100 1`, `ft_long.sbatch 43` with 195856's exact flags (`--time 20:00:00`: law rule smoke 130.5 s/step × 437 × 1.25 = 19:48; seed 42 took 16:07) + chained eval_multi (afterok) with a fresh `ctl_P_s43_m2` for documents. At or below 0: the arm closes on one seed (law). Between 0 and +1.2: seed 43 is not launched (law); how the arm is closed (fail vs the law's "promising" rule) is decided at that wake against CAMPAIGN.md Decision gates |
| reported rows | after the gate is read | one eval_multi cell: arm T s42 and control s42 on `longdoc_text_1500` and on the held-out long rows (`XD=36 TOPK=40 DML>=6144` on house documents, known_issues row 2) |

## Budget
- GPU-hours: 28.8 on ended runs (`expmon campaign report`, SLURM accounting) + 196288 ≈ 6.5 running. Projected: seed 43 ≈ 16 + its eval ≈ 6.5 + reported rows ≈ 3 → ≈ 61 of 90.
- **Cells: 26 of 30 used.** Plan: 27 arm-T s43 finetune, 28 s43 eval_multi, 29 reported rows, 30 spare for one node-fault relaunch. Any further cell → BLOCKED.md (law).

## Hand-offs / news
- Posted to qmem this wake (news n5666f2): arm C long-document and house yardstick at cap 512, arm T s42 trained healthy.
- No hand-off open.

## Blockers / needs the owner
- None open. Still worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; they stay excluded from this campaign's GPU cells.
