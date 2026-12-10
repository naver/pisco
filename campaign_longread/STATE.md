# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 18:51-19:15. Woken by: the end of the re-run check (195857) and the house-file health (195859). Outcome: arm C's house half is done and healthy; re-run check passes; hand-off 183140 to qcomp closed; health of the long-document files chained (195988); new launcher `scripts/longread/eval_multi.sbatch` written for tomorrow's arm-T eval (saves cells). NEXT `wake-when job:195988 max 7h` + `full`.

## TL;DR — where this leaves the question
**Settled**
- Arm C yardstick at answer cap 512, house sets, n 1,500 per set, health PASS (all rows judged, 0 unparseable, answers at the cap ≤ 2 / 1,500) — job 195859, closed:
  - control finetune s42 documents / photos / text .650 / .686 / .718 — job 195853 (sets 1-3);
  - control finetune s43 .646 / .679 / .719 — job 195854 (sets 1-3);
  - uncompressed decoder .824 / .707 / .807 — job 195855, closed.
  - Cap 32 → 512 moves the controls by ≤ 0.2 pt (documents .649 → .650, .645 → .646; recorded cap-32 files `expQ/rebuild/ft_P_s4{2,3}/eval/`) and the uncompressed decoder's documents by +1.5 pt (.809 → .824). Uncompressed lead on documents: +17.4 / +17.8 pt.
- Re-run check PASS: uncompressed decoder on the 10-page set at cap 512 reproduces recorded 192287 on 1,407 / 1,407 answers (bar ≥ 1,400), judge .6724 both — job 195857, closed. So the recorded uncompressed long files (p10 .672 192287, p40 .659 192267) are the gate's reference.
- Arm F feasibility: F1 (CPU audit) PASSES on all 3,000 long rows + 200 untouched rows: 0 `<MEM>`-count errors; slots per long row p50 2,395, max 4,843 (1,198 / 2,396 / 4,791 at 10 / 20 / 40 pages); longest decoder prompt 5,134, 0 over 6,144; untouched rows equal 200 / 200; gold-page depth 9.6-10.8% per tenth — job 195788, closed.
- Δ_drop known-positive control PASSES: arm U's D +.0284 (s42) / +.0334 (s43) recovered, n 1,407; self-pair exactly 0 — job 195792, closed.
- Health wrapper `scripts/longread/health.sbatch` (2f565900): smoke PASS (195858); its wait-for-marker branch ran for real in 195859 (started 18:22:31, waited for the controls' text markers 18:30:00 / 18:30:31, ended 18:30:34).
- Earlier plumbing: long-row build `data/longread_docpages_v1` (195787), launcher config check 3 allowed differences / 0 unexpected (195789), smoke build / audit (195785 / 195786); arm C's first three launches died of node faults (195757-195762, 195767-195769).
- provisional: F2 (20-step smoke = 1,280 rows = 0.046 epoch) on the real row mix: config check 0 unexpected, peak 60,054 MiB on one A100 80 GB, loss .555 / .522, eval loss .481, no NaN, 130.5 s/step — job 195790. Provisional because the law's "40-page rows first" was not run (owner accepted, REQUEST 2026-12-10 17:11). The full run sees all 1,000 forty-page rows and will settle the memory question.
- provisional: whether arm T sees the same 64 held-out rows as the control is not shown (split at `pisco/train.py:197` takes no seed). Decides nothing.

**Open, and running**
- Arm C long-document sets, control s42 — 195853 on homer-016: 10-page set at row 430 / 1,407 at 18:5x (3.1 s per row), then 40 pages. Ends ≈ 23:30-01:00.
- Arm C long-document sets, control s43 — 195854 on homer-016: row 410 / 1,407, same pace.
- Arm C health of the 6 long files — 195988 PENDING (afterany 195853, 195854): the 4 control files + uncompressed p10 (192287) and p40 (192267).
- Arm T seed 42 full finetune — 195856 on homer-018: step 36 / 437 at 18:5x = 2,300 of 28,000 rows (0.08 epoch). Measured 144 s per step (smoke: 130.5) → 437 steps = 17.5 h, ends ≈ 2026-12-11 11:00, under its 20 h limit (margin 2.5 h). Loss .620 / .531 / .429 at 0.023 / 0.046 / 0.069 epoch vs the control .575 / .535 / .431: on track with the control.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195853 | C | RUNNING | control s42, sets 4-5 (10 / 40 pages), cap 512 | ≈ 23:30-01:00 | sets 1-3 done and healthy |
| 195854 | C | RUNNING | control s43, sets 4-5 | same | sets 1-3 done and healthy |
| 195988 | C_health | PENDING | health of the 6 long files | minutes after 195853 + 195854 | afterany; WAIT_MIN 5, `--time 0:30:00` |
| 195856 | T | RUNNING | `ft_long.sbatch 42` full run | ≈ 2026-12-11 11:00 | `-p gpu -C gpu_a100 -c 8 --mem 66G --time 20:00:00` |
| 195855, 195857, 195859 | C | COMPLETED, closed | uncompressed house sets; re-run check; house health | — | verdicts this wake |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, config check, smoke, Δ_drop control, health smoke | — | — |
| 195757-195762, 195767-195769 | C | closed | first 3 launches of arm C | — | node faults |

## Code versions: pair PER SET (law: same md5s)
- The `compress_query` edit (commit 251acd8, pisco chat) landed 17:28 while arm C ran. `eval_seq` loads the code at each set's start, so: set 1 (house documents) of 195853 / 195854 / 195855 ran eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, mm_collator.py 12d80001; sets 2-5 (photos, text, 10 and 40 pages) ran 09ae66f9 / ef3c2b35 / 8ca0cd51. judge 02bc8748, paired_judge a3cc13b2, model.py 2a1cc007 unchanged.
- Code now (19:05, git 59be306): 09ae66f9 / ef3c2b35 / 8ca0cd51. So arm T's documents guard does NOT pair with the control's recorded documents file. Fix (known_issues.md row 1, rewritten this wake): tomorrow's eval cell also re-reads the control's documents set at the arm's md5s, in a fresh cell dir `expQ/longread/ctl_P_s42_m2/model` (symlink to `expQ/rebuild/ft_P_s42/model`), never over the recorded file. ≈ 30 GPU-min. If the code changes again before the arm-T eval, every control set whose md5s differ goes into that cell too.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | house half done; long half running | when 195988 ends: each of the 6 long files all rows judged, 0 unparseable, answers at the cap < 5%, `mems_used` = p10 1,689,350 / p40 6,757,206 for the 4 control files; verdicts 195853 / 195854 / 195988; long rows of the yardstick table in `docs/longread.md`. A long file ≥ 5% at the cap → that set moves to `MNT=1024` for every cell before arm T is read (law) |
| F. feasibility | PASSED | nothing |
| T. seed 42 | training | (1) at the 195988 wake (≈ 01:00), and in any case before step 300 (≈ 05:25; `save_total_limit 2` deletes checkpoint-100 then): copy `expQ/longread/T_docpages_v1_s42/checkpoint-100` without `optimizer.pt`, `scheduler.pt`, `training_args.bin` to `expQ/longread/T_docpages_v1_s42_step100/checkpoint-100` (`diff -rq` shows only those 3); loss probe beside the control's curve. (2) at the end (≈ 11:00): health (437 / 437, no NaN, last-10 loss vs control .392, config check, slot histogram = audit 195788), then ONE eval cell `scripts/longread/eval_multi.sbatch`: group `expQ/longread/ctl_P_s42_m2/model pisco <documents>` :: group `expQ/longread/T_docpages_v1_s42/model pisco` + the 5 sets with 195853's exact argv (documents, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` p10, p40), env `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`, exclude `homer-[005-009],homer-[011-014],homer-017,homer-019`, `--time` = 3 × (195853's measured wall + 30 min). (3) the read on the frontend (stdlib, seconds): `length_effect.py --strip_bucket` for Δ_drop, `paired_judge.py` for the 3 guards |
| T. seed 43 | waits for seed 42's Δ_drop | pre-authorised only if s42 Δ_drop ≥ +1.2 pt; same eval_multi shape with `ctl_P_s43_m2` |
| reported rows | after the gate is read | one eval_multi cell: arm T s42 and control s42 on `longdoc_text_1500` and on the held-out long rows (`XD=36 TOPK=40 DML>=6144` on house documents, known_issues row 2) |

## Budget
- GPU-hours: ≈ 2.3 before 17:21 + arm C 4th launch (3 cells ≈ 1.0 h each on house sets so far + long sets running) + re-run 1.3 + arm T s42 ≈ 1.6 so far. Planned: arm C long sets ≈ 2 × 4.5 h, arm T s42 17.5 h. Inside 90.
- **Cells: 25 of 30 used** (195988 this wake). Plan: 26 arm-T s42 eval_multi (with control documents re-read + health inside), 27 arm-T s43 finetune, 28 s43 eval_multi, 29 reported rows (both models, one eval_multi), 30 spare for a node-fault relaunch. Reads run on the frontend (stdlib python on small JSON). Any further cell → BLOCKED.md (law).

## Patch this wake (scripts/longread/, 28 new lines ≤ CAMP_PATCH_LINES 40)
- New `scripts/longread/eval_multi.sbatch` (md5 28a36f69, `bash -n` OK): groups split by `::`, each runs `scripts/longdoc/eval_seq.sbatch` unchanged in its own bash, then `cell_health.py` (unedited) on every file the job judged (its `.done/<file>.<JID>.judge` markers, eval dirs deduplicated). Stub test on the frontend (`EVAL_SEQ=` a stub that echoes): 3 groups split right, `KEY=VAL` passed only to its group, env `MNT` reaches every group, a failing group's code and a malformed group (code 2) are returned. Not yet exercised: the marker collection and health step (the first real cell exercises them; health.sbatch already runs the same `cell_health.py` call).

## Submissions this wake (1 of 3)
- 195988: `scripts/longread/health.sbatch` on the 6 long files, `-p gpu-be --exclude='homer-[005-009]' --time 0:30:00 --dependency afterany:195853:195854 --env WAIT_MIN=5`.

## Hand-offs / news
- 183140 (qcomp needed the 9 house files): closed with the numbers.
- News posted (qmem depends on this campaign): the house-set yardstick at cap 512 and the re-run check.

## Blockers / needs the owner
- None open. Still worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; they stay excluded from this campaign's GPU cells.
