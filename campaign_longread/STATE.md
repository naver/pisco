# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-11 02:21-02:45. Woken by: upstream commits + schedule (nothing failed). Outcome: arm T seed 42's checkpoint-100 saved before the trainer deletes it; arm T seed 42's evaluation chained to start when the training ends (196288, held until the tick commits); `scripts/longread/eval_multi.sbatch` patched per the code review. NEXT `wake-when job:195988,195856 max 10h` + `full`.

## TL;DR — where this leaves the question
**Settled**
- Arm C yardstick at answer cap 512, house sets, n 1,500 per set, health PASS (all rows judged, 0 unparseable, answers at the cap ≤ 2 / 1,500) — job 195859, closed:
  - control finetune s42 documents / photos / text .650 / .686 / .718 — job 195853 (sets 1-3);
  - control finetune s43 .646 / .679 / .719 — job 195854 (sets 1-3);
  - uncompressed decoder .824 / .707 / .807 — job 195855, closed.
  - Cap 32 → 512 moves the controls by ≤ 0.2 pt (documents .649 → .650, .645 → .646; recorded cap-32 files `expQ/rebuild/ft_P_s4{2,3}/eval/`) and the uncompressed decoder's documents by +1.5 pt (.809 → .824). Uncompressed lead on documents: +17.4 / +17.8 pt. Descriptive only, no paired test.
- Re-run check PASS: uncompressed decoder on the 10-page set at cap 512 reproduces recorded 192287 on 1,407 / 1,407 answers (bar ≥ 1,400), judge .6724 both — job 195857, closed. So the recorded uncompressed long files (p10 .672 192287, p40 .659 192267) are the gate's reference.
- Arm F feasibility: F1 (CPU audit) PASSES on all 3,000 long rows + 200 untouched rows: 0 `<MEM>`-count errors; slots per long row p50 2,395, max 4,843 (1,198 / 2,396 / 4,791 at 10 / 20 / 40 pages); longest decoder prompt 5,134, 0 over 6,144; untouched rows equal 200 / 200; gold-page depth 9.6-10.8% per tenth — job 195788, closed.
- Δ_drop known-positive control PASSES: arm U's D +.0284 (s42) / +.0334 (s43) recovered, n 1,407; self-pair exactly 0 — job 195792, closed.
- Health wrapper `scripts/longread/health.sbatch` (2f565900): smoke PASS (195858); wait-for-marker branch ran for real in 195859.
- Earlier plumbing: long-row build `data/longread_docpages_v1` (195787), launcher config check 3 allowed differences / 0 unexpected (195789), smoke build / audit (195785 / 195786); arm C's first three launches died of node faults (195757-195762, 195767-195769).
- provisional: F2 (20-step smoke = 1,280 rows = 0.046 epoch) on the real row mix: config check 0 unexpected, peak 60,054 MiB on one A100 80 GB, loss .555 / .522, eval loss .481, no NaN, 130.5 s/step — job 195790. Provisional because the law's "40-page rows first" was not run (owner accepted, REQUEST 2026-12-10 17:11). The full run has now trained 0.55 epoch on the shuffled mix (≈ 550 of the 1,000 forty-page rows) with no OOM.
- provisional: whether arm T sees the same 64 held-out rows as the control is not shown (split at `pisco/train.py:197` takes no seed). Decides nothing; it also means the held-out eval-loss comparison below is not paired.

**Open, and running**
- provisional: arm C long-document files, preview health on the frontend (`cell_health.py`, unedited; the official health is 195988): control s43 10 / 40 pages .514 / .444, at the cap 1.1% / 2.5%; control s42 10 pages .505, at the cap 1.1%; uncompressed 10 / 40 pages .672 / .659, at the cap 0.6% / 1.0%. All 1,407 / 1,407 judged, 0 unparseable, `mems_used` = the audit's prediction (1,689,350 / 6,757,206). So no set moves to cap 1,024 (law: it moves only if the uncompressed file caps on ≥ 5%).
- Arm C control s42, 40-page set — 195853 on homer-010: preempted twice on gpu-be (19:15 on homer-016, 00:07 on homer-010), requeued; sets 1-4 were reused by `eval_mm_4b.sh`'s per-set resume, the 40-page set restarted 02:05 at 8.2 s per row → ends ≈ 05:40.
- Arm C health of the 6 long files — 195988 PENDING (afterany 195853, 195854).
- provisional: arm T seed 42 full finetune — 195856 on homer-018: step 241 / 437 at 02:22 = 15,400 of 28,000 rows (0.55 epoch), 134 s per step on average → ends ≈ 09:20 (limit 20 h, margin ≈ 2 h). 0 NaN. Train loss at step 200 .412 vs the control's .410; held-out eval loss .383 / .345 at 0.23 / 0.46 epoch vs the control's .365 / .360. Not comparable as a gate: the arm trains on a different row mix (10.7% long rows) and possibly other held-out rows; loss is not the gate metric. It only shows the run is not diverging.
- Arm T seed 42 evaluation — 196288, held until the tick commits this wake's patch, then waits on 195856 (afterok). One cell, two groups: (1) control s42 house documents re-read at today's code md5s in the fresh dir `expQ/longread/ctl_P_s42_m2/model` (symlink to `expQ/rebuild/ft_P_s42/model`), because the recorded documents file ran the pre-251acd8 code; (2) arm T s42 on 195853's exact 5 sets (documents, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` 10 and 40 pages). `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`, exclude `homer-[005-009],homer-[011-014],homer-017,homer-019`, `--time 19:45:00` = 3 × (6:02 measured: 195854's per-set walls 26 + 22 + 16 min, 1:13 + 3:17, + control documents 26 min, + 0:30). Health runs inside the cell. Ends ≈ 09:20 + queue + 6 h.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195853 | C | RUNNING (3rd attempt) | control s42, 40-page set | ≈ 05:40 | sets 1-4 done |
| 195854 | C | COMPLETED 0:0 (1 requeue) | control s43, all 5 sets | ended 00:40 | verdict after 195988 |
| 195988 | C_health | PENDING | health of the 6 long files | minutes after 195853 | afterany; WAIT_MIN 5 |
| 195856 | T | RUNNING | `ft_long.sbatch 42` full run | ≈ 09:20 | checkpoint-100 copied |
| 196288 | T_eval | PENDING (held, then afterok 195856) | eval_multi: control s42 documents re-read + arm T s42 on 5 sets | ≈ 16:00+ | new this wake |
| 195855, 195857, 195859 | C | closed | uncompressed house sets; re-run check; house health | — | — |
| 195785-195792, 195858 | F, T_ctl, C_health | closed | builds, audits, config check, smoke, Δ_drop control, health smoke | — | — |
| 195757-195762, 195767-195769 | C | closed | first 3 launches of arm C | — | node faults |

## Code versions: pair PER SET (law: same md5s)
- Arm C set 1 (house documents) of 195853 / 195854 / 195855 ran eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, mm_collator.py 12d80001; sets 2-5 ran 09ae66f9 / ef3c2b35 / 8ca0cd51. judge 02bc8748, paired_judge a3cc13b2, model.py 2a1cc007 unchanged.
- Code now (02:30, git c7337ac): 09ae66f9 / ef3c2b35 / 8ca0cd51, mm_utils c3ddfd97, train c208fd69 — unchanged since 2026-12-10 17:45. So in 196288 arm T's documents pair with group 1 (control documents re-read), and its other 4 sets pair with the recorded control files. Re-check the md5 lines at each set's start in the 196288 log before pairing.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | house half done; long half: 5 of 6 files ready | when 195988 ends: verdicts 195853 / 195854 / 195988 (each long file all rows judged, 0 unparseable, at the cap < 5%, `mems_used` = p10 1,689,350 / p40 6,757,206); long rows of the yardstick table in `docs/longread.md`; `expmon handoff tell` the long-document yardstick to qmem |
| F. feasibility | PASSED | nothing |
| T. seed 42 | training; eval chained | (1) when 195856 ends: health (437 / 437 steps = 28,000 rows = 1 epoch, no NaN, last-10 loss vs control .392, config check 0 unexpected, slot histogram = audit 195788), verdict; check 196288 left the hold and, once it starts, its log has no `Error 802` and the GPU is used. (2) when 196288 ends: read on the frontend (stdlib, seconds): `scripts/longdoc/length_effect.py --strip_bucket` for Δ_drop (arm T p10/p40 vs control s42 p10/p40), `scripts/paired_judge.py` for the 3 guards (documents vs `ctl_P_s42_m2`, photos and text vs the recorded control files); docs/longread.md table 2 |
| T. seed 43 | waits for seed 42's Δ_drop | pre-authorised only if s42 Δ_drop ≥ +1.2 pt: `ft_long.sbatch 43` + chained eval_multi with `ctl_P_s43_m2` |
| reported rows | after the gate is read | one eval_multi cell: arm T s42 and control s42 on `longdoc_text_1500` and on the held-out long rows (`XD=36 TOPK=40 DML>=6144` on house documents, known_issues row 2) |

## Budget
- GPU-hours: 18.6 on ended runs (`expmon campaign report`) + running ≈ 9.1 (arm T s42) + ≈ 6.3 (195853's two preempted attempts and current one, not yet counted) ≈ 34. Arm C alone ≈ 19 against its 15 line (two gpu-be preemptions of 195853 cost ≈ 3.5 h); the slack (22) absorbs it. Projected: arm T s42 +8.5 → eval +6.5 → s43 17.5 + 6.5 → reported rows ≈ 3 → ≈ 76 of 90.
- **Cells: 26 of 30 used** (196288 this wake). Plan: 27 arm-T s43 finetune, 28 s43 eval_multi, 29 reported rows, 30 spare for one node-fault relaunch. Any further cell → BLOCKED.md (law).
- Efficiency line "11.3 h (48%) waiting for the owner": that was the owner checkpoint before arm T (released 2026-12-10 17:11); no owner question is open now.

## Patch this wake (scripts/longread/eval_multi.sbatch, 5 lines changed ≤ CAMP_PATCH_LINES 40; md5 28a36f69 → edab1109)
- From CODEREVIEW.md (2026-12-10 18:51), both suggestions: (1) the job exits 1 when fewer files were judged by this job than sets were asked (a failed judge used to leave health silently short); (2) MNT must be set for the job and a group's `MNT=` token is refused, so health reads every file at the cap it ran with.
- Invariant: `bash -n` OK. Stub test on the frontend (`EVAL_SEQ=` stub copying a real judged file and writing the `.done/<file>.local.judge` markers): A) 2 groups / 3 sets all judged → 3 files to `cell_health.py`, exit 0 (first time the marker collection + health step ran); B) 1 of 2 sets judged → "only 1 of 2 sets judged by this job", exit 1; C) MNT unset → refused before any group; D) `MNT=1024` in a group → that group refused, exit 2. The test's `expQ/longread/health_multi_local.json` was deleted; `/tmp/emt` left (the safety check refused `rm -r` of the shell's cwd).

## Submissions this wake (1 of 3)
- 196288: `scripts/longread/eval_multi.sbatch`, stage T_eval, parent 195856, `--dependency afterok:195856 --after-commit` (line above).

## Hand-offs / news
- No hand-off open. Nothing settled this wake, so no news posted to qmem (it depends on this campaign); the long-document yardstick goes out after 195988.

## Blockers / needs the owner
- None open. Still worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; they stay excluded from this campaign's GPU cells.
