# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-14 17:51-18:10. Woken by: owner REQUEST + GATE (2026-12-14 17:36, pisco chat, "as recommended" to both BLOCKED.md questions). Executed the REQUEST: launched the ONE mixed-documents evaluation job (cell 31 of 31) and recorded the owner's end-checkpoint answer (option A); the close-out waits for that job, as the owner asked. REQUEST and the answered BLOCKED.md deleted. NEXT `wake-when job:198495`.

## Owner's answers (REQUEST 2026-12-14 17:36, executed this wake)
1. Mixed-documents read: **yes** (`CAMP_MAX_CELLS` raised 30 → 31 by the owner's chat). Done: job 198495 launched (below). "Run it BEFORE closing."
2. End checkpoint: **option A** — close arm T as "not passed, a trade-off" (long-input bar met at both seeds, house-documents guard fails at seed 42); both models stay on disk (`expQ/longread/T_docpages_v1_s4{2,3}/model`) and are listed as a long-document option. **Close AFTER the mixed read is in.** Not yet done: see "Next" below.

## TL;DR — where this leaves the question
**Settled**
- **Arm T gate, both seeds: does not pass** (owner confirmed the reading, option A). The Δ_drop bar (≥ +3 pt, CI > 0) is met at both seeds (+4.9 / +4.2); the house-documents guard fails at seed 42 (CI wholly below 0) and holds just at seed 43, with the same size of loss (−2.0 / −1.9). Not PROMISING (the gain clears the noise band), so no mixed repeat. Jobs 196288 / 196321.
- Arm T seed 43 gate read (cap 512, PX 1,003,520, paired per question) — job 196321, closed:
  - Δ_drop = (T p40 − T p10) − (control s43 re-read p40 − p10) = **+4.2 pt [+1.6, +6.7]**, sign 172 / 119, p = .0023, n 1,407 (`expQ/longread/length/T_s43_Ddrop_judge.{json,txt}`, length_effect.py 2ef82f2c `--strip_bucket`). T p10 .521 / p40 .484 (drop −3.7 pt) vs control `ctl_P_s43_m2` .523 / .444 (−7.9 pt). Per size: p40 +4.0 [+1.9, +6.0] (139 / 83, p .0002), p10 −0.2 [−2.3, +1.9] (107 / 110).
  - Guards vs `ctl_P_s43_m2` (paired_judge.py b1b5135d, 10,000 resamples, `T_s43_guard_{docs,photos,text}.txt`): house documents .627 vs .646 = **−1.9 [−4.1, +0.3]**, McNemar 119 / 147 p .098 (slidevqa −4.2 [−7.2, −1.2] p .009) → held by the law's reading; photos .675 vs .679 = −0.5 [−2.1, +1.1]; text .715 vs .717 = −0.2 [−1.6, +1.2].
  - Health: COMPLETED 0:0 5:54:31 homer-018, 6 / 6 sets rc 0, every row judged, 0 unparseable, answers at the cap ≤ 2.35%, `mems_used` = audit 1,689,350 / 6,757,206; md5 b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 on every set of both sides.
  - Sensitivity, decides nothing (pre-merge md5, not a legal pair): against the recorded control `ctl_P_s43` Δ_drop = +3.3 [+0.7, +5.9], p .014.
- Arm T seed 42 gate read — job 196288, closed: Δ_drop **+4.9 pt [+2.3, +7.5]**, sign 190 / 125, p .0003, n 1,407; T .525 / .488 vs control .505 / .419. Guards: house documents vs the re-read control `ctl_P_s42_m2` .630 vs .650 = **−2.0 [−3.9, −0.1]** McNemar 99 / 129 p .055 → FAILS by the law's reading; photos and text vs the **recorded** control `ctl_P_s42` (same md5s as T s42, both pre-merge): photos .677 vs .686 = −0.9 [−2.3, +0.6], text .703 vs .718 = −1.5 [−3.1, +0.1], held (`T_s42_guard_*.txt`).
- Arm T training health PASS at both seeds: seed 43 job 196320, closed (437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, 16:16:35 homer-007, last-10 loss .4045 vs control .400, config check 3 differences 0 unexpected, held-out loss .320 at the end); seed 42 job 195856, closed (16:07, last-10 .399 vs .392).
- Control s43 re-read at the post-merge code — job 196490, closed: photos .679 / text .717 / 10 pages .523 / 40 pages .444, health OK. Versus the recorded `ctl_P_s43` files: 40 pages 1,407 / 1,407 and documents 1,500 / 1,500 identical answers; 10 pages 1,060 / 1,407 (+0.9 [−0.3, +2.2], 47 / 34); photos 1,318 / 1,500 (.679 both); text 1,427 / 1,500 (.717 vs .719). Cause not isolated (known_issues row).
- Arm C yardstick at cap 512, house sets n 1,500, health PASS — health job 195859: control s42 .650 / .686 / .718, control s43 .646 / .679 / .719, uncompressed .824 / .707 / .807 (documents / photos / text).
- Arm C long-document sets n 1,407, health PASS — job 195988: control s42 .505 / .419, s43 .514 / .444, uncompressed .672 / .659 (10 / 40 pages).
- Re-run check PASS (1,407 / 1,407) — job 195857. Arm F feasibility PASS — 195788 / 195790. Δ_drop known-positive control PASS — 195792.
- provisional (descriptive rows, decide nothing; numbers match the files, but the seed-42 house-documents generation md5s survive only in a wake note because the job log was overwritten on restart) — job 196322: house documents padded to 40 pages .604 vs .601 = +0.3 [−1.7, +2.3] (both 09ae66f9); long text n 2,246 .401 vs .415 = −1.4 [−2.8, +0.0], by length 4k −3.3 [−5.8, −0.8], 8k −3.1 [−5.7, −0.5], 16k −2.0 [−4.9, +0.9], 32k +5.1 [+1.2, +9.0] (both b46cb720); uncompressed long text .594 (recorded file 192266, cap 512).
- provisional (decides nothing): cap 32 → 512, uncompressed decoder, house documents, n 1,500: .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost (the cap-32 file has no job marker or md5; `expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`).
- provisional (descriptive, not a gate, no test run): the house-documents losses overlap across seeds (32 questions lost at both seeds vs 12.6 expected if independent; 129 / 147 lost per seed; the two seeds are measured against different controls, `ctl_P_s42_m2` / `ctl_P_s43_m2`).

**Open, and running**
- Mixed-documents descriptive row (decides nothing) — job 198495, RUNNING on homer-010 (booted 2026-12-07) since ~18:05; log checked: A100 visible (no Error 802), set-1 md5s b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 as recorded: arm T seed 42 and its control s42 on `longdoc_mixed_1500_m10` then `_m40` (1,407 questions each; each page is text or image), both models in one job on one node.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 198495 | T_rows | RUNNING homer-010 | mixed documents, T s42 + control s42 (`ctl_P_s42_m2`), m10 + m40 | ≈ 8.2 h once it starts (limit 24:43) | owner REQUEST c6225a; cell 31 of 31 |
| 196320 | T | closed | seed 43 finetune, 1 epoch | — | model `expQ/longread/T_docpages_v1_s43/model` |
| 196321 / 196490 | T_eval | closed | seed 43 gate read / control s43 re-read | — | — |
| 196322 | T_rows | closed | descriptive rows, seed 42 | — | decides nothing |
| 196288 / 195856 | T | closed | seed 42 gate read / finetune | — | model `expQ/longread/T_docpages_v1_s42/model` |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 | — | — |
| 195785-195792 | F, T_ctl | closed | builds, audits, smoke, controls | — | — |

**Launch of 198495** (for the reader of its files): `scripts/longread/eval_multi.sbatch` with two groups, `<model> pisco CML=1024 DML=15672 TOPK=1000 longdoc_mixed_1500_m10 longdoc_mixed_1500_m40` for T s42 then `ctl_P_s42_m2`; env `MNT=512 PX=1003520`; `-p gpu-be --exclude=homer-[005-009],homer-[011-014],homer-017,homer-019`; `--time 24:43:00` = (1:11:51 + 2:55:10, longdoc cells 192357 / 192325) × 2 models × 3; default `--mem 16G` (192325 MaxRSS 9.8 GB × 1.5). Settings copied from 192357 / 192325 (`DML=15672`: the m40 prompt reaches 15,416 slots, `docs/longdoc_diagnosis.md:296`; the 5,612 used for the page sets would have refused rows). Run row: 15 args, stage T_rows, parent 196288. md5s at launch: eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, eval_seq a0a2a212, eval_multi edab1109, length_effect 2ef82f2c, cell_health 981c0764; git 54b63c2. Allowed nodes (010, 016, 018, 020) were all booted 2026-12-07 (no Error-802 window).

## Code versions: pair PER SET (law: same md5s)
- Before the merge (seed 42, its control, all arm-C files, both 40-page-padded house documents files of 196322): eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007, mm_collator.py 8ca0cd51.
- Since merge 9ac6bf7 (2026-12-11 19:53; seed 43, its re-read control, both long-text files of 196322, and 198495): eval_mm_4b.sh b46cb720, mm_collator.py 5a8bb256, paired_judge b1b5135d; the others unchanged. Both sides of 198495 run at these md5s in one job, so they pair.

## Next (the wake after 198495 ends)
1. Health of 198495: `sacct` state + exit, `expQ/longread/health_multi_198495.json` (4 files, all rows judged, 0 unparseable, under 5% at the cap, `mems_used` = the audit's mixed prediction), md5 lines per set in `expQ/longread/eval_multi_198495.out`; if it started on a node, its log must not show `Error 802`.
2. Read (decides nothing): `length_effect.py --strip_bucket --json expQ/longread/length/T_s42_mixed_Ddrop.json +<T m40> -<T m10> -<ctl m40> +<ctl m10>` (copy the term order from `T_s42_Ddrop_judge.json`), and `paired_judge.py` T vs control at m10 and at m40 (`T_s42_mixed_m{10,40}_vs_ctl.txt`). Uncompressed on the same questions: mixed .654 / .631 (192289 / 192268).
3. `expmon verdict 198495 closed "<health + numbers>"`.
4. Close-out (owner option A): rewrite `docs/longread.md` (final verdict "not passed, a trade-off", the mixed row, the two models listed as a long-document option); `expmon handoff add --to pisco "list the long-input finetunes expQ/longread/T_docpages_v1_s4{2,3}/model on the HANDOFF.md board as a long-document option" --detail "<numbers>"`; `expmon handoff tell` to firstshot / qmem; `expmon display --exp longread`; `expmon campaign report`; `expmon campaign retro` + Lessons in RETRO.md; `expmon gripe -c retro "RETRO longread: …"`; NEXT `done`; last act `expmon campaign standby "<why>"`.

## Budget
- GPU-hours: 62.4 of 90 on 30 ended runs; 198495 adds ≈ 8.2 → ≈ 70.6.
- **Cells: 31 of 31 used** (198495 is the last).

## Hand-offs / news
- Posted news n6d4831 to qmem / firstshot / instr (gate result, control s43 re-read files). News from instr (2026-12-14): closed, a fixed instruction does not help; nothing for this campaign.
- No hand-off open.

## Notes
- Both code-review suggestions on `scripts/longread/eval_multi.sbatch` (CODEREVIEW.md 2026-12-10) are already in the script: a group carrying `MNT=` is refused and the job needs `MNT` set; the job exits 1 when fewer files were judged than sets were asked (`NS` count).
- Gripe +1 be8057a1: `expmon display --exp longread` prints "0 table rows … from 0 runs" while the page holds 31 grid rows; `expmon results` fails headless (`pixi` not on PATH).
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; still excluded from this campaign's GPU cells (homer-011 now IDLE+DRAIN).
