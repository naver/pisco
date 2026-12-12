# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-12 13:51-14:20. Woken by: `wake-when job:196321,196490` met (both COMPLETED 0:0; 196320 and 196322 also COMPLETED 0:0). Read the arm-T gate at seed 43 and the descriptive rows, recorded 4 verdicts, rewrote `docs/longread.md`, refreshed the display page, posted the result to qmem / firstshot / instr (news n6d4831), wrote the owner's end checkpoint (BLOCKED.md, 2 questions). Nothing launched (cells 30 / 30). NEXT `waiting-owner`.

## TL;DR — where this leaves the question
**Settled**
- Arm T seed 43 gate read (cap 512, PX 1,003,520, paired per question) — job 196321, closed:
  - Δ_drop = (T p40 − T p10) − (control s43 re-read p40 − p10) = **+4.2 pt [+1.6, +6.7]**, sign 172 / 119, p = .0023, n 1,407 (`expQ/longread/length/T_s43_Ddrop_judge.{json,txt}`, length_effect.py 2ef82f2c `--strip_bucket`). T p10 .521 / p40 .484 (drop −3.7 pt) vs control `ctl_P_s43_m2` .523 / .444 (−7.9 pt). Per size: p40 +4.0 [+1.9, +6.0] (139 / 83, p .0002), p10 −0.2 [−2.3, +1.9] (107 / 110).
  - Guards vs `ctl_P_s43_m2` (paired_judge.py b1b5135d, 10,000 resamples, `T_s43_guard_{docs,photos,text}.txt`): house documents .627 vs .646 = **−1.9 [−4.1, +0.3]**, McNemar 119 / 147 p .098 (slidevqa −4.2 [−7.2, −1.2] p .009, infovqa −1.0, mpdocvqa −0.4) → held by the law's reading (CI not wholly below 0); photos .675 vs .679 = −0.5 [−2.1, +1.1]; text .715 vs .717 = −0.2 [−1.6, +1.2].
  - Health: COMPLETED 0:0 5:54:31 homer-018, 6 / 6 sets rc 0, every row judged, 0 unparseable, answers at the cap ≤ 2.35%, `mems_used` = audit 1,689,350 / 6,757,206; md5 b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 on every set of both sides (`health_multi_196321.json`, `health_multi_196490.json`).
  - Sensitivity, decides nothing (pre-merge md5, not a legal pair): against the recorded control `ctl_P_s43` Δ_drop = +3.3 [+0.7, +5.9], p .014 (`T_s43_Ddrop_vs_recorded_ctl_SENSITIVITY.txt`).
- Arm T seed 42 gate read — job 196288, closed: Δ_drop **+4.9 pt [+2.3, +7.5]**, sign 190 / 125, p .0003, n 1,407; T .525 / .488 vs control .505 / .419. Guards vs `ctl_P_s42_m2`: house documents .630 vs .650 = **−2.0 [−3.9, −0.1]** McNemar 99 / 129 p .055 → FAILS by the law's reading; photos −0.9 [−2.3, +0.6], text −1.5 [−3.1, +0.1] held.
- **Arm T gate, both seeds: does not pass.** The Δ_drop bar (≥ +3 pt, CI > 0) is met at both seeds (+4.9 / +4.2); the documents guard fails at seed 42 (CI wholly below 0) and holds just at seed 43, with the same size of loss (−2.0 / −1.9). Not PROMISING (the gain clears the noise band), so no mixed repeat. Closing it is the owner's end checkpoint (BLOCKED.md).
- Arm T training health PASS at both seeds: seed 43 job 196320, closed (437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, 16:16:35 homer-007, last-10 loss .4045 vs control .400, config check 3 differences 0 unexpected, held-out loss .320 at the end); seed 42 job 195856, closed (16:07, last-10 .399 vs .392).
- Control s43 re-read at the post-merge code — job 196490, closed: photos .679 / text .717 / 10 pages .523 / 40 pages .444, health OK. Versus the recorded `ctl_P_s43` files: 40 pages 1,407 / 1,407 and documents 1,500 / 1,500 identical answers; 10 pages 1,060 / 1,407 (+0.9 [−0.3, +2.2], 47 / 34); photos 1,318 / 1,500 (.679 both); text 1,427 / 1,500 (.717 vs .719). Cause not isolated (known_issues row).
- Descriptive rows, seed 42 vs control s42, decide nothing — job 196322, closed (`T_s42_rows_{docs40,longtext}.txt`): house documents padded to 40 pages .604 vs .601 = +0.3 [−1.7, +2.3] (both 09ae66f9); long text n 2,246 .401 vs .415 = −1.4 [−2.8, +0.0], by length 4k −3.3 [−5.8, −0.8], 8k −3.1 [−5.7, −0.5], 16k −2.0 [−4.9, +0.9], 32k **+5.1 [+1.2, +9.0]** (both b46cb720); uncompressed long text .594 (recorded file, cap 512).
- Arm C yardstick at cap 512, house sets n 1,500, health PASS — health job 195859: control s42 .650 / .686 / .718, control s43 .646 / .679 / .719, uncompressed .824 / .707 / .807 (documents / photos / text).
- Arm C long-document sets n 1,407, health PASS — job 195988: control s42 .505 / .419, s43 .514 / .444, uncompressed .672 / .659 (10 / 40 pages).
- Re-run check PASS (1,407 / 1,407) — job 195857. Arm F feasibility PASS — 195788 / 195790. Δ_drop known-positive control PASS — 195792.
- provisional (decides nothing): cap 32 → 512, uncompressed decoder, house documents, n 1,500: .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost (the cap-32 file has no job marker or md5; `expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`).
- provisional (descriptive, not a gate): the house-documents losses overlap across seeds more than chance (32 questions lost at both seeds, 12.6 expected if independent; 129 / 147 lost per seed); answer length unchanged (median 1 word, mean 2.4-2.6).

**Open, and running**
- Nothing running. Two owner questions open in BLOCKED.md: (1) end checkpoint: close arm T as "not passed, trade-off", plain fail, or a fix round (recommend: close as trade-off, 0 GPU-h); (2) one mixed-documents descriptive job, needs `CAMP_MAX_CELLS` 30 → 31 (recommend: run it, ≈ 8.2 GPU-h).

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 196320 | T | closed | seed 43 finetune, 1 epoch | — | model `expQ/longread/T_docpages_v1_s43/model` |
| 196321 | T_eval | closed | seed 43 gate read + control documents re-read | — | verdict above |
| 196490 | T_eval | closed | control s43 re-read, 4 sets | — | pairs with 196321 |
| 196322 | T_rows | closed | descriptive rows, seed 42 | — | decides nothing |
| 196288 / 195856 | T | closed | seed 42 gate read / finetune | — | model `expQ/longread/T_docpages_v1_s42/model` |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 | — | — |
| 195785-195792 | F, T_ctl | closed | builds, audits, smoke, controls | — | — |

## Code versions: pair PER SET (law: same md5s)
- Before the merge (seed 42, its control, all arm-C files, both 40-page-padded house documents files of 196322): eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, judge 02bc8748, model.py 2a1cc007, mm_collator.py 8ca0cd51.
- Since merge 9ac6bf7 (2026-12-11 19:53; seed 43, its re-read control, both long-text files of 196322): eval_mm_4b.sh b46cb720, mm_collator.py 5a8bb256, paired_judge b1b5135d; the others unchanged. Tools: length_effect 2ef82f2c, eval_multi edab1109, eval_seq a0a2a212.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C, F | done | nothing |
| T (both seeds) | read: Δ_drop met at both seeds, documents guard fails at seed 42 → not passed | owner's end checkpoint (BLOCKED.md question 1). On a REQUEST: write the answered verdict in `docs/longread.md`, hand the HANDOFF.md line to the pisco chat (`expmon handoff add --to pisco`), then close-out (report, retro, `expmon gripe -c retro`, `expmon campaign standby`) |
| mixed-documents descriptive row | not run (cell cap spent) | BLOCKED.md question 2. If the cap becomes 31: ONE `expmon launch --exp longread` of `scripts/longread/eval_multi.sbatch` with two groups (T s42 and `ctl_P_s42_m2` on `longdoc_mixed_1500_m10` then `_m40`, `CML=1024 DML=5612 TOPK=1000`, env `MNT=512 PX=1003520`), `-p gpu-be --exclude=homer-[005-009],homer-[011-014],homer-017,homer-019`, `--time 12:21:00` (measured 192357 1:11:51 + 192325 2:55:10, × 3); copy the group syntax from 196490's runs.jsonl entry (`expmon lineage 196490`); `--dry-run` first; md5s in the intent note. Pair with `length_effect.py --strip_bucket` (Δ_drop on mixed) and report as a row that decides nothing |

## Budget
- GPU-hours: 62.4 of 90 on 30 runs (`expmon campaign report`). The mixed row would add ≈ 8.2 → ≈ 70.6.
- **Cells: 30 of 30 used.** Any further job needs the owner (BLOCKED.md question 2).

## Hand-offs / news
- Posted news n6d4831 to qmem / firstshot / instr: the gate result and where the control s43 re-read files are.
- No hand-off open.

## Blockers / needs the owner
- BLOCKED.md: (1) end checkpoint for arm T; (2) one more job for the mixed-documents row (`CAMP_MAX_CELLS` 30 → 31).
- Gripe +1 be8057a1: `expmon display --exp longread` prints "0 table rows … from 0 runs" while the page holds 31 grid rows; `expmon results` fails headless (`pixi` not on PATH).
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot; still excluded from this campaign's GPU cells.
