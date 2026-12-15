# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-15 19:21-19:50. Woken by: the wait on job 198495 (mixed-documents read) ended. Did: health and read of 198495, verdict, the owner's close-out (option A of 2026-12-14): `docs/longread.md` final rewrite, news n0990c2 to the dependent campaigns, hand-off ec40b6 to the pisco chats (list both models on the HANDOFF.md board), display, report, retro, stand-down. NEXT `done`. **Campaign closed.**

## TL;DR — where this leaves the question
**Settled**
- **Arm T (long-input finetune): not passed, a trade-off** (owner option A, 2026-12-14). The Δ_drop bar (≥ +3 pt, CI above 0) is met at both seeds; the house-documents guard fails at seed 42 (CI wholly below 0) and holds just at seed 43, with the same size of loss. Both models stay on disk as an opt-in long-document option: `expQ/longread/T_docpages_v1_s4{2,3}/model`. Nothing switched on.
- Mixed-documents descriptive row (owner REQUEST, decides nothing) — job 198495, closed: seed 42 vs control `ctl_P_s42_m2` on `longdoc_mixed_1500_m{10,40}`, n 1,407 pairs, cap 512. Δ_drop **+5.1 pt [+2.5, +7.8]**, sign 176 / 114, p .0003 (`expQ/longread/length/T_s42_mixed_Ddrop.{json,txt}`). T .455 / .434 (drop −2.1) vs control .473 / .402 (drop −7.2); 40 pages T − control +3.3 [+1.3, +5.3] McNemar 125 / 79 p .002; 10 pages −1.8 [−3.8, +0.1] 90 / 116 p .081 (`T_s42_mixed_m{10,40}_vs_ctl.txt`). Uncompressed on the same questions .654 / .631 (recorded 192289 / 192268, cap 512). Health: 4 / 4 files 1,407 / 1,407 judged, 0 unparseable, at the cap 0.71-2.84%, `mems_used` 1,406,369 / 5,635,667 = the audit's prediction (`docs/longdoc_diagnosis.md:234`), md5 b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 on every set, mm_collator 5a8bb256 (no change between launch 54b63c2 and b9b35bf). COMPLETED 0:0 6:43:54 homer-018 after 7 gpu-be preemptions (requeue resumed per set).
- Arm T seed 43 gate read — job 196321, closed: Δ_drop **+4.2 pt [+1.6, +6.7]**, sign 172 / 119, p .0023, n 1,407; T .521 / .484 vs control `ctl_P_s43_m2` .523 / .444. Guards vs `ctl_P_s43_m2`: house documents .627 vs .646 = −1.9 [−4.1, +0.3] (held by the law's reading); photos −0.5 [−2.1, +1.1]; text −0.2 [−1.6, +1.2].
- Arm T seed 42 gate read — job 196288, closed: Δ_drop **+4.9 pt [+2.3, +7.5]**, sign 190 / 125, p .0003, n 1,407; T .525 / .488 vs control .505 / .419. Guards: house documents vs `ctl_P_s42_m2` .630 vs .650 = **−2.0 [−3.9, −0.1]** (FAILS); photos −0.9 [−2.3, +0.6], text −1.5 [−3.1, +0.1] vs the recorded control (same md5s), held.
- Arm T training health PASS at both seeds: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config check 0 unexpected; seed 42 job 195856 (last-10 loss .399 vs control .392), seed 43 job 196320 (.4045 vs .400).
- Control s43 re-read at the post-merge code — job 196490, closed: photos .679 / text .717 / 10 pages .523 / 40 pages .444.
- Arm C yardstick at cap 512, house sets n 1,500 — health job 195859: control s42 .650 / .686 / .718, s43 .646 / .679 / .719, uncompressed .824 / .707 / .807 (documents / photos / text). Long-document sets n 1,407 — job 195988: control s42 .505 / .419, s43 .514 / .444, uncompressed .672 / .659 (10 / 40 pages).
- Re-run check PASS (1,407 / 1,407) — job 195857. Arm F feasibility PASS — 195788 / 195790. Δ_drop known-positive control PASS — 195792.
- provisional (descriptive rows, decide nothing; seed-42 house-documents generation md5s survive only in a wake note) — job 196322: house documents padded to 40 pages .604 vs .601 = +0.3 [−1.7, +2.3]; long text n 2,246 .401 vs .415 = −1.4 [−2.8, +0.0], by length 4k −3.3, 8k −3.1, 16k −2.0, 32k +5.1 [+1.2, +9.0]; uncompressed long text .594 (recorded 192266).
- provisional (decides nothing; the cap-32 file has no job marker or md5): cap 32 → 512, uncompressed decoder, house documents, n 1,500: .809 → .824 = +1.5 pt [+0.9, +2.2], 23 gained / 0 lost.
- provisional (descriptive, no test run, from a tick log): the house-documents losses overlap across seeds (32 lost at both vs 12.6 expected if independent; 129 / 147 lost per seed).

**Open, and running**
- (none) — every arm has a verdict; 0 jobs running.

## Owned jobs
| job | arm | state | what |
|---|---|---|---|
| 198495 | T_rows | closed | mixed documents, T s42 + control s42 |
| 196320 / 196321 / 196490 | T, T_eval | closed | seed 43 finetune / gate read / control re-read |
| 195856 / 196288 / 196322 | T, T_eval, T_rows | closed | seed 42 finetune / gate read / descriptive rows |
| 195853-195859, 195988 | C | closed | yardstick at cap 512 |
| 195785-195792 | F, T_ctl | closed | builds, audits, smoke, controls |

## Code versions (pair per set: same md5s)
- Before merge 9ac6bf7: eval_mm_4b.sh 09ae66f9, mm_collator.py 8ca0cd51 (seed 42, its control, arm C, 196322's padded-documents files).
- Since merge 9ac6bf7: eval_mm_4b.sh b46cb720, mm_collator.py 5a8bb256, paired_judge b1b5135d (seed 43, its re-read control, 196322's long-text files, 198495). eval_mm_docqa ef3c2b35, judge 02bc8748, model 2a1cc007 on both sides.

## Budget
- GPU-hours ≈ 73.9 of 90 (62.4 on the first 30 runs + 11.5 h for 198495 across its 8 attempts; ~4.7 h of it lost to preemption). Cells 31 of 31.

## Hand-offs / news
- Posted news n0990c2 (final result) to the project's campaigns (firstshot, lowrate, qmem depend on it).
- Filed hand-off ec40b6 → pisco chats: list `expQ/longread/T_docpages_v1_s4{2,3}/model` on the HANDOFF.md board as an opt-in long-document option. Nothing waits on it.

## Notes
- Efficiency line of the brief (login usage limit held this loop 12.5 h of 24): not this loop's to change (moving logins is the owner's); the campaign closes this wake, so it stops costing quota.
- `expmon campaign retro` wrote RETRO.md (Lessons filled by this wake) but no SYNC.md: it ran past the 180 s limit of the call (+1 on gripe 59125308). The owner's close-out step "paste SYNC.md into ~/.claude/SYNC.md" has no file to paste; RETRO.md Lessons carry the content.
- Gripe be8057a1 still stands: `expmon display --exp longread` prints "0 table rows … from 0 runs" (seen again this wake).
- Worth telling the cluster admin: homer-011 to 014, 017, 019 gave CUDA Error 802 after the 2026-12-09/10 reboot.
