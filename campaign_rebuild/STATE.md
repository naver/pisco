# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-04 03:00 (full). Chained the last 4 of the 6 evals of arm P's seed-43 repeat (photos + text of
P-ft s43 and K-ft s43, afterok on each finetune). Both finetunes at 356 / 437 steps, healthy. Verifier fixes applied
(feasibility bullet relabelled; P-ft dtype keys written into the law). Nothing needs the owner.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A), not by the law's bar: overfit model
  page word recall .921 on `slotcheck_dense100` (n 100 pages, 100 / 100 texts identical) — job 193566; reference
  self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01 — job 193565, missed by .003. The gap to the recorded .702
  is reproducible on today's code, not readout noise: a fresh R2 read on another node matched 193565 on 100 / 100
  pages (job 194827, read-to-read 0.0).
- Pre-arm proof: jobs 193564 / 194766 (40 / 40 unit tests, 0 unexpected config differences for every arm, K's s43
  finetune included: 1 difference, 0 unexpected).
- R re-run check PASSED: R s42 documents, 1,500 / 1,500 answers identical, judge .610 — job 194768.
- K-ft (control finetune, s42), health OK — job 194800: 437 / 437 steps = 28,000 rows, no NaN, last-10 loss .420
  (R s42 .435).
- Finetune floor = |K-ft − R s42|, judge accuracy, n 1,500 paired questions per set: documents .616 vs .610, +0.6 pt
  [−1.5, +2.7], p .63 — job 194882; photos .662 vs .677, −1.5 pt [−3.3, +0.3], p .12 — job 194927; text (CML 4096) .722
  vs .718, +0.4 pt [−1.2, +2.1], p .69 — job 194928.
- Gate 1, page word recall, change − K, paired per page (8 tokens per slot; all models of a set in one job on
  homer-013):
  - held-out dense pages, n 100 — job 194826: K .691, S .714 (+2.3 pt [−2.5, +6.9]), W .708 (+1.7 [−2.3, +5.6]),
    P .777 (+8.6 [+4.9, +12.7], sign p .0003), R2 .689; seed floor |K − R2| 0.1 pt.
  - dense100, n 100 — job 194827: K .732, S .712 (−1.9 [−6.0, +2.2]), W .691 (−4.0 [−7.4, −0.5]), P .791 (+5.9
    [+2.9, +8.8]), fresh R2 .715; floor 1.7 pt; R2 read-to-read 0.0 (100 / 100 pages equal to job 193565).
  - eval gold pages, n 360 — job 194828: K .683, S .698 (+1.6 [−0.6, +3.7] p .12), W .676 (−0.6 [−2.7, +1.3]), P .697
    (+1.5 [−1.0, +3.9] p .038).
- provisional: eval-page seed floor |K − R2| = 1.9 pt [−0.3, +4.0], sign p .14, R2 .664, n 360 — job 194828. S's and
  P's eval-page gains are inside it. One seed pair, CI crosses 0.
- Arm W closed — verdict on job 194579: bottom-window content gain W − K −0.6 pt [−3.5, +2.2], sign p .62, n 100 long
  pages (job 194801; known positive +14.8 pt [+11.2, +18.4] OK); guard broken on dense100 (−4.0 pt, floor 1.7).
- Arm S closed at gate 1 (owner ruling 2026-12-03 17:56) — verdict on job 194578: held-out dense +2.3 pt [−2.5, +6.9]
  (n 100, job 194826), eval pages +1.6 (n 360, inside the 1.9 floor, job 194828); no S finetune. Stage-2 last-10 loss
  .795 = −11.7 % of the law's .90, below the band; owner accepted it as S's task mix (2.25× the image-AE share), no
  relaunch.
- Arm L closed, no pass, no repeat (owner ruling 2026-12-03 17:56) — verdicts on jobs 194795 / 194796: documents
  L − R s42 +0.9 pt [−1.2, +2.9] p .45 (job 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; guards held
  (photos +0.9 / +0.6, text +0.7 / +1.2; jobs 194829 / 194879 / 194880 / 194881). L trained 20,782 rows (324 steps) vs
  R's 28,000 (437).
- Stage-2 runs, 2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; last-10 loss K .892 (194577), W .881
  (194579), P .840 (194580) inside 10 % of .90; S .795 (194578) below it, accepted by the owner.
- provisional (one finetune seed): **arm P gate 2 PASS** — verdict `best` on jobs 194989 (finetune) and 194580 (stage
  2). P-ft − K-ft judge accuracy, n 1,500 paired questions per set, same md5s: documents .649 vs .616, **+3.3 pt [+1.2,
  +5.3]**, McNemar 156 / 107, p .003 — job 194990; photos .684 vs .662, +2.2 pt [+0.5, +3.9], p .017 — job 194991; text
  (CML 4096) .717 vs .722, −0.5 pt [−2.2, +1.1], p .59 — job 195047. Uncompressed decoder on the same questions .809 /
  .717 / .807. Clears the bar by only 0.3 pt. P-ft differs from K-ft in the stage-2 model and two dtype keys that keep
  P-ft in bf16 (now written in CAMPAIGN.md "Arms"). Not a conclusion until the seed-43 repeat (hard rule 4), running.
- P-ft s42 health — job 194989: COMPLETED 0:0, 10:47:58, 437 / 437 steps = 28,000 rows, no NaN, config check 3
  differences 0 unexpected, 88.7 s/step, last-10 loss .392 (K-ft .420), MaxRSS 22.0 GiB.
- provisional: P-ft smoke, plumbing only — job 194988: 20 steps = 1,280 rows, config check 4 differences 0 unexpected,
  loss flat (.515 → .519); the lr-decay explanation is untested; the full run 194989 fell .575 → .392.
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1 and at gate 2 (s42), L held at
  s42 / missed at s43.

**Open, and running — arm P's seed-43 repeat (owner yes 2026-12-03 17:55, ≈ 24 GPU-h inside the 225)**
- P-ft s43 = `ft.sbatch P 43` — job 195192, RUNNING homer-009 since 18:03: 356 / 437 steps at 03:03 (≈ 22,800 of
  28,000 rows, 0.81 epoch), 89 s/step, ends ≈ 05:05 (wall 13:40); loss .592 → last-10 .398, no NaN.
- K-ft s43 = `ft.sbatch K 43` — job 195193, RUNNING homer-006 since 18:03: 356 / 437 steps, 89 s/step; loss .663 →
  last-10 .421, no NaN. provisional: P below K at the same step, as at s42 (.392 vs .420 at the end).
- Evals, all afterok on their finetune, `-p gpu-be --exclude homer-[005-009]`, PENDING (Dependency):
  P-ft s43 documents 195194, photos 195296, text 195297; K-ft s43 documents 195195, photos 195298, text 195299.
- Then read P-ft s43 − K-ft s43 ONCE per set with `paired_judge.py`, at the gate-2 bar.

## Owned jobs (jobid | arm | state | elapsed | rows / pages | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED, closed | 10:09 / 9:16 | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED, closed | 24-26 min | 1,280 rows | `expQ/rebuild/<ARM>_smoke20`
- 194577 / 194578 / 194579 | K / S / W stage 2 | COMPLETED 0:0, closed | 32:53 / 28:59 / 30:05 h | 160,000 rows | `expQ/rebuild/{K,S,W}/model`
- 194580 | P stage 2 | COMPLETED 0:0, **best** (gate 2 pass, s42) | 38:30 h | 160,000 rows | `expQ/rebuild/P/model`
- 194767 / 194777 | L label smoke / judge | COMPLETED, closed | 3:14 / 24:26 | 800 / 28,200 rows | `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED, closed | 27:14 | 1,500 Q | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED, closed | 1:57:02 | 100 + 360 pages | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 / 194780 | W long-page smoke / set / readout plumbing | COMPLETED, closed | 0:56 / 2:29 / 19:32 | 5 / 100 / 5 pages | `eval_data/rebuild_long100`
- 194794 / 194797 / 194988 | L / K / P finetune smokes | COMPLETED, closed | 35:04 / 35:42 / 35:33 | 1,280 rows | plumbing
- 194795 / 194796 | L s42 / s43 finetune | COMPLETED, closed (no pass, owner ruling) | 8:00 h each | 20,782 rows | `expQ/rebuild/ft_L_s4{2,3}/model`
- 194802 / 194803, 194829 / 194879, 194880 / 194881 | L documents / photos / text evals | COMPLETED, closed | 16-28 min | 1,500 Q each | `expQ/rebuild/ft_L_s4X/eval/`
- 194800 | K-ft s42 finetune | COMPLETED 0:0, closed | 10:57:18 | 28,000 rows | `expQ/rebuild/ft_K_s42/model`
- 194882 / 194927 / 194928 | K-ft s42 documents / photos / text evals | COMPLETED 0:0, closed | 28:17 / 18:49 / 16:37 | 1,500 Q each | `expQ/rebuild/ft_K_s42/eval/`
- 194989 | P-ft s42 finetune | COMPLETED 0:0, **best** | 10:47:58 | 28,000 rows | `expQ/rebuild/ft_P_s42/model`
- 194990 / 194991 / 195047 | P-ft s42 documents / photos / text evals | COMPLETED 0:0, closed | 28:37 / 19:14 / 17:18 | 1,500 Q each | `expQ/rebuild/ft_P_s42/eval/`
- 194801 | W gate-1 cued read | COMPLETED 0:0, closed | 5:34:13 | 100 pages × 8 passes | `expQ/rebuild/recall/cued/gate_w.json`
- 194826 / 194827 / 194828 | gate-1 recall held-out dense / dense100 / eval gold pages | COMPLETED 0:0, closed | 3:25:10 / 3:26:21 / 7:17:20 | 5 × 100 / 5 × 100 / 5 × 360 pages | `expQ/rebuild/recall/<arm>_<set>.json`
- **195192 | P-ft s43 finetune | RUNNING homer-009 | 9:00 h at 03:03 | 22,800 / 28,000 rows | `expQ/rebuild/ft_P_s43/`, log `expQ/rebuild/ft_195192.out`**
- **195193 | K-ft s43 finetune | RUNNING homer-006 | 9:00 h at 03:03 | 22,800 / 28,000 rows | `expQ/rebuild/ft_K_s43/`, log `expQ/rebuild/ft_195193.out`**
- **195194 / 195296 / 195297 | P-ft s43 documents / photos / text evals | PENDING (afterok 195192) | — | 1,500 Q each | outdirs `expQ/<jid>`**
- **195195 / 195298 / 195299 | K-ft s43 documents / photos / text evals | PENDING (afterok 195193) | — | 1,500 Q each | outdirs `expQ/<jid>`**

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 2 PASS at s42; seed-43 repeat: finetunes at 0.81 epoch, all 6 evals chained | when the 6 evals end: health of each (1,500 rows, judge on all, 0 unparseable, `exceeds` grepped in the eval LOG), then P-ft s43 − K-ft s43 per set with `paired_judge.py` (paired per `query_id`, uncompressed `expQ/base_qwen35_4b/eval/` beside), the gate-2 bar ONCE (documents ≥ +3 pt, CI above 0 and above the finetune floor; photos / text no loss ≥ 3 pt with CI below 0). Pass → `expmon handoff add --to pisco` "adopt fp32 trainable weights in stage 2" + checkpoint (4). Fail → P reported "consistent with a gain at one seed, not repeated" + checkpoint (4). Never a third seed |
| S, W, L | closed (S / L by owner ruling 2026-12-03) | nothing |
| end of campaign | after P's seed-43 read | checkpoint (4): P's verdict as ONE owner question, then report / retro / standby |

## Health evidence this wake (numbers, not adjectives)
- Submissions (4 = the cap): 195296 / 195298 photos `eval_mm_4b.sh <ft_X_s43/model> pisco '' eval_data/mm_naturalqa_1500`
  PX=1003520, `--time 0:58:00` (19:14 × 3, job 194991) `--mem 8G` (largest photo MaxRSS 4.1 GiB, 194927); 195297 /
  195299 text `… eval_data/text_mrqa_ood_1500` CML=4096 PX=1003520, `--time 0:52:00` (17:18 × 3, 195047) `--mem 15G`;
  `-p gpu-be --exclude homer-[005-009]`, afterok 195192 (P) / 195193 (K), stages P_ft_eval / K_ft_eval, parents set.
  `scontrol` shows each dependency, limit and exclude; run rows checked in `.expmon/runs.jsonl`.
- A first try in a zsh loop sent `--dependency afterok:` with no id (zsh does not word-split `$spec`): sbatch refused
  all 4, no job and no run row left; resubmitted written out in full. Row added to known_issues.md; griped (wish).
- Finetune progress from the logs (`{'loss': …}` every 10 steps, 35 logged = step 350): P .592 first, .398 last-10;
  K .663 first, .421 last-10; no NaN in either; probes recorded at 22,400 rows.
- md5 at this wake = the s42 cells' (so s43 pairs with them): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py
  9f241620, ft_mm_4b.sh 4522a9fc, train.py c208fd69, config_check.py 29ad1852, ft.sbatch 8f9eb8d6; HEAD 788aa69,
  `pisco/` and `scripts/` clean.
- Budget: `expmon campaign report`: 217.4 GPU-h over 52 runs (the running finetunes counted so far). P's s42 gate 2
  (12.5 GPU-h) was released outside the 225, so ≈ 204.9 counts against it; ≈ 4 h of finetune + 6 evals × ≈ 0.4 h left
  → ≈ 211 of 225. Cells 52 of 60.

## Blockers / needs the owner
None. Next owner question: checkpoint (4), after P's seed-43 read.
