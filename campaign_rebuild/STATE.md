# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-02 16:00 (condition: job 194828, the eval-page recall job, ended). It COMPLETED 0:0 (7:17:20,
homer-013, 360 / 360 pages in each of 5 passes). Read the eval-page seed floor, verdicted 194828, filled the "pending"
cells of `docs/stage2_rebuild.md` and of BLOCKED.md, refreshed the display. Launched nothing. No code written.
`git status pisco/ scripts/`: clean (read after the last write). Shared md5s unchanged since 12-01. Nothing runs.
Only the owner can move the campaign now: BLOCKED.md question 1 (arm P's finetune). NEXT = `waiting-owner`.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A): overfit model page word recall .921 on
  `slotcheck_dense100` (n 100 pages, 100 / 100 texts identical) — job 193566; reference self-pair 1.000 — job 193567;
  R2 .715 vs bar .702 ± .01 — job 193565 (readout noise).
- Pre-arm proof: jobs 193564 / 194766 (40 / 40 unit tests, 0 unexpected config differences for every arm).
- R re-run check PASSED: R s42 documents, 1,500 / 1,500 answers identical, judge .610 — job 194768.
- K-ft (control finetune, s42), health OK — job 194800: 437 / 437 steps = 28,000 rows, no NaN, last-10 loss .420
  (R s42 .435).
- Finetune floor = |K-ft − R s42|, judge accuracy, n 1,500 paired questions per set: documents .616 vs .610, +0.6 pt
  [−1.5, +2.7], p .63 — job 194882; photos .662 vs .677, −1.5 pt [−3.3, +0.3], p .12 — job 194927; text (CML 4096) .722
  vs .718, +0.4 pt [−1.2, +2.1], p .69 — job 194928. All three files: 1,500 rows, a judge on each, 0 unparseable.
- Gate 1, page word recall, change − K, paired per page (8 tokens per slot, ≈ 120 slots per dense page, 27-123 per eval
  page; all models of a set in one job on homer-013):
  - held-out dense pages, n 100 — job 194826: K .691, S .714 (+2.3 pt [−2.5, +6.9]), W .708 (+1.7 [−2.3, +5.6]),
    P .777 (+8.6 [+4.9, +12.7], sign p .0003), R2 .689; seed floor |K − R2| 0.1 pt.
  - dense100, n 100 — job 194827: K .732, S .712 (−1.9 [−6.0, +2.2]), W .691 (−4.0 [−7.4, −0.5]), P .791 (+5.9
    [+2.9, +8.8]), fresh R2 .715; floor 1.7 pt; R2 read-to-read 0.0 (100 / 100 pages equal to job 193565).
  - eval gold pages, n 360 — job 194828: K .683, S .698 (+1.6 [−0.6, +3.7] p .12), W .676 (−0.6 [−2.7, +1.3]), P .697
    (+1.5 [−1.0, +3.9] p .038).
- provisional: eval-page seed floor |K − R2| = 1.9 pt [−0.3, +4.0], sign p .14, R2 .664, n 360 — job 194828 (per source
  infovqa +5.5 [+1.5, +9.5], mpdocvqa +1.1, slidevqa −0.9). S's and P's eval-page gains are inside it.
- Arm W closed — verdict on job 194579: bottom-window content gain W − K −0.6 pt [−3.5, +2.2], sign p .62, n 100 long
  pages (job 194801; known positive +14.8 pt [+11.2, +18.4] OK); guard broken on dense100 (−4.0 pt, floor 1.7).
- Arm P (fp32 trainable weights) passes gate 1 on one set of two: held-out dense +8.6 pt (job 194826) passes; eval pages
  +1.5 pt, CI includes 0, inside the 1.9-pt floor (job 194828) fails → the law's ONE owner question (BLOCKED.md 1;
  the question checker at 15:30 confirmed it is the owner's).
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1, L held at s42 / missed at s43.

**Settled with a judgment call the owner rules on at the end (checkpoint 4)**
- provisional: stage-2 runs, 2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; loss = mean of the last 10
  logged losses: K .892 — job 194577; W .881 — job 194579; P .840 — job 194580 (config check 3 differences, 0
  unexpected): all inside 10 % of the law's .90. S .795 — job 194578: −11.7 % of the law's .90 (−9.7 % of R2's last-10
  mean .880), outside the band on the LOW side by the law's letter. Not relaunched: the band is there to catch a broken
  run; S trains 2.25× the image-AE share (a lower-loss task), its slots read at or above K's on 2 of 3 sets, and a
  relaunch of the same seed-43 recipe cannot change its loss (known_issues row "a stage-2 arm with a different task mix
  ends outside R2's loss band on the LOW side").
- provisional: arm S closed at gate 1, fails both pass sets (held-out +2.3 [−2.5, +6.9]; eval pages +1.6, inside the
  1.9 floor) — verdict on job 194578; no S finetune. Not PROMISING: dense100 −1.9.
- provisional: arm L closed, no pass — verdicts on jobs 194795 / 194796: documents L − R s42 +0.9 pt [−1.2, +2.9] p .45
  (job 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; bar +3 at both seeds missed; guards held (photos
  +0.9 / +0.6, text +0.7 / +1.2; jobs 194829 / 194879 / 194880 / 194881). The PROMISING label: the s42 read (p .45)
  does not meet its p < .05; the s43 read alone does (p .029, positive on every set), but the repeat the PROMISING rule
  asks for IS a seed-43 finetune pair, which this gate already read at the same bar. So no repeat is left to ask for.

**Open, and running**
- Nothing runs. Arm P's gate 2 (P's finetune s42 + 3 evals vs K-ft, ≈ 12.7 GPU-h) waits on the owner (BLOCKED.md 1).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED, closed | 10:09 / 9:16 | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED, closed | 24-26 min | 1,280 rows | `expQ/rebuild/<ARM>_smoke20`
- 194577 / 194578 / 194579 / 194580 | K / S / W / P stage 2 | COMPLETED 0:0, closed | 32:53 / 28:59 / 30:05 / 38:30 h | 160,000 rows | `expQ/rebuild/{K,S,W,P}/model`
- 194767 / 194777 | L label smoke / judge | COMPLETED, closed | 3:14 / 24:26 | 800 / 28,200 rows | `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED, closed | 27:14 | 1,500 Q | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED, closed | 1:57:02 | 100 + 360 pages | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 / 194780 | W long-page smoke / set / readout plumbing | COMPLETED, closed | 0:56 / 2:29 / 19:32 | 5 / 100 / 5 pages | `eval_data/rebuild_long100`
- 194794 / 194797 | L / K finetune smokes | COMPLETED, closed | 35:04 / 35:42 | 1,280 rows | plumbing
- 194795 / 194796 | L s42 / s43 finetune | COMPLETED, closed (arm L no pass) | 8:00 h each | 20,782 rows | `expQ/rebuild/ft_L_s4{2,3}/model`
- 194802 / 194803, 194829 / 194879, 194880 / 194881 | L documents / photos / text evals | COMPLETED, closed | 16-28 min | 1,500 Q each | `expQ/rebuild/ft_L_s4X/eval/`
- 194800 | K-ft s42 finetune | COMPLETED 0:0, closed | 10:57:18 | 28,000 rows | `expQ/rebuild/ft_K_s42/model`
- 194882 / 194927 / 194928 | K-ft documents / photos / text evals | COMPLETED 0:0, closed | 28:17 / 18:49 / 16:37 | 1,500 Q each | `expQ/rebuild/ft_K_s42/eval/`
- 194801 | W gate-1 cued read | COMPLETED 0:0, closed | 5:34:13 | 100 pages × 8 passes | `expQ/rebuild/recall/cued/gate_w.json`
- 194826 / 194827 / 194828 | gate-1 recall held-out dense / dense100 / eval gold pages | COMPLETED 0:0, closed | 3:25:10 / 3:26:21 / 7:17:20 | 5 × 100 / 5 × 100 / 5 × 360 pages | `expQ/rebuild/recall/<arm>_<set>.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 1: one set of two | owner question 1 (BLOCKED.md, `expmon questions` id 4a2dbd). If yes (a REQUEST): `ft.sbatch P 42 20` smoke (0 unexpected config differences, loss falling) → `ft.sbatch P 42` afterok → 3 evals afterok (documents `--time 1:26:00 --mem 8G`, photos `0:57:00 8G`, text `CML=4096` `0:51:00 15G`, all `PX=1003520`, gpu-be exclude homer-[005-009]) → gate 2 P-ft − K-ft per set with `paired_judge.py`, bar +3 with CI above 0 and above the floor (documents .6 pt), guards photos / text (floors 1.5 / .4). If no: write checkpoint 4 |
| S, W, L | closed | none (S's health and L's PROMISING label go into checkpoint 4) |
| end of campaign | after P's question | checkpoint (4): the verdicts as ONE owner question (incl. S's low-side loss and L's label), then report / retro / standby |

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 194828`: COMPLETED 0:0, 07:17:20, homer-013, 08:34 → 15:51.
- Log `expQ/rebuild/recall_194828.out`: 5-page plumbing pass (stride {8}, non-empty), then 5 passes each `[360/360]` +
  `wrote …/{k,s,w,p,r2}_docqa.json`; every pass `loaded trainable state … connector=<All keys matched successfully>` and
  `mem_position_stride=8`; P's pass `promoted 0 trainable tensors to bfloat16` (read in bf16 like K); `=== EXIT CODE 0 ===`.
- Pairing: `python3 -I scripts/longdoc/recall_pair.py --ref ref_docqa.json --a r2_docqa.json --b k_docqa.json` → 360
  paired, ALL +.019 [−.003, +.040], 171 / 144, p .14. Context only (not the law's comparison): P − R2 +3.4 pt [+0.9,
  +5.8], p .004.
- `expmon probe 194828` (r2, k_minus_r2 and CI, r2_pass=done) and `expmon verdict 194828 closed` recorded.
- md5 at this wake (unchanged since 12-01): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py
  02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, ft.sbatch
  8f9eb8d6; HEAD 447d72f.
- Budget: `expmon campaign report`: **186.9 GPU-h of 225** over 39 runs (SLURM only). 39 of 60 cells. P's gate 2
  (≈ 12.7) is outside the 225 by the law (owner checkpoint 1).
- Display: `display_rebuild.html` refreshed (40 `<tr>` rows; the "0 table rows" message is the known wrong count).

## Blockers / needs the owner
BLOCKED.md question 1: run arm P's finetune and gate 2 (recommended, ≈ 12.7 GPU-h) or close P. Nothing else is open.
