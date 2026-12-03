# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-03 09:30 (woken by `wake-when job:194990,194991,195047`: arm P's three finetune evals ended). Read
gate 2 for P: PASS at finetune seed 42. Verdicts recorded on the finetune, the 3 evals and the P stage-2 run;
`docs/stage2_rebuild.md` gained the gate-2 table for P; display refreshed; CAMPAIGN.md: P's prediction marked wrong at
gate 2, checkpoint (2) clarified (a one-seed pass gets the same ONE repeat question; the adopt hand-off waits). BLOCKED.md
asks 2 questions (queue 27287b, 52133e). No code written, nothing launched; HEAD 1de1027, `git status pisco/ scripts/`
clean (read after the last write).

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A): overfit model page word recall .921 on
  `slotcheck_dense100` (n 100 pages, 100 / 100 texts identical) — job 193566; reference self-pair 1.000 — job 193567;
  R2 .715 vs bar .702 ± .01 — job 193565 (readout noise).
- Pre-arm proof: jobs 193564 / 194766 (40 / 40 unit tests, 0 unexpected config differences for every arm, P's
  finetune included: 3 differences, 0 unexpected).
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
  infovqa +5.5 [+1.5, +9.5], mpdocvqa +1.1, slidevqa −0.9). S's and P's eval-page gains are inside it. Single seed pair.
- Arm W closed — verdict on job 194579: bottom-window content gain W − K −0.6 pt [−3.5, +2.2], sign p .62, n 100 long
  pages (job 194801; known positive +14.8 pt [+11.2, +18.4] OK); guard broken on dense100 (−4.0 pt, floor 1.7).
- provisional (one finetune seed): **arm P gate 2 PASS** — verdict `best` on jobs 194989 (finetune) and 194580 (stage
  2). P-ft − K-ft judge accuracy, n 1,500 paired questions per set, same md5s: documents .649 vs .616, **+3.3 pt [+1.2,
  +5.3]**, McNemar 156 / 107, p .003 — job 194990 (bar +3 with the CI above 0 and above the .6 floor: met); photos .684
  vs .662, +2.2 pt [+0.5, +3.9], p .017 — job 194991; text (CML 4096) .717 vs .722, −0.5 pt [−2.2, +1.1], p .59 — job
  195047 (guards held). Uncompressed decoder on the same questions .809 / .717 / .807. Per source, documents infovqa
  +3.2 [−0.2, +6.8], mpdocvqa +4.2 [+0.0, +8.2], slidevqa +2.4 [−0.8, +5.6]. Against R s42: documents +3.9 pt [+1.7,
  +6.2] p .001. Not a conclusion until the seed-43 repeat (hard rule 4) → owner question 27287b.
- P-ft full health — job 194989: COMPLETED 0:0, 10:47:58 on homer-009, 437 / 437 steps = 28,000 rows = 1 epoch, no NaN,
  config check 3 differences 0 unexpected, 88.7 s/step, last-10 loss .392 (K-ft .420), final eval loss .369 (K-ft
  .377), MaxRSS 22.0 GiB.
- provisional: P-ft smoke, plumbing OK (decides nothing) — job 194988: COMPLETED 0:0, 35:33, 20 steps = 1,280 rows,
  config check 4 differences 0 unexpected. Its loss was flat (.515 → .519, step 10 → 20), so the smoke's "loss falling"
  rule is not met; the lr-decay explanation stays untested. The run that decides, 194989, fell from .575 (step 10) to a
  last-10 mean of .392.
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1 and at gate 2, L held at s42 /
  missed at s43.

**Settled with a judgment call the owner rules on (owner question 52133e, recommendation: accept both)**
- provisional: stage-2 runs, 2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; loss = mean of the last 10
  logged losses: K .892 — job 194577; W .881 — job 194579; P .840 — job 194580: inside 10 % of the law's .90. S .795 —
  job 194578: −11.7 % of the law's .90 (−9.7 % of R2's last-10 mean .880), outside the band on the LOW side by the law's
  letter; the law's "closed health + one relaunch" was not applied (S trains 2.25× the image-AE share, a lower-loss
  task; a relaunch of the same seed-43 recipe cannot change it). Owner rules on it in 52133e.
- provisional: arm S closed at gate 1, fails both pass sets (held-out +2.3 [−2.5, +6.9], sign p .003; eval pages +1.6,
  inside the 1.9 floor) — verdict on job 194578; no S finetune. Not PROMISING: dense100 −1.9. Read on a run whose
  health ruling is still open (above).
- provisional: arm L closed, no pass — verdicts on jobs 194795 / 194796: documents L − R s42 +0.9 pt [−1.2, +2.9] p .45
  (job 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; bar +3 at both seeds missed; guards held (photos
  +0.9 / +0.6, text +0.7 / +1.2; jobs 194829 / 194879 / 194880 / 194881). Not PROMISING: the s42 read misses p < .05,
  and the repeat that rule asks for is a seed-43 pair, already read. L trained 20,782 rows (324 steps) vs R's 28,000.

**Open, and running**
- Nothing runs. Waiting for the owner: 27287b (P's seed-43 repeat, ≈ 24 GPU-h, recommended) and 52133e (S / L rulings,
  0 GPU-h, recommended accept).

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
- 194795 / 194796 | L s42 / s43 finetune | COMPLETED, closed (arm L no pass) | 8:00 h each | 20,782 rows | `expQ/rebuild/ft_L_s4{2,3}/model`
- 194802 / 194803, 194829 / 194879, 194880 / 194881 | L documents / photos / text evals | COMPLETED, closed | 16-28 min | 1,500 Q each | `expQ/rebuild/ft_L_s4X/eval/`
- 194800 | K-ft s42 finetune | COMPLETED 0:0, closed | 10:57:18 | 28,000 rows | `expQ/rebuild/ft_K_s42/model`
- 194882 / 194927 / 194928 | K-ft documents / photos / text evals | COMPLETED 0:0, closed | 28:17 / 18:49 / 16:37 | 1,500 Q each | `expQ/rebuild/ft_K_s42/eval/`
- 194989 | P-ft s42 finetune | COMPLETED 0:0, **best** | 10:47:58 | 28,000 rows | `expQ/rebuild/ft_P_s42/model`, log `expQ/rebuild/ft_194989.out`
- 194990 / 194991 / 195047 | P-ft documents / photos / text evals | COMPLETED 0:0, closed | 28:37 / 19:14 / 17:18 | 1,500 Q each | `expQ/rebuild/ft_P_s42/eval/`, logs `eval_mm_4b_<jid>.out`
- 194801 | W gate-1 cued read | COMPLETED 0:0, closed | 5:34:13 | 100 pages × 8 passes | `expQ/rebuild/recall/cued/gate_w.json`
- 194826 / 194827 / 194828 | gate-1 recall held-out dense / dense100 / eval gold pages | COMPLETED 0:0, closed | 3:25:10 / 3:26:21 / 7:17:20 | 5 × 100 / 5 × 100 / 5 × 360 pages | `expQ/rebuild/recall/<arm>_<set>.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 2 PASS at s42 | owner answer 27287b. **A (yes)**: launch in ONE wake `ft.sbatch P 43` and `ft.sbatch K 43` (`--stage ft_P` / `ft_K`, parents 194580 / 194577, `-p gpu -C gpu_a100` after `gpucap land a100 1`, `--time 13:40:00` = 88.7-90.2 s/step × 437 × 1.25 + start-up, `--mem 36G` as the s42 pair), then the 6 evals afterok (documents `--time 1:26:00 --mem 8G`, photos `0:55:00 8G`, text CML=4096 `0:52:00 15G`; PX=1003520; gpu-be exclude homer-[005-009]) — 8 cells, over the 4-per-wake cap unless the REQUEST's `launch:` lines lift it; record md5s in the intent note. Read P-ft s43 − K-ft s43 at the same bar, once; pass → `expmon handoff add --to pisco` "adopt fp32 trainable weights in stage 2" + checkpoint 4. **B**: `ft.sbatch P 43` + 3 evals vs R s43's recorded files (`expQ/ft_mm_4b_184780/eval/`). **C**: hand-off now as "passed at one seed", then checkpoint 4 |
| S, W, L | closed | S / L rulings: owner answer 52133e |
| end of campaign | after P's repeat (or C) | checkpoint (4): the verdicts as ONE question, then report / retro / standby |

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 194989 COMPLETED 0:0 10:47:58 homer-009, MaxRSS 23,056,296 K; 194990 / 194991 / 195047 COMPLETED 0:0
  28:37 / 19:14 / 17:18 on homer-010 (not in homer-[005-009]).
- 194989 log: `[config_check] 3 difference(s), 0 unexpected -> OK`; `437/437`; 63 loss logs, first .5754, last-10 mean
  .3924 (K-ft 194800, same computation: 63 logs, first .6595, last-10 .4202); `train_runtime 3.875e+04` s → 88.7 s/step;
  `train_loss .4119` (K-ft .4468); last eval loss .3689 (K-ft .3765); grad norms ≤ 3.25, no NaN; `=== EXIT CODE 0 ===`.
- Eval files (`expQ/rebuild/ft_P_s42/eval/`): 1,500 records each, `judge` on all 1,500, `image_max_pixels` 1003520;
  logs print `unparseable: 0`. "exceeds": none in the logs; the 3 hits in the documents JSON are question text
  ("exceeding best weight"), same 3 in K-ft's file (new known_issues row).
- md5 at this wake (= the K-ft cells', so P-ft and K-ft pair): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py
  9f241620, ft.sbatch 8f9eb8d6; HEAD 1de1027.
- Budget: `expmon campaign report`: **199.4 GPU-h** over 44 runs (SLURM only). P's gate 2 (released outside the 225):
  smoke .59 + finetune 10.80 + evals 1.09 = 12.5 GPU-h, so ≈ 186.9 counts against the 225 (≈ 38 left). 44 of 60 cells.
- Time-use line of the brief (22 % of the last 24 h waiting for the owner): both questions carry ONE recommendation with
  its GPU-hours; question 52133e (0 GPU-h, reversible) is asked now instead of at the end, to save a round trip.

## Blockers / needs the owner
BLOCKED.md: (1) 27287b — run P's seed-43 repeat (A, ≈ 24 GPU-h, recommended) / P alone vs R s43 (B, ≈ 12) / no repeat
(C, 0); (2) 52133e — accept S's low-side loss and L's "not PROMISING" label as they stand (A, 0 GPU-h, recommended).
