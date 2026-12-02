# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-02 22:30 (woken by `wake-when job:194988`: arm P's finetune smoke ended). Verdicted the smoke
(plumbing OK), submitted the 5th and last cell of arm P's gate 2 (the text eval), probed the full finetune at step 12.
No code written; `git status pisco/ scripts/` clean, HEAD d423284. `docs/stage2_rebuild.md` "Where it stands" updated;
one known_issues row added (flat smoke loss on a model that starts lower than the control).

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
- Arm P (fp32 trainable weights) passed gate 1 on one set of two: held-out dense +8.6 pt (job 194826) passes; eval
  pages +1.5 pt, CI includes 0, inside the 1.9-pt floor (job 194828) fails → owner question → owner said yes to gate 2
  (REQUEST 2026-12-02 21:08).
- P-ft smoke, plumbing OK (decides nothing) — job 194988: COMPLETED 0:0, 35:33, 20 steps = 1,280 rows, config check 4
  differences 0 unexpected, ≈ 88-90 s/step, MaxRSS 20.7 GiB. Loss .515 → .519 (step 10 → 20), flat; K's smoke on the same
  rows .605 → .560, so P is below K in both windows (−.090 / −.042); no NaN, grad norm .62 → .40.
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1, L held at s42 / missed at s43.

**Settled with a judgment call the owner rules on at the end (checkpoint 4)**
- provisional: stage-2 runs, 2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; loss = mean of the last 10
  logged losses: K .892 — job 194577; W .881 — job 194579; P .840 — job 194580: inside 10 % of the law's .90. S .795 —
  job 194578: −11.7 % of the law's .90 (−9.7 % of R2's last-10 mean .880), outside the band on the LOW side by the law's
  letter; the law's "closed health + one relaunch" was not applied. Why: the band catches a broken run; S trains 2.25×
  the image-AE share (a lower-loss task), its slots read at or above K's on 2 of 3 sets, and a relaunch of the same
  seed-43 recipe cannot change its loss (known_issues row "a stage-2 arm with a different task mix ends outside R2's
  loss band on the LOW side"). S's first verdict (2026-12-02 03:03) called it "inside the 10 % band" by the R2-mean
  reading; its later gate-1 verdict (15:06) supersedes it. The owner rules on it at checkpoint 4.
- provisional: arm S closed at gate 1, fails both pass sets (held-out +2.3 [−2.5, +6.9]; eval pages +1.6, inside the
  1.9 floor) — verdict on job 194578; no S finetune. Not PROMISING: dense100 −1.9.
- provisional: arm L closed, no pass — verdicts on jobs 194795 / 194796: documents L − R s42 +0.9 pt [−1.2, +2.9] p .45
  (job 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; bar +3 at both seeds missed; guards held (photos
  +0.9 / +0.6, text +0.7 / +1.2; jobs 194829 / 194879 / 194880 / 194881). The PROMISING label: the s42 read (p .45)
  does not meet its p < .05; the s43 read alone does (p .029, positive on every set), but the repeat the PROMISING rule
  asks for IS a seed-43 finetune pair, which this gate already read at the same bar. So no repeat is left to ask for.

**Open, and running**
- Arm P gate 2 (P's finetune s42 + 3 evals vs K-ft):
  - P-ft full (28,000 rows = 437 steps, 1 epoch) — job 194989 RUNNING on homer-009 (A100) since 22:08; at step 12
    (768 rows) 91 s/step → ends ≈ 2026-12-03 09:15 (limit 13:40 h). Loss at step 10 .575; K-ft full on the same rows and
    lr .660.
  - P-ft documents eval (mm_docqa_1500_1m, PX 1003520) — job 194990 PENDING afterok 194989.
  - P-ft photos eval (mm_naturalqa_1500, PX 1003520) — job 194991 PENDING afterok 194989.
  - P-ft text eval (text_mrqa_ood_1500, CML 4096, PX 1003520) — job 195047 PENDING afterok 194989.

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
- 194988 | P-ft smoke (`ft.sbatch P 42 20`) | COMPLETED 0:0, closed (plumbing OK) | 35:33 | 1,280 rows | `expQ/rebuild/ft_P_s42_smoke20`, log `expQ/rebuild/ft_194988.out`
- 194989 | P-ft full (`ft.sbatch P 42`) | RUNNING homer-009 since 22:08 | — | 28,000 rows | `expQ/rebuild/ft_P_s42/model`, log `expQ/rebuild/ft_194989.out`; `-p gpu -C gpu_a100 --time 13:40:00 --mem 36G`
- 194990 / 194991 / 195047 | P-ft documents / photos / text evals (`eval_mm_4b.sh <ft_P_s42/model> pisco '' <set>`, PX=1003520; text also CML=4096) | PENDING afterok 194989 | — | 1,500 Q each | `expQ/rebuild/ft_P_s42/eval/`; gpu-be exclude homer-[005-009], `--time 1:26:00` / `0:55:00` / `0:52:00`, `--mem 8G` / `8G` / `15G`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 2 running | NEXT wake (194990, 194991 and 195047 all ended, ≈ 12-03 10:00): health of the full finetune 194989 (437 / 437 steps, no NaN, last-10 loss beside K-ft's .420; verdict it) and of each eval file (1,500 rows, a judge on every row, 0 unparseable, no "exceeds" error; known_issues "preempted eval" row if requeued). Then gate 2 = P-ft − K-ft per set with `scripts/paired_judge.py` against `expQ/rebuild/ft_K_s42/eval/` files: PASS = documents ≥ +3 pt with CI above 0 and above the .6 floor, photos / text not losing ≥ 3 pt with CI below 0 (floors 1.5 / .4); report per source (infovqa / mpdocvqa / slidevqa), uncompressed decoder on the same questions (`expQ/base_qwen35_4b/eval/`), rate column; rewrite `docs/stage2_rebuild.md` (gate-2 table), `expmon display --exp rebuild`. PROMISING → ONE owner question (seed-43 pair, ≈ 24 GPU-h); otherwise checkpoint 4. If the finetune fails (TIMEOUT / node), relaunch per the pre-authorised table (it resumes) |
| S, W, L | closed | none (S's health and L's PROMISING label go into checkpoint 4) |
| end of campaign | after P's gate 2 | checkpoint (4): the verdicts as ONE owner question (incl. S's low-side loss and L's label), then report / retro / standby |

## Health evidence this wake (numbers, not adjectives)
- Smoke 194988: `sacct` COMPLETED 0:0, 00:35:33, MaxRSS 21,722,320 K (20.7 GiB), homer-013. Log: `[config_check] 4
  difference(s), 0 unexpected -> OK` (allowed: model_name_or_path, torch_dtype, frozen_base_dtype, max_steps);
  `loaded trainable state from expQ/rebuild/P/model (… connector=<All keys matched successfully>)`; logged losses
  .515 (lr 1.158e-5) / .5185 (lr 1.053e-6); eval loss .4275; tqdm 87.9-90.1 s/it from step 10 on.
- Same-row comparison (both seed 42, same data): K smoke 194797 .6052 / .5603, eval .4749; K-ft full 194800 step 10
  .6595 (lr 8.182e-6) vs P-ft full 194989 step 10 .5754 (lr 8.182e-6).
- Full 194989: `[config_check] 3 difference(s), 0 unexpected -> OK`; P state loaded; 12 / 437 steps at 20:08, 91.18 s/it
  → 437 × 91.2 s = 11.1 h, under the 13:40 limit.
- Text eval 195047: dry-run then launch; `.expmon/runs.jsonl` argv length 4 = K-ft text eval 194928's argv with
  `ft_P_s42` in place of `ft_K_s42`, env CML=4096 PX=1003520, gpu-be exclude homer-[005-009], 0:52:00. `squeue`: all three
  evals `afterok:194989(unfulfilled)`.
- md5 at this wake (unchanged since 12-01, = K-ft cells, so P-ft and K-ft pair): eval_mm_4b.sh b3d1cda1,
  eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py
  12d80001, mem_recall.py 9f241620, ft_mm_4b.sh 4522a9fc, train.py c208fd69, config_check.py 29ad1852, ft.sbatch
  8f9eb8d6; HEAD d423284, `git status pisco/ scripts/` clean.
- Budget: `expmon campaign report`: **187.9 GPU-h** over 44 runs (SLURM only), against 225 + the owner's ≈ 12.7 for P's
  gate 2 (release REQUEST 2026-12-02 21:08). 44 of 60 cells.

## Blockers / needs the owner
Nothing. The owner's next decision is checkpoint 4 (the verdicts) after P's gate 2, or a seed-43 repeat question if P
is PROMISING.
