# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-02 15:00 (condition: P stage 2, W's read, the two dense recall jobs, K-ft and its 3 evals all
ended). Every ended job COMPLETED 0:0 and is verdicted. Gates read: gate 1 (S, P, W's guard), W's own gate 1, the
finetune floor, arm L's gate 2. S, W, L closed; P passes one of two gate-1 sets → ONE owner question in BLOCKED.md.
Launched nothing. Code: new stdlib report script `scripts/rebuild/recall_fifths.py` (decides nothing; control: reference
vs itself = 1.000 on every fifth). `pisco/` clean; `scripts/` has only that new file untracked (read after the last
write). Shared md5s unchanged since 12-01. Deliverable `docs/stage2_rebuild.md` rewritten; display refreshed.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A): overfit model page word recall .921 on
  `slotcheck_dense100` (n 100 pages, 100 / 100 texts identical) — job 193566; reference self-pair 1.000 — job 193567;
  R2 .715 vs bar .702 ± .01 — job 193565 (readout noise).
- Pre-arm proof: jobs 193564 / 194766 (40 / 40 unit tests, 0 unexpected config differences for every arm).
- R re-run check PASSED: R s42 documents, 1,500 / 1,500 answers identical, judge .610 — job 194768.
- Stage-2 runs, health OK (2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; loss = mean of the last 10
  logged losses, R2 .880): K .892 — job 194577; S .795 — job 194578; W .881 — job 194579; P .840 — job 194580 (config
  check 3 differences, 0 unexpected).
- K-ft (control finetune, s42), health OK — job 194800: 437 / 437 steps = 28,000 rows, no NaN, last-10 loss .420
  (R s42 .435).
- Finetune floor = |K-ft − R s42|, judge accuracy, n 1,500 paired questions per set: documents .616 vs .610, +0.6 pt
  [−1.5, +2.7], p .63 — job 194882; photos .662 vs .677, −1.5 pt [−3.3, +0.3], p .12 — job 194927; text (CML 4096) .722
  vs .718, +0.4 pt [−1.2, +2.1], p .69 — job 194928. All three files: 1,500 rows, a judge on each, 0 unparseable.
- provisional: gate 1, page word recall, change − K, paired per page (8 tokens per slot, ≈ 120 slots per page; all
  models of a set in one job on homer-013):
  - held-out dense pages, n 100 — job 194826: K .691, S .714 (+2.3 pt [−2.5, +6.9]), W .708 (+1.7 [−2.3, +5.6]),
    P .777 (+8.6 [+4.9, +12.7], sign p .0003), R2 .689; seed floor |K − R2| 0.1 pt.
  - dense100, n 100 — job 194827: K .732, S .712 (−1.9 [−6.0, +2.2]), W .691 (−4.0 [−7.4, −0.5]), P .791 (+5.9
    [+2.9, +8.8]), fresh R2 .715; floor 1.7 pt; R2 read-to-read 0.0 (100 / 100 pages equal to job 193565).
  - eval gold pages, n 360 — job 194828 (still running its R2 pass; the four arm passes are written, probe recorded):
    K .683, S .698 (+1.6 [−0.6, +3.7]), W .676 (−0.6 [−2.7, +1.3]), P .697 (+1.5 [−1.0, +3.9]); floor pending.
- provisional: arm S closed at gate 1 (fails both sets) — verdict on job 194578; no S finetune. Its low-loss health
  question (−9.7 % of R2's last-10 mean, −11.7 % of the law's .90) is moot: its slots read at or above K's.
- provisional: arm W closed — verdict on job 194579: bottom-window content gain W − K −0.6 pt [−3.5, +2.2], sign p .62,
  n 100 long pages (job 194801; known positive +14.8 pt [+11.2, +18.4] OK); guard broken on dense100 (−4.0 pt).
- provisional: arm L closed, no pass — verdicts on jobs 194795 / 194796: documents L − R s42 +0.9 pt [−1.2, +2.9] p .45
  (jobs 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; bar +3 at both seeds missed; guards held (photos
  +0.9 / +0.6, text +0.7 / +1.2; jobs 194829 / 194879 / 194880 / 194881). The seed-43 pair is already in: no repeat.
  The pooled 3,000-question figure of the last wake is dropped (it counted the same questions twice).
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1, L held at s42 / missed at s43.

**Open, and running**
- provisional: arm P (fp32 trainable weights) passes gate 1 on one set of two (held-out dense +8.6 pt; eval pages +1.5,
  CI includes 0) → owner question 1 in BLOCKED.md: P's finetune s42 + 3 evals, ≈ 12.7 GPU-h. P is read in bf16 like K
  (log line "promoted 0 trainable tensors to bfloat16"); its finetune is forced to bf16 by `ft.sbatch`.
- Gate-1 recall on eval gold pages — job 194828, homer-013, RUNNING (6:35 at 15:05): k / s / w / p passes written;
  the R2 pass (the eval-page seed floor) ≈ 1.4 h per pass → ≈ 15:50. No verdict depends on it.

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
- 194826 / 194827 | gate-1 recall held-out dense / dense100 | COMPLETED 0:0, closed | 3:25:10 / 3:26:21 | 5 × 100 pages | `expQ/rebuild/recall/<arm>_<set>.json`
- 194828 | gate-1 recall eval gold pages | RUNNING homer-013, `--time 44:50:00` | 6:35 | 4 of 5 × 360 pages | R2 pass left

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 1: one set of two | owner question 1 (BLOCKED.md). If yes (a REQUEST): `ft.sbatch P 42 20` smoke (0 unexpected config differences, loss falling) → `ft.sbatch P 42` afterok → 3 evals afterok (documents `--time 1:26:00 --mem 8G`, photos `0:57:00 8G`, text `CML=4096` `0:51:00 15G`, all `PX=1003520`, gpu-be exclude homer-[005-009]) → gate 2 P-ft − K-ft per set with `paired_judge.py`, bar +3 with CI above 0 and above the floor (documents .6 pt), guards photos / text |
| eval-page seed floor | job 194828 R2 pass | at its end: `recall_pair.py --ref ref_docqa.json --a r2_docqa.json --b k_docqa.json`; fill the "pending" cells of `docs/stage2_rebuild.md`; `expmon verdict 194828` |
| S, W, L | closed | none |
| end of campaign | after P's question | checkpoint (4): the verdicts as ONE owner question, then retro / standby |

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 194580, 194800, 194801, 194826, 194827, 194882, 194927, 194928 all COMPLETED 0:0; 194828 RUNNING.
- P: `expQ/rebuild/P/checkpoint-2499/trainer_state.json` (global_step 2,499 = max_steps, epoch 1.0, 249 losses, 0 NaN,
  2.061 → last-10 .840); log `[config_check] 3 difference(s), 0 unexpected -> OK`, `=== EXIT CODE 0 ===`.
- K-ft: `checkpoint-437/trainer_state.json` (437 = max_steps, 43 losses, 0 NaN, .659 → .420); `[config_check] 1
  difference(s), 0 unexpected`.
- K-ft evals: each JSON 1,500 records, `judge` on 1,500, `judge_unparseable` 0, summary `image_max_pixels` 1,003,520,
  0 lines with "exceeds"; slots documents 646,042 (= L's and R's), photos 79,322, text 80,003.
- Recall files: every pass 100 / 100 (dense) or 360 / 360 (eval pages) records, stride 8, slots 116-123 (dense) / 27-123
  (eval pages); all on homer-013.
- W read: 8 passes of 100 pages, stride 8; `cued_pair.py` → `gate_w.json` (control_ok 1, verdict "no pass").
- Pairing commands: `python3 -I scripts/longdoc/recall_pair.py --ref ref_<set>.json --a k_<set>.json --b <arm>_<set>.json`;
  `python3 -I scripts/paired_judge.py <R file> <K-ft file> --names R Kft --boot 10000` (R s42 files
  `expQ/ft_mm_4b_184778/eval/`, text `expQ/freeze/ref_s42/eval/…cml4096…`).
- Code review (CODEREVIEW.md 12-01 19:00, two suggestions): both already handled — `cued_recall.sbatch` requests
  `--mem=16G` (194801 completed under it), `cued_pair.py` exits with a message when 0 pages pair.
- md5 at this wake (unchanged since 12-01): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py
  02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, ft.sbatch
  8f9eb8d6; HEAD 554f32c.
- Budget: `expmon campaign report`: **186.1 GPU-h of 225** over 39 runs (SLURM only); 194828's last pass ≈ 1.4 more.
  S's finetune (≈ 12.5, held in the budget) is not needed. 39 of 60 cells.

## Blockers / needs the owner
BLOCKED.md question 1: run arm P's finetune and gate 2 (recommended, ≈ 12.7 GPU-h) or close P. Nothing else is open.
