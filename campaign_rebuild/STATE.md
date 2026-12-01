# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-01 21:30 (condition: arm-L finetune smoke 194794 ended). Smoke and gate-1 references (194769)
closed healthy. Launched 4 of 4, all chained: K-ft full 194800 (afterok K-ft smoke 194797), arm-W gate-1 read 194801
(afterok K + W stage 2), arm-L documents evals 194802 (s42, afterok 194795) and 194803 (s43, afterok 194796). HEAD
490a188; `pisco/` and `scripts/rebuild/` clean (`git status --short` read after the launches). No code edited.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A). Known positive
  `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded, 100 / 100 texts
  identical — job 193566; reference self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01, today − recorded +1.3 pt
  [−2.4, +5.2], 52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise).
- Pre-arm proof, stage-2 half: job 193564, `RESULT preflight_cpu_ok=1`, 40 / 40 unit tests, K / S / W / P configs differ
  from the recorded one only in the law's keys.
- Pre-arm proof, finetune half: job 194766 COMPLETED 0:0 9:16 on git 6a59c04 (`ft.sbatch` 8f9eb8d6), 40 / 40 unit
  tests, config check 0 unexpected for stage-2 K / S / W / P and finetunes K 42, K 43, L 42, L 43, P 42. S-ft and W-ft
  take the same `ft.sbatch` branch as K (allow `model_name_or_path` only); every real run re-checks its config at start.
- R re-run check PASSED (arm L's baseline): R s42 on `mm_docqa_1500_1m`, PX 1,003,520, today's md5s — job 194768:
  1,500 / 1,500 answers identical (bar ≥ 1,493), judge accuracy .610 = recorded, 0 unparseable. R's recorded eval files
  are the gate-2 baseline of arm L: documents and photos in `expQ/ft_mm_4b_18478{8,0}/eval/`, text (CML 4096) in
  `expQ/freeze/ref_s4{2,3}/eval/` (symlinks to the same two models).
- Stage-2 smokes (20 steps = 1,280 of 160,000 rows each, seed 43; plumbing) — jobs 194562-194565: config check 0
  unexpected in all four; loss falls step 10 → 20 (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249 →
  1.850); s/step K 45.0, S 42.2, W 46.3, P 50.4.
- Arm-L label smoke (first 300 rows per set; plumbing) — job 194767: 0 unparseable, planted 50 / 50, 50 / 50, 50 / 50,
  49 / 50 (bar 48).
- Arm-L cleaned finetune data — job 194777 COMPLETED 0:0 24:26, MaxRSS 17.3 GiB: judged 20,000 / 20,000 document rows
  + 8,000 / 8,000 photo rows, 0 unparseable; planted exact gold right 50 / 50 + 50 / 50, swapped gold wrong 50 / 50 +
  50 / 50 (bar 48). Kept (n kept / n judged): docmatix 6,390 / 10,000, docvqa 6,017 / 7,000, infographic_vqa 1,553 /
  2,000, chartqa 508 / 1,000 → 14,468 / 20,000; vqav2 2,254 / 3,000, textvqa 2,042 / 2,500, aokvqa 2,018 / 2,500 →
  6,314 / 8,000. The refusal rule removed 27 + 13 rows the judge had scored right. L trains on 20,782 rows = 324
  optimizer steps vs R's 28,000 rows / 437 steps.
- **Arm-L finetune smoke (20 steps = 1,280 of 20,782 rows; plumbing) — job 194794** COMPLETED 0:0 35:04 homer-009,
  MaxRSS 18.1 GiB: config check 2 differences, 0 unexpected (`data.training_dataset`, `max_steps`); R2's trainable state
  loaded; loss .540 → .469 (step 10 → 20); 85.9 s/step (step 10 → 20); epoch .0618 at step 20 → 324 steps per epoch.
  The full runs' `--time 13:00:00` covers 85.9-89.5 s/step × 324 × 1.25 = 9.7-10.1 h.
- **Gate-1 references (uncompressed Qwen3.5-4B transcription) — job 194769** COMPLETED 0:0 1:57:02 homer-012, MaxRSS
  7.1 GiB: `ref_heldout.json` 100 / 100 pages, `ref_docqa.json` 360 / 360 gold pages (120 each infovqa / mpdocvqa /
  slidevqa), 0 empty; 13 s per docqa page. With `ref_dense100.json` (193567) every gate-1 set has its reference.
- Arm-W long-page set — job 194779: 100 untrained pdfa pages, one per docid, 1,538 / 1,744 / 4,442 tokens (min /
  median / max); 368 qualifying pages among the 12,502 untrained rows of a 60,000-row tail scan →
  `eval_data/rebuild_long100`. Smoke (5 pages) — job 194778.
- Arm-W readout plumbing on R2 (5 pages × 8 passes; decides nothing) — job 194780: stride 8 in all 8 files, rebuilds
  119-421 words; W-prompt and K-prompt passes on one model give identical texts (gate difference exactly 0, a built-in
  null); n 5: content gain own − other +.112 (W prompt, last window), +.111 (continuation, last window); known-positive
  control (continuation, top window) +.108 [+.005, +.229]. 26.8 s per rebuild.
- Owner decisions 2026-12-01 19:30 (REQUEST): budget 225 GPU-h; arm L drops a refusal label only when the gold is
  NOT itself a refusal (`L_KEEP_GOLD_REFUSAL=1`).

**Open, and running**
- Four full stage-2 runs (160,000 rows = 2,499 steps = 1 epoch, seed 43, one A100 each, started 2026-11-30 18:04).
  At 21:32 (tqdm): K 130,880 rows (.82 epoch), S 151,680 (.95), W 146,176 (.91), P 107,520 (.67). Mean of the last 10
  logged losses: K .888, S .828, W .905, P .836 (R2's final .90; arms train different task mixes, so only K vs P
  compare). tqdm ends ≈ S 23:05, W 00:15, K 03:50, P 08:35 (12-02); P's `--time` ends 12-02 13:49.
- provisional: wiring check (CAMPAIGN.md "Health per arm") PASSED at the first task-count print (20,008 rows, 4 workers
  summed). Document rows n 13,698: K image AE .277 / text .495 / continuation .050 / desc .077 / find .100; S .524 /
  .248 / .049 / .078 / .101 (.524 − K's fallback shift .077 = .447 vs .45); W image AE + window .282 vs K .277, window
  .033. The 1-pt bar is read on the last print.
- provisional: P (fp32 trainable weights) has a lower training loss than K on the same rows: P − K −.032 over the 153
  shared logs (0 to 97,920 rows), lower in 153 / 153. Training loss only; gate 1 decides.
- Arm-L full finetunes (20,782 rows = 324 steps, 1 epoch, from R2): s42 194795 homer-009 and s43 194796 homer-018,
  started 21:09; config check 1 difference, 0 unexpected in both; step 12 at 21:30 (84.0 / 89.6 s/step), first loss
  .593 / .603 at step 10. Ends ≈ 05:00 / 05:15 (12-02).
- K-ft smoke 194797 (20 steps) pending afterok K stage 2; K-ft full 194800 pending afterok the smoke.

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | 27:28 | 130,880 / 160,000 | ≈ 6.2 h | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00` | 27:28 | 151,680 / 160,000 | ≈ 1.5 h | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00` | 27:28 | 146,176 / 160,000 | ≈ 2.7 h | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00` | 27:28 | 107,520 / 160,000 | ≈ 11 h | `expQ/rebuild/P`
- 194767 | L label smoke | COMPLETED 0:0, closed | 3:14 | 600 + 200 planted rows | — | `expQ/rebuild/labels/smoke300/`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED 0:0, closed | 1:57:02 | 100 + 360 pages | — | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194777 | L label judge, full | COMPLETED 0:0, closed | 24:26 | 28,200 rows | — | `data/rebuild_ft_clean_{docpages,natural}`
- 194778 / 194779 | W long-page set smoke / full | COMPLETED 0:0, closed | 0:56 / 2:29 | 5 / 100 pages | — | `eval_data/rebuild_long100{_smoke,}`
- 194780 | W readout plumbing on R2 | COMPLETED 0:0, closed | 19:32 | 5 pages × 8 passes | — | `expQ/rebuild/recall/cued_lim5/`
- 194794 | L finetune smoke | COMPLETED 0:0, closed | 35:04 | 20 steps = 1,280 rows | — | `expQ/rebuild/ft_L_s42_smoke20`
- 194795 / 194796 | L s42 / L s43 full (`ft.sbatch L 42` / `L 43`) | RUNNING homer-009 / homer-018, `--time 13:00:00 --mem 36G` | 22 min | step 12 of 324 | ≈ 05:00 / 05:15 | out `expQ/rebuild/ft_L_s4{2,3}`, logs `expQ/rebuild/ft_19479{5,6}.out`
- 194797 | K-ft smoke (`ft.sbatch K 42 20`) | PENDING afterok 194577, `--time 1:10:00 --mem 36G` | — | 20 steps | ≈ 04:30 | out `expQ/rebuild/ft_K_s42_smoke20`
- 194800 | K-ft full (`ft.sbatch K 42`) | PENDING afterok 194797, `-p gpu -C gpu_a100 --time 13:40:00 --mem 36G` | — | 28,000 rows = 437 steps | ≈ 15:30 (12-02) | out `expQ/rebuild/ft_K_s42`, log `expQ/rebuild/ft_194800.out`
- 194801 | W gate-1 read (`cued_recall.sbatch rebuild_long100`, 8 passes on W and K) | PENDING afterok 194577 + 194579, `-p gpu-be --exclude homer-[005-009] --time 18:20:00 --mem 16G` | — | 100 pages × 8 passes | ≈ 10:00 (12-02) | out `expQ/rebuild/recall/cued/`, log `expQ/rebuild/cued_194801.out`
- 194802 / 194803 | L s42 / s43 documents eval (`eval_mm_4b.sh`, PX 1003520) | PENDING afterok 194795 / 194796, `--time 1:26:00 --mem 8G`, gpu-be excl. homer-[005-009] | — | 1,500 questions | ≈ 05:30 / 05:45 | `expQ/rebuild/ft_L_s4{2,3}/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | running, wiring OK | at the end: 2,499 steps, final loss within 10 % of R2's .90 (K, P comparable; S, W against their own mixes), the 1-pt task-share bar on the last print beside K's; then `expmon verdict` each |
| gate-1 reads (S, P; W's guard) | after all four stage-2 runs | NEXT wake (submissions 1-3): per page set ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A), `--dependency afterok:194577:194578:194579:194580`, gpu-be excl. homer-[005-009]: dense100 and dense100_heldout (5 passes × 100 pages; 193565 wall 49:35 per pass → 4.1 h, `--time 12:25:00`), docqa:120 (5 × 360 pages; 49:35 × 3.6 per pass, upper bound since docqa pages are shorter → 14.9 h, `--time 44:40:00`); `--mem 10G` (194769 MaxRSS 7.1 GiB × 1.5 → 11G: use 11G); then `recall_pair.py` per pair |
| L (cleaned labels) | finetunes running; documents evals chained (194802 / 194803) | photos (`mm_naturalqa_1500`, `--time 0:57:00` = 191531 18:59 × 3) and text (`text_mrqa_ood_1500`, `--env CML=4096 PX=1003520`, `--time 0:51:00` = 191661 16:55 × 3), `--mem 8G`, afterok 194795 / 194796: 4 cells, the wake after the gate-1 reads are chained (they are not on the critical path: L's gate also needs the K-ft floor). Then `paired_judge.py` L s42 − R s42 and L s43 − R s43 on each set |
| K-ft (finetune floor) | smoke + full chained | at K-ft full's end: 3 evals (docs / photos / text as above) afterok 194800 |
| W's own gate-1 read | chained (194801) | at its end: `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued`; known positive (K, continuation, top window) own − other must be ≥ +10 pt with the CI above 0, else the readout decides nothing |
| S-ft (gate 2) | only if S passes gate 1 | inside the 225 |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch (unchanged since 19:00): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748,
  paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, ft_mm_4b.sh 4522a9fc,
  train.py c208fd69, ft.sbatch 8f9eb8d6, config_check.py 29ad1852, cued_recall.sbatch 4b5a83e2, cued_recall.py
  2a02f8b4, cued_pair.py 5d368266; git 490a188.
- `--time` of this wake's cells: K-ft full = today's slowest measured finetune rate 89.5 s/step (194796) × 437 × 1.25
  = 13.6 h → 13:40:00 (R s43 184780 ran 113.9 s/step on older code; a TIMEOUT resumes from its checkpoint under the
  relaunch rule); W read = 26.8 s × 800 rebuilds + 2 loads = 6.1 h × 3 → 18:20:00; documents evals = 194768 27:14 × 3
  → 1:26:00. `--mem`: finetune 36G (R MaxRSS 23.2 GiB × 1.5; L smoke 18.1 GiB), W read 16G (194780 4.9 GiB), evals 8G
  (191495 3.0 GiB × 1.5). `gpucap land a100 1`: yes (6 of the owner's 8 `gpu` GPUs in use; K-ft runs after K ends).
  W read argv checked in `.expmon/runs.jsonl`: 9 arguments = set + 8 passes.
- Code review (CODEREVIEW.md, 2026-12-01 19:00): both suggestions were applied in the 19:30 wake (`cued_recall.sbatch`
  `--mem 16G`, `cued_pair.py` empty-pairing guard); 194780 and 194801 run with them.
- Verifier (VERIFY.md): it re-derived both provisional lines (wiring shares, P − K loss) from the logs and found them
  consistent; they stay `provisional:` until the last task-count print and gate 1.
- Budget: sacct over every attempt of the 29 campaign jobs: **118.8 GPU-h of 225** at 21:35. Projected: stage 2 ≈ 21
  more, W read ≈ 6, gate-1 recall ≈ 17-23, K-ft smoke + full + 3 evals ≈ 12.5, L finetunes ≈ 15 more + 6 evals ≈ 2.4,
  S-ft + 3 evals ≈ 12.5 if S passes → ≈ 205-211. 29 of 60 cells.

## Blockers / needs the owner
- BLOCKED.md question 3 (move the loop's login to a slot with room; only the owner can, it is under `~/.claude`).
  It stops nothing.
