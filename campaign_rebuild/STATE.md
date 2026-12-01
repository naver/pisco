# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-01 20:30 (condition: arm-L label judge 194777 and arm-W readout plumbing 194780 ended). Both
closed healthy. Launched 4 of 4: arm-L finetune smoke 194794 (running), arm-L full finetunes s42 194795 and s43
194796 (afterok the smoke), K-ft smoke 194797 (afterok K stage 2). Four stage-2 runs healthy. HEAD 36a568a;
`pisco/` and `scripts/rebuild/` clean at launch (`git status --short` read after the last write). No code edited.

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
  were not resolved there; they take the same `ft.sbatch` branch as K (`K|S|W|P)`, allow `model_name_or_path` only) and
  every real run re-checks its config at start and is killed on a difference.
- R re-run check PASSED (arm L's baseline): R s42 on `mm_docqa_1500_1m`, PX 1,003,520, today's md5s — job 194768:
  1,500 / 1,500 answers identical (bar ≥ 1,493), judge accuracy .610 = recorded, 0 unparseable. R's recorded eval files
  are the gate-2 baseline of arm L.
- Stage-2 smokes (20 steps = 1,280 of 160,000 rows each, seed 43; plumbing) — jobs 194562-194565: config check 0
  unexpected in all four; loss falls step 10 → 20 (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249 →
  1.850); s/step K 45.0, S 42.2, W 46.3, P 50.4.
- Arm-L label smoke (first 300 rows per set; plumbing) — job 194767: 0 unparseable, planted 50 / 50, 50 / 50, 50 / 50,
  49 / 50 (bar 48).
- **Arm-L cleaned finetune data built** — job 194777 COMPLETED 0:0 24:26 homer-018, MaxRSS 17.3 GiB: judged 20,000 /
  20,000 document rows + 8,000 / 8,000 photo rows, 0 unparseable; planted exact gold judged right 50 / 50 + 50 / 50,
  swapped gold judged wrong 50 / 50 + 50 / 50 (bar 48); `[final] keep_gold_refusal=1`. Kept (n kept / n judged):
  docmatix 6,390 / 10,000, docvqa 6,017 / 7,000, infographic_vqa 1,553 / 2,000, chartqa 508 / 1,000 → 14,468 / 20,000;
  vqav2 2,254 / 3,000, textvqa 2,042 / 2,500, aokvqa 2,018 / 2,500 → 6,314 / 8,000. Refusal rule removed 27 + 13 rows
  the judge had scored right. L trains on 20,782 rows ≈ 324 optimizer steps vs R's 28,000 rows / 437 steps.
- Arm-W long-page set — job 194779: 100 untrained pdfa pages, one per docid, 1,538 / 1,744 / 4,442 tokens (min /
  median / max); 368 qualifying pages among the 12,502 untrained rows of a 60,000-row tail scan (47,498 trained rows
  excluded) → `eval_data/rebuild_long100`. Smoke (5 pages) — job 194778.
- Arm-W readout plumbing on R2 (5 pages × 8 passes; plumbing, decides nothing) — job 194780 COMPLETED 0:0 19:32
  homer-012, MaxRSS 4.9 GiB: `mem_position_stride` 8 in all 8 files, rebuilds 119-421 words, `ref_last` / `ref_top`
  written; the W-prompt and K-prompt passes on one model give identical texts, so the gate difference is exactly 0
  (a built-in null). `cued_pair.py` on R2, n 5: content gain own − other +.112 (W prompt, last window), +.111
  (continuation prompt, last window); known-positive control (continuation, top window) +.108 [+.005, +.229].
- Owner decisions 2026-12-01 19:30 (REQUEST): budget 225 GPU-h; arm L drops a refusal label only when the gold is
  NOT itself a refusal (`L_KEEP_GOLD_REFUSAL=1`).

**Open, and running**
- Four full stage-2 runs (160,000 rows = 2,499 steps = 1 epoch, seed 43, one A100 each, started 2026-11-30 18:04).
  At 20:40 (tqdm): K step 1,960 = 125,440 rows (.78 epoch), S 2,281 = 145,984 (.91), W 2,197 = 140,608 (.88), P 1,603 =
  102,592 (.64). Mean of the last 10 logged losses: K .872, S .813, W .886, P .843 (R2's final .90; arms train
  different task mixes, so only K vs P compare). tqdm ends ≈ S 23:10, W 00:10, K 02:40, P 08:50 (12-02); P's `--time`
  ends 12-02 13:49.
- provisional: wiring check (CAMPAIGN.md "Health per arm") PASSED at the first task-count print (20,008 rows, 4 workers
  summed). Document rows n 13,698: K image AE .277 / text .495 / continuation .050 / desc .077 / find .100; S .524 /
  .248 / .049 / .078 / .101 (.524 − K's fallback shift .077 = .447 vs .45); W image AE + window .282 vs K .277, window
  .033. The 1-pt bar is read on the last print.
- provisional: P (fp32 trainable weights) has a lower training loss than K on the same rows: P − K −.032 over the 153
  shared logs (0 to 97,920 rows), lower in 153 / 153. Training loss only; gate 1 decides.
- Arm-L finetune smoke 194794 (20 steps, homer-009, started 20:42), then L s42 194795 and L s43 194796 (afterok).
- K-ft smoke 194797 (20 steps), afterok K stage 2.
- Gate-1 references 194769 (uncompressed transcription): `ref_heldout.json` written (100 pages); `ref_docqa` 240 / 360
  pages at 20:40 (≈ 12 s per page).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | 26:30 | 125,440 / 160,000 | ≈ 6 h | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00` | 26:30 | 145,984 / 160,000 | ≈ 2.5 h | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00` | 26:30 | 140,608 / 160,000 | ≈ 3.5 h | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00` | 26:30 | 102,592 / 160,000 | ≈ 12 h | `expQ/rebuild/P`
- 194767 | L label smoke | COMPLETED 0:0, closed | 3:14 | 600 + 200 planted rows | — | `expQ/rebuild/labels/smoke300/`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | RUNNING homer-012, `--time 8:35:00 --mem 4G` | 1:35 | 340 / 460 pages | ≈ 25 min | `expQ/rebuild/recall/ref_{heldout,docqa}.json`, log `recall_194769.out`
- 194777 | L label judge, full | COMPLETED 0:0, closed | 24:26 | 28,200 rows | — | `expQ/rebuild/labels/`, `data/rebuild_ft_clean_{docpages,natural}`
- 194778 / 194779 | W long-page set smoke / full | COMPLETED 0:0, closed | 0:56 / 2:29 | 5 / 100 pages | — | `eval_data/rebuild_long100{_smoke,}`
- 194780 | W readout plumbing on R2 | COMPLETED 0:0, closed | 19:32 | 5 pages × 8 passes | — | `expQ/rebuild/recall/cued_lim5/` (+ `gate_w.json`)
- 194794 | L finetune smoke (`ft.sbatch L 42 20`) | RUNNING homer-009, `-p gpu -C gpu_a100 --time 1:10:00 --mem 36G` | 1 min | 20 steps = 1,280 rows | ≈ 21:45 | log `expQ/rebuild/ft_194794.out`, out `expQ/rebuild/ft_L_s42_smoke20`
- 194795 / 194796 | L s42 / L s43 full (`ft.sbatch L 42` / `L 43`) | PENDING afterok 194794, `--time 13:00:00 --mem 36G` | — | 20,782 rows ≈ 324 steps | ≈ 12-02 08:00 | out `expQ/rebuild/ft_L_s42`, `ft_L_s43`
- 194797 | K-ft smoke (`ft.sbatch K 42 20`) | PENDING afterok 194577, `--time 1:10:00 --mem 36G` | — | 20 steps | ≈ 12-02 03:40 | out `expQ/rebuild/ft_K_s42_smoke20`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | running, wiring OK | at the end: 2,499 steps, final loss within 10 % of R2's .90 (K, P comparable; S, W against their own mixes), the 1-pt task-share bar on the last print beside K's |
| L (cleaned labels) | data built (194777); smoke running (194794); s42 / s43 queued | smoke health: config check 0 unexpected (allow `data.training_dataset`, `max_steps`), loss falling, s/step step 10 → 20, MaxRSS; check the full runs' `--time 13:00:00` ≥ smoke s/step × 324 × 1.25 (TimeLimit only lowers in place: if short, `expmon kill` + relaunch before they start). If the smoke fails, the two full runs pend `DependencyNeverSatisfied`: `expmon kill` them. Then 3 evals per seed (docs / photos / text, `eval_mm_4b.sh`, PX 1003520, exclude homer-[005-009]) afterok each finetune |
| K-ft (finetune floor) | smoke queued afterok K (194797) | next wake: `ft.sbatch K 42` full `--dependency afterok:194797`, `--time` 13:00:00 unless the L smoke measures otherwise; then its 3 evals |
| W's own gate-1 read | set built, readout plumbing OK | ONE `cued_recall.sbatch rebuild_long100` job, 8 passes {w_wae_last, k_wae_last, k_cont_last, k_cont_top} × {own, other} on `expQ/rebuild/W/model` and `expQ/rebuild/K/model`, `--dependency afterok:194577:194579`, `--time` ≈ 800 rebuilds × 26 s × 3 ≈ 17:20 (194780: 125-186 s per 5-page pass), `--mem 16G`; then `cued_pair.py` |
| gate-1 reads | after all four stage-2 runs | per page set ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A): dense100, dense100_heldout, docqa:120 (5 passes × 100 / 100 / 360 pages × 28 s ≈ 3.9 / 3.9 / 14 h, `--time` × 3); `--dependency afterok:194577:194578:194579:194580`; then `recall_pair.py` per pair |
| S-ft (gate 2) | only if S passes gate 1 | inside the 225 |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch: eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mm_utils.py c3ddfd97, mem_recall.py 9f241620, ft_mm_4b.sh
  4522a9fc, train.py c208fd69, ft.sbatch 8f9eb8d6, config_check.py 29ad1852; git 36a568a. The L smoke log prints the
  same md5s and git.
- Cleaned sets: `DatasetDict` with one `train` split like the originals, same columns plus `label_origin` (a constant
  "teacher"; the collator never reads it; `remove_unused_columns: False`). `train.py:196` takes min(rows, 28,000), so
  `data.samples=28000` of R's argv keeps all 20,782 rows.
- `--time` / `--mem` of the finetunes: R s43 184780 13:49:25 for 437 steps = 113.9 s/step (the slower of R's two; s42
  184778 11:02:12 = 90.9) × 324 × 1.25 = 12.8 h → 13:00:00; smokes 20 × 113.9 × 1.25 = 47 min + start-up → 1:10:00;
  `--mem 36G` = R's MaxRSS 23.2 GiB × 1.5. `gpucap land a100 1`: yes (4 of the owner's 8 `gpu` GPUs free); at most 6
  in flight at once (4 stage-2 + L s42 + L s43).
- Code review (CODEREVIEW.md, 2026-12-01 19:00): both suggestions were applied in the 19:30 wake (`cued_recall.sbatch`
  `--mem 16G`, `cued_pair.py` empty-pairing guard); 194780 ran with them.
- Verifier fixes: grid row 194579's wiring probe re-sent with the log's .282 / .033; the long-page scan wording now
  says 12,502 untrained of 60,000 scanned rows.
- Budget: sacct over every attempt of the 25 campaign jobs: **112.8 GPU-h of 225** at 20:45. Projected: stage 2 ≈ 24
  more, gate-1 recall + W readout ≈ 30, K-ft + 3 evals ≈ 14, arm L 2 finetunes + 6 evals ≈ 26, S-ft ≈ 14 if S passes
  → ≈ 219. 25 of 60 cells.

## Blockers / needs the owner
- BLOCKED.md question 3 (move the loop's login to a slot with room; only the owner can, it is under `~/.claude`).
  It stops nothing.
