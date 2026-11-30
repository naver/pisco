# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-11-30 18:00 (woken by its wait: the four stage-2 smokes left the queue). All four smokes COMPLETED 0:0
and passed every health line a smoke can show; verdict `closed` (plumbing) on each. The four full stage-2 runs were
launched (4 of 4 submissions) and passed their config check at start. Wrote the arm-L label launcher
(`scripts/rebuild/l_labels.sbatch` + `l_labels.py`, not yet run). Tightened CAMPAIGN.md "Health per arm" (task counts
are printed only every 5,000 rows per worker; L's planted-control bar). HEAD a6c3d8e; `git status pisco/
scripts/rebuild/` clean at launch; after the launches `scripts/rebuild/l_labels.{py,sbatch}` are new, uncommitted
(md5 below; next wake checks the tick's commit has them).

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, "stage 2: yes", option A). Known positive
  `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded, 100 / 100 texts
  identical — job 193566; reference self-pair 1.000 — job 193567; R2 `expQ/archq3/pt_mm_5M_spread/model` .715 vs bar
  .702 ± .01, today − recorded +1.3 pt [−2.4, +5.2], 52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise).
- Pre-arm proof, stage-2 half: job 193564 COMPLETED 0:0, `RESULT preflight_cpu_ok=1`, 40 / 40 unit tests, K / S / W / P
  configs differ from the recorded one only in the law's keys.
- Stage-2 smokes (20 optimizer steps = 1,280 of 160,000 rows each, seed 43, one A100, all COMPLETED 0:0, verdict closed
  = plumbing, they decide nothing): config check 0 unexpected differences in all four; loss falls from step 10 to 20
  (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249 → 1.850); s/step on steps 10 → 20: K 45.0, S 42.2,
  W 46.3, P 50.4; host RAM peak (sacct MaxRSS) K 35.7, S 35.7, W 34.9, P 37.3 GiB — jobs 194562 / 194563 / 194564 /
  194565. P projects 50.4 × 2,499 / 3,600 = 35.0 GPU-h, under the 40 GPU-h of owner checkpoint 3: no question.
- provisional: pre-arm proof, finetune half. `scripts/rebuild/ft.sbatch` (md5 8f9eb8d6) was edited at 20:17:50 on
  2026-11-25, after job 193564 ended (20:17:26), so its K / L finetune config checks did not test the committed file.
  The next wake re-runs `preflight_cpu.sbatch` before any finetune.

**Open, and running**
- Four full stage-2 runs, 160,000 rows = 2,499 steps = 1 epoch each, seed 43, one A100 each, `-p gpu`, started
  2026-11-30 18:04; each passed its config check at start (K 1, S 7, W 4, P 3 differences, 0 unexpected, same as the
  preflight). Expected ends at the smokes' s/step: S ≈ 12-01 23:30, K ≈ 12-02 01:20, W ≈ 12-02 02:15, P ≈ 12-02 05:10.

## Owned jobs (jobid | arm | state | elapsed | rows seen / total | eta | note)
- 193554 | unit tests | FAILED rc 1, verdict closed | 3:10 | — | — | superseded by 193564
- 193564 | preflight (CPU) | COMPLETED 0:0, verdict closed | 10:09 | — | — | tests + 8 configs OK
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED 0:0, verdict closed | 49:35 / 55:54 / 37:08 | 100 / 100 pages | — | `expQ/rebuild/recall/{r2,o_bf16,ref}_dense100.json`
- 194562 / 194563 / 194564 / 194565 | K / S / W / P smoke | COMPLETED 0:0, verdict closed | 24:11 / 23:23 / 24:36 / 26:14 | 1,280 / 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | started 18:04 | 0 / 160,000 at write | ≈ 31.2 h | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00 --mem 54G` | 18:04 | 0 / 160,000 | ≈ 29.3 h | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00 --mem 53G` | 18:04 | 0 / 160,000 | ≈ 32.1 h | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00 --mem 56G` | 18:04 | 0 / 160,000 | ≈ 35.0 h | `expQ/rebuild/P`

Launch line: `expmon launch --exp rebuild --stage <ARM> --parent <smoke> --constraint=gpu_a100 --time <T> --mem <M>
scripts/rebuild/pt_stage2.sbatch <ARM>`; T = smoke s/step (steps 10 → 20) × 2,499 × 1.25; M = smoke MaxRSS × 1.5
(R2's full run peaked at 40.8 GiB, inside every M). `gpucap land a100 1` = yes, 13 nodes, QOS 6 of 8 GPUs free. runs.jsonl
argv `['K']`, `['S']`, `['W']`, `['P']`; it records outdir `expQ/<jobid>` (wrong, gripe 5731695b +1): the real dirs
are `expQ/rebuild/<ARM>`.

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194574 / 194576 `fs_*` are another chat's jobs on `-p gpu`, 2 of the 8 GPUs)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | full runs running | ≈ step 312 (≈ 4 h, 20,000 rows): S / W task-count wiring check (CAMPAIGN.md "Health per arm"), `expmon probe <jid> --step <rows> loss=…`; at the end: 2,499 steps, final loss within 10% of R2's .90 |
| pre-arm proof, finetune half | provisional | NEXT WAKE, submission 1: `expmon launch --exp rebuild --stage preflight -p gpu-be --gres=gpu:0 --exclude=homer-[005-009] --time 0:31:00 --mem 2G scripts/rebuild/preflight_cpu.sbatch` (193564 wall 10:09 × 3; MaxRSS 0.86 GiB × 1.5) |
| L (cleaned labels) | launcher written, not run | NEXT WAKE, submission 2: smoke `expmon launch --exp rebuild --stage L_labels_smoke -p gpu-be --exclude=homer-[005-009] --time 0:30:00 --mem 22G scripts/rebuild/l_labels.sbatch 300` (old split 173666: 9:36 wall × 3, MaxRSS 14.3 GiB × 1.5). After it: the full `l_labels.sbatch` (its --time from the smoke's judge rate), then `ft.sbatch L 42 20` smoke, then L s42 / s43 |
| R re-run check (arm L's baseline) | model link made: `expQ/rebuild/R_s42_rerun/model` → `expQ/ft_mm_4b_184778/model` | NEXT WAKE, submission 3: `expmon launch --exp rebuild --stage R_rerun --env PX=1003520 -p gpu-be --exclude=homer-[005-009] --time 1:26:00 --mem 5G eval_mm_4b.sh expQ/rebuild/R_s42_rerun/model pisco "" eval_data/mm_docqa_1500_1m` (188419 wall 28:38 × 3, MaxRSS 3.0 GiB × 1.5); pass = ≥ 1,493 of 1,500 answers identical to `expQ/ft_mm_4b_184778/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json` (judge .610), else R's six evals are re-run (+6 GPU-h) |
| gate-1 references | not started | NEXT WAKE, submission 4: `expmon launch --exp rebuild --stage g1_ref -p gpu-be --exclude=homer-[005-009] --time 8:35:00 --mem 4G scripts/rebuild/recall.sbatch ref_heldout:ref:slotcheck_dense100_heldout ref_docqa:ref:mm_docqa_1500_1m:120` (193567: 37:08 per 100 pages → 460 pages × 3; MaxRSS 2.6 GiB × 1.5) |
| W's own read | set not built | `eval_data/rebuild_long100` (100 untrained pdfa pages over 768 tokens, from the untrained tail like build 191891) + its cued-readout script, both under `scripts/rebuild/`; before the stage-2 runs end |
| gate-1 reads | after the four full runs | per page set ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A) |
| gate-2 finetunes | after gate 1 | K-ft s42 always; S-ft s42 if S passes; `ft.sbatch <ARM> 42` |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch: eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, pt_stage2.sbatch e2c2b6f2,
  config_check.py 29ad1852, pt_mm_4b.sh 3b63ee99, train.py c208fd69, mm_utils.py c3ddfd97, ft.sbatch 8f9eb8d6,
  recall.sbatch 7a5109fc (all unchanged since the smokes).
- New this wake: `scripts/rebuild/l_labels.py` (md5 7cfdb604) and `l_labels.sbatch` (md5 c5c89067), uncommitted at write. `bash -n` passes; the
  stdlib parts (plant, check, final) were run on a 40-row fake dump in /tmp: 10 exact + 10 swapped planted, check OK,
  6 refusals turned wrong. The `nrows` / `subset` parts and the judge path are untested until the smoke.
- Smoke task-count section empty in S / W = by design (printed every 5,000 rows per worker; known_issues.md row added);
  the arm's mix was printed at start-up (`[mm-pretrain] sources ['pdfa', 'wiki-ss']: task mix {'image_ae': 0.45, …}`;
  `AE windows: p=0.5 cue=16 tokens sources=['pdfa', 'wiki-ss']`).
- Budget: spent ≈ 4.0 of 190 GPU-h (feasibility 2.4 + smokes 1.64). Booked now: stage 2 projected 127.7 GPU-h (K 31.2,
  S 29.3, W 32.1, P 35.0; the law's line is 120). Heads-up kept: with gate-1 recall at the measured 22 s per page
  (≈ 22.6 GPU-h vs 12 budgeted), K-ft + 3 evals (≈ 14, always) and arm L (28), the total projects ≈ 196 GPU-h even if S
  fails gate 1, ≈ 210 if S passes. The wake asks the owner (BLOCKED.md) before the spend goes over 190, with the
  measured stage-2 hours. 13 of 60 cells.

## Bookkeeping wake 2026-11-30 19:00 (light model, no launches)
- Four stage-2 runs still RUNNING and OK (about 56 min in, `expmon check` clean). Nothing launched or decided.
- The four submissions in the table above (preflight re-run, L label smoke, R re-run check, gate-1 references) were
  NOT launched: the light model cannot. NEXT = `wake-in 1` so the pinned model launches them.
- Code review of `l_labels.py` (2 suggestions, to apply before the full L label run, not before the smoke):
  (1) `check` should fail when `judge_unparseable` exceeds ~1% of rows (unparseable verdicts become 0 and `build` drops them);
  (2) `is_refusal` regex is broad: skip the refusal override when the gold itself matches `is_refusal`, and read the
  per-source refusal counts from the smoke first.
- Verifier: the finetune-half proof stays provisional (see Settled); the preflight re-run fixes it.

## Blockers / needs the owner
- None now. Coming: the budget question above, once stage 2 has ended.
