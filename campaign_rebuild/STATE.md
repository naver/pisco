# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-11-30 17:30 (woken by the owner's REQUEST + GATE, full tier). The owner answered the feasibility-gate
question: "stage 2: yes" = option A. Executed: the feasibility gate counts as passed (written into CAMPAIGN.md, both the
gate's outcome and the new read rule for gate 1); REQUEST and the resolved BLOCKED.md deleted; the four stage-2 20-step
smokes launched (4 of 4 submissions this wake). HEAD at launch 9505f09; `git status pisco/ scripts/rebuild/` clean
(read before and after the launches; the `+dirty` in runs.jsonl comes from files outside both, e.g. display_*.html).

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, "stage 2: yes", option A). Its reads: known
  positive `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded .921,
  100 / 100 texts identical — job 193566; reference paired with itself 1.000, with the recorded reference 1.000 —
  job 193567; R2 `expQ/archq3/pt_mm_5M_spread/model` .715 vs bar .702 ± .01, today − recorded +1.3 pt [−2.4, +5.2],
  52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise, not code; counted as passed).
- Pre-arm proof, stage-2 half: job 193564 COMPLETED 0:0, `RESULT preflight_cpu_ok=1`, 40 / 40 unit tests, stage-2
  K / S / W / P configs differ from the recorded one only in the law's keys; every stage-2 file it used has the md5 of
  commit 52cc9e9 (and today: model.py 2a1cc007, mm_collator.py 12d80001, pt_stage2.sbatch e2c2b6f2, config_check.py
  29ad1852).
- provisional: pre-arm proof, finetune half. `scripts/rebuild/ft.sbatch` was edited at 20:17:50 on 2026-11-25, after
  job 193564 ended (20:17:26), so its K / L finetune config checks did not test the committed file (md5 8f9eb8d6, still
  the file today). Re-run `ft.sbatch <ARM> 42 cfg` (and L) before any finetune.

**Open, and running**
- Four stage-2 smokes (20 optimizer steps = 1,280 rows each of the 160,000, seed 43, one A100 each, `-p gpu`), started
  2026-11-30 17:31-17:32: control K 194562 (homer-007), transcription share S 194563 (homer-019), window targets W
  194564 (homer-019), fp32 masters P 194565 (homer-020). At 17:33 all four were still loading (no config check printed
  yet). They decide nothing: they measure s/step, peak memory, the config check, the loss falling, and S / W task counts.

## Owned jobs (jobid | arm | state | elapsed | rows seen / total | eta | note)
- 193554 | unit tests | FAILED rc 1, verdict closed | 3:10 | — | — | superseded by 193564
- 193564 | preflight (CPU) | COMPLETED 0:0, verdict closed | 10:09 | — | — | tests + 8 configs OK
- 193565 | feasibility: R2 recall, dense100 | COMPLETED 0:0, verdict closed | 49:35 | 100 / 100 pages | — | `expQ/rebuild/recall/r2_dense100.json`
- 193566 | feasibility: o_bf16 recall, dense100 | COMPLETED 0:0, verdict closed | 55:54 | 100 / 100 pages | — | `expQ/rebuild/recall/o_bf16_dense100.json`
- 193567 | feasibility: reference, dense100 | COMPLETED 0:0, verdict closed | 37:08 | 100 / 100 pages | — | `expQ/rebuild/recall/ref_dense100.json`
- 194562 | K smoke | RUNNING | ~1 min at write | 0 / 1,280 rows | ≤ 1:30 wall | `expQ/rebuild/K_smoke20`, log `expQ/rebuild/pt_stage2_194562.out`
- 194563 | S smoke | RUNNING | ~1 min | 0 / 1,280 | ≤ 1:30 | `expQ/rebuild/S_smoke20`
- 194564 | W smoke | RUNNING | ~1 min | 0 / 1,280 | ≤ 1:30 | `expQ/rebuild/W_smoke20`
- 194565 | P smoke | RUNNING | ~1 min | 0 / 1,280 | ≤ 1:30 | `expQ/rebuild/P_smoke20`

Launch line (all four): `expmon launch --exp rebuild --stage <ARM>_smoke --constraint=gpu_a100 --time 1:30:00 --mem 65G
scripts/rebuild/pt_stage2.sbatch <ARM> 20`; `--mem` = R2's run 184777 MaxRSS 42.8 GB (sacct, checked this wake) × 1.5;
`gpucap land a100 1` = yes, 13 free nodes. Intent note with every md5 in the ledger (2026-11-30 17:3x).

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon, 162472 another project's)

## Open arms and the next decision for each
| arm | status | next (wake when the four smokes have left the queue) |
|---|---|---|
| K / S / W / P (stage 2) | smokes running | read each smoke: config check `0 unexpected -> OK`, s/step, sacct MaxRSS, loss falling over 20 steps, `<MEM>`s per page constant; S / W: task counts per source vs the mix within 1 pt. Verdict each smoke `closed` (plumbing). Then the 4 full runs, `expmon launch --exp rebuild --stage <ARM> --constraint=gpu_a100 --time <s/step × 2,499 × 1.25> --mem <MaxRSS × 1.5> scripts/rebuild/pt_stage2.sbatch <ARM>`. Checkpoint (3): if P's smoke projects stage 2 over 40 GPU-h, ONE owner question before P's full run |
| L (cleaned labels) | not started | the wake after the full runs (4-per-wake cap): `ft.sbatch` config re-check, dump + judge the 28k teacher labels, build `data/rebuild_ft_clean_{docpages,natural}`, the R re-run check, then L s42 / s43 |
| gate-1 references | not started | one `--arm ref` pass on `slotcheck_dense100_heldout` and on `mm_docqa_1500_1m` gold pages (`:120`), shared by every model |
| gate-1 reads | after the four full runs | per page set, ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A); report R2 fresh − 193565 beside the seed floor |
| gate-2 finetunes | `ft.sbatch <ARM> 42` | config re-check first (the provisional line) |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch: eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, pt_stage2.sbatch e2c2b6f2,
  config_check.py 29ad1852, ft.sbatch 8f9eb8d6, recall.sbatch 7a5109fc; the K log prints the same md5s plus
  pt_mm_4b.sh 3b63ee99, train.py c208fd69, mm_utils.py c3ddfd97, GPU A100-SXM4-80GB.
- runs.jsonl argv: 194562 `['K','20']`, 194563 `['S','20']`, 194564 `['W','20']`, 194565 `['P','20']`.
- Budget: ≈ 2.4 of 190 GPU-h before this wake (193565 0.83 + 193566 0.93 + 193567 0.62); smokes ≤ 4 × 1.5 h booked;
  9 of 60 cells. Heads-up kept: recall measured 23 s per page (law assumed 14 s), gate-1 recall projects ≈ 21 GPU-h vs
  12 budgeted (≈ 200 of 190 in total); now with a fresh R2 read per set, +1.3 GPU-h. The wake asks before going over.

## Blockers / needs the owner
- None now.
