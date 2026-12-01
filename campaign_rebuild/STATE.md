# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-01 19:00 (heartbeat; the account's usage limit had held the loop since 2026-11-30 19:00, so the
four jobs planned then went out only now). Four stage-2 runs healthy, wiring check passed, no kill. Launched 4 of 4:
preflight re-run, arm-L label smoke (done, plumbing OK), R re-run check, gate-1 references. Wrote arm W's gate-1
tooling (long-page set builder, cued readout, pairing; not yet run). Applied the two code-review points to
`l_labels.py`. Wrote BLOCKED.md (budget 190 → 225, refusal-gold rule, usage limit). HEAD 6a59c04 at launch; after the
launches `scripts/rebuild/` holds uncommitted edits and new files (md5s below; the tick commits them).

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
  (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249 → 1.850); s/step K 45.0, S 42.2, W 46.3, P 50.4 — jobs
  194562 / 194563 / 194564 / 194565.
- Arm-L label smoke (first 300 rows of each finetune set, rubric judge Qwen3-8B; plumbing, decides nothing) — job
  194767, COMPLETED 0:0 3:14: judged 300 / 300 + 300 / 300, 0 unparseable; planted controls exact-gold judged right
  50 / 50 + 50 / 50, swapped-gold judged wrong 50 / 50 + 49 / 50 (bar 48 / 50); kept documents 185 / 300, photos
  233 / 300; the refusal rule removed 6 + 1 rows, 5 / 6 + 1 / 1 of them with a gold that is itself a refusal.
- provisional: pre-arm proof, finetune half. `scripts/rebuild/ft.sbatch` (md5 8f9eb8d6) was edited after job 193564
  ended, so its K / L / P finetune config checks did not test the committed file; the re-run (job 194766, running)
  settles it.

**Open, and running**
- Four full stage-2 runs (160,000 rows = 2,499 steps = 1 epoch each, seed 43, one A100 each, started 2026-11-30 18:04).
  Rows seen at the last logged loss: K 117,168 (.73 epoch), S 137,648 (.86), W 132,528 (.83), P 95,392 (.60). Mean of
  the last 10 logged losses: K .864, S .793, W .920, P .858 (R2's final .90; arms train different task mixes, so
  only K vs P compare). Expected ends at the current s/step: S ≈ 12-01 23:20, W ≈ 12-02 00:20, K ≈ 12-02 03:20,
  P ≈ 12-02 08:50 (all inside their `--time`; P has ≈ 5 h of margin at 48 s/step, ≈ 2 h at its 60 s/step average).
- provisional: wiring check (CAMPAIGN.md "Health per arm") PASSED at the first task-count print (20,008 rows, 4 workers
  summed; the latest print, 80,000-120,000 rows, agrees within 1 pt). Document rows (n 13,698): K image AE .277 /
  text .495 / continuation .050 / desc .077 / find .100 = mix .2 / .5 / .05 / .15 / .1 with desc rows lacking a chat
  falling back to image AE (+7.7 pt); S .524 / .248 / .049 / .078 / .101 = .45 / .25 / .05 / .15 / .1 with the same
  shift (.524 − .077 = .447); W image AE + window .282 vs K .277, window rows .033 = 14 % of pdfa AE rows = half of the
  27.5 % over 768 tokens; photo rows keep today's mix in every arm; P's counts equal K's (same data stream). Logs
  `expQ/rebuild/pt_stage2_19457{7,8,9}.out`; probes recorded.
- provisional: P (fp32 trainable weights) has a lower training loss than K at every logged step on the same rows:
  P − K −.020 on steps 990-1,490 (63,360-95,360 rows), lower in 149 / 149 logs. Training loss only; gate 1 decides.
- Preflight re-run (job 194766), R re-run check (194768: R s42 on the 1,500 document questions), gate-1 references
  (194769: uncompressed transcription of `slotcheck_dense100_heldout` 100 pages + `mm_docqa_1500_1m` gold pages 360).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, verdict closed | 3:10 | — | — | superseded by 193564
- 193564 | preflight (CPU) | COMPLETED 0:0, verdict closed | 10:09 | — | — | tests + 8 configs OK
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED 0:0, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | 25:09 at write | 117,168 / 160,000 | ≈ 8 h | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00 --mem 54G` | 25:09 | 137,648 / 160,000 | ≈ 4 h | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00 --mem 53G` | 25:09 | 132,528 / 160,000 | ≈ 5 h | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00 --mem 56G` | 25:09 | 95,392 / 160,000 | ≈ 13.5 h | `expQ/rebuild/P`
- 194766 | preflight re-run (CPU) | RUNNING homer-020, `--time 0:31:00 --mem 2G` | — | — | ≈ 10 min | `expQ/rebuild/preflight_cpu_194766.out`; pass = `RESULT preflight_cpu_ok=1`, incl. finetune P 42
- 194767 | L label smoke | COMPLETED 0:0, closed | 3:14 | 600 + 200 planted rows | — | `expQ/rebuild/labels/smoke300/`, log `labels_194767.out`, MaxRSS 2.0 GiB
- 194768 | R re-run check | RUNNING homer-012, `--time 1:26:00 --mem 5G` | — | 1,500 questions | ≈ 30 min + judge | `expQ/rebuild/R_s42_rerun/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json`, log `eval_mm_4b_194768.out`
- 194769 | gate-1 references | RUNNING homer-012, `--time 8:35:00 --mem 4G` | — | 460 pages | ≈ 3 h | `expQ/rebuild/recall/ref_{heldout,docqa}.json`, log `recall_194769.out`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | running, wiring OK | at the end: 2,499 steps, final loss within 10 % of R2's .90 (K, P comparable; S, W against their own mixes), the 1-pt task-share bar on the last print beside K's |
| pre-arm proof, finetune half | 194766 running | read `RESULT preflight_cpu_ok=1` and the `finetune P 42` block → Settled |
| R re-run check (arm L baseline) | 194768 running | pass = ≥ 1,493 of 1,500 predictions identical to `expQ/ft_mm_4b_184778/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json` (stdlib compare of `prediction` per `query_id`); else R's six evals re-run (+6 GPU-h) |
| L (cleaned labels) | smoke plumbing OK | NEXT WAKE submission 1: full `expmon launch --exp rebuild --stage L_labels -p gpu-be --exclude=homer-[005-009] --time 5:40:00 --mem 22G scripts/rebuild/l_labels.sbatch` (smoke 3:14 for 800 judged rows × 35 for 28,200 × 3 ≈ 5:40; MaxRSS 2.0 GiB, kept at 22G = old split 173666 14.3 GiB × 1.5 since the full build writes 20,000 image rows). Owner question 2 (BLOCKED.md): if B comes back, launch with `--env L_KEEP_GOLD_REFUSAL=1`; if the full run already built, rename the two `data/rebuild_ft_clean_*` dirs `VOID_*` and relaunch (dump and judge are skipped by their markers). Then `ft.sbatch L 42 20` smoke, then L s42 / s43 (inside 190 only until the budget answer) |
| W's own gate-1 read | tooling written, untested | NEXT WAKE submissions 2-4: (2) set smoke `expmon launch --exp rebuild --stage W_long100_smoke -p gpu-be --gres=gpu:0 --exclude=homer-[005-009] --time 0:09:00 --mem 4G scripts/rebuild/long100.sbatch 3000 _smoke 5` (dense100 build 191891 2:46 × 3; MaxRSS 1.9 GiB × 2); (3) full build `--dependency afterok:<2> --time 0:30:00 --mem 8G scripts/rebuild/long100.sbatch` (it tokenizes ≈ 4 × more text than 191891: 2:46 × 4 × 3 ≈ 0:30; mem for ≈ 60 M token ids); (4) readout plumbing on R2 `--dependency afterok:<2> --env LIMIT=5 --time 0:45:00 --mem 10G scripts/rebuild/cued_recall.sbatch rebuild_long100_smoke` + the 8 passes `{w_wae_last,k_wae_last,k_cont_last,k_cont_top}_{own,other}` with MODEL = R2 and their format / window / slots (5 pages × 8 passes × 28 s ≈ 19 min × 2; 193565 MaxRSS × 1.5 ≈ 10G); read `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued_lim5` |
| gate-1 reads | after all four stage-2 runs | per page set ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A): dense100, dense100_heldout, docqa:120; plus one `cued_recall.sbatch rebuild_long100` job with W and K (8 passes); then `recall_pair.py` per pair |
| gate-2 finetunes | after gate 1 (K-ft s42 always, after K ends) | `ft.sbatch K 42 20` smoke, then `ft.sbatch K 42`; S-ft s42 if S passes; each needs the budget answer once spend would pass 190 |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch (unchanged since the smokes): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py
  02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620,
  pt_stage2.sbatch e2c2b6f2, config_check.py 29ad1852, ft.sbatch 8f9eb8d6, recall.sbatch 7a5109fc, preflight_cpu.sbatch
  d7c001fb. The label smoke ran `l_labels.py` 022155fd (code-review patch, uncommitted at launch) and
  `l_labels.sbatch` c5c89067 (committed in 0c017fd).
- Edits this wake, all under `scripts/rebuild/` (freely patchable), uncommitted at write: `l_labels.py` b4a47d0b
  (`check` fails when unparseable verdicts exceed 1 % of rows; `final` reports gold-refusal counts; opt-in
  `--keep_gold_refusal`, default = the owner's rule); `l_labels.sbatch` 16fe3a9a (env `L_KEEP_GOLD_REFUSAL`). Tested on a
  40-row fake dump (2 / 40 unparseable → FAIL rc 4) and on the smoke's judged file (default 185 kept = the smoke, flag
  190 kept). New: `build_long100.py` 4ece353e, `long100.sbatch` afe16d3d, `cued_recall.py` 2a02f8b4,
  `cued_recall.sbatch` df842ebd, `cued_pair.py` b8a8d453; `py_compile` / `bash -n` pass; `cued_pair.py` run on 30 fake
  pages (gain, control, gate lines correct). The model path of `cued_recall.py` is untested until its plumbing pass.
- Law tightened (CAMPAIGN.md): the 5-pt wiring bar is read after K's fallback shift on the same source; W's long pages
  are ≥ 1,536 tokens (last window disjoint from the top window), with the tool names and the reference (the window's
  own text layer after the cue). known_issues.md: one row (fallback shift).
- Budget, sacct over every attempt: spent ≈ 104.4 GPU-h of 190. Projected ≈ 211 if S fails gate 1, ≈ 225 if it passes
  (BLOCKED.md question 1, table there). 17 of 60 cells.
- Efficiency line of the brief ("the login's usage limit held this loop 23.5 h"): not the wake's to change (login
  slots live under `~/.claude`); asked in BLOCKED.md question 3; gripe 674e0b85 +1.

## Blockers / needs the owner
- BLOCKED.md: (1) budget 190 → 225 GPU-h (recommended A), needed before ≈ 2026-12-03 when the finetunes would cross 190;
  (2) arm L, keep refusal labels whose gold is itself a refusal (recommended B, 0 GPU-h); (3) move the loop's login.
  None of them stops the running jobs or the next wake's launches.
