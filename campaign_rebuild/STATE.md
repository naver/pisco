# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-01 19:30 (owner REQUEST + GATE). Executed the REQUEST, both blocks: budget 190 → **225 GPU-h**
("yes" to option A) and arm L keeps a refusal label whose dataset gold is itself a refusal ("yes" to option B); both
written into CAMPAIGN.md, BLOCKED.md rewritten (one question left), REQUEST deleted. The GATE file is empty (the
owner's `resolve` marker); nothing in it to act on. Two checks decided (finetune config proof, R re-run). Launched 4 of
4: arm-L label judge (full), arm W's long-page set (smoke and full build, both done), arm W's readout plumbing on
R2. Four stage-2 runs healthy. HEAD 0155a1b at launch; `scripts/rebuild/cued_pair.py` and `cued_recall.sbatch` edited
after HEAD (code-review points, md5s below; the tick commits them).

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A). Known positive
  `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded, 100 / 100 texts
  identical — job 193566; reference self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01, today − recorded +1.3 pt
  [−2.4, +5.2], 52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise).
- Pre-arm proof, stage-2 half: job 193564, `RESULT preflight_cpu_ok=1`, 40 / 40 unit tests, K / S / W / P configs differ
  from the recorded one only in the law's keys.
- Pre-arm proof, finetune half: job 194766 COMPLETED 0:0 9:16 on git 6a59c04 (committed `ft.sbatch` 8f9eb8d6),
  40 / 40 unit tests, config check 0 unexpected differences for stage-2 K / S / W / P and finetunes K 42, K 43, L 42,
  L 43, P 42, `RESULT preflight_cpu_ok=1`.
- R re-run check PASSED (arm L's baseline): R s42 `expQ/ft_mm_4b_184778/model` on `mm_docqa_1500_1m`, PX 1,003,520,
  today's md5s — job 194768 COMPLETED 0:0 27:14 homer-012: 1,500 / 1,500 answers identical to the recorded file
  (bar ≥ 1,493), 1,500 / 1,500 same judge verdict, judge accuracy .610 = recorded .610, 0 unparseable. R's recorded
  eval files stay the gate-2 baseline of arm L (no +6 GPU-h re-run).
- Stage-2 smokes (20 steps = 1,280 of 160,000 rows each, seed 43; plumbing, decide nothing) — jobs 194562-194565: config
  check 0 unexpected in all four; loss falls step 10 → 20 (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249
  → 1.850); s/step K 45.0, S 42.2, W 46.3, P 50.4.
- Arm-L label smoke (first 300 rows per set; plumbing) — job 194767: judged 300 / 300 + 300 / 300, 0 unparseable;
  planted exact-gold judged right 50 / 50 + 50 / 50, swapped-gold judged wrong 50 / 50 + 49 / 50 (bar 48).
- Arm-W long-page set smoke (plumbing) — job 194778 COMPLETED 0:0 0:56, MaxRSS 0.9 GiB: 5 pages of 1,593 / 1,845 /
  3,426 tokens (min / median / max), 98 of 3,000 scanned tail rows (3.3 %) reach 1,536 tokens, 0 trained docids →
  `eval_data/rebuild_long100_smoke`.
- Arm-W long-page set (gate-1 set for W) — job 194779 COMPLETED 0:0 2:29, MaxRSS 1.3 GiB: 100 untrained pdfa pages, one
  per docid, 1,538 / 1,744 / 4,442 tokens (min / median / max), 368 qualifying pages in 60,000 scanned tail rows →
  `eval_data/rebuild_long100`.
- Owner decisions 2026-12-01 19:30 (REQUEST): budget 225 GPU-h; arm L drops a refusal label only when the gold is
  NOT itself a refusal (`L_KEEP_GOLD_REFUSAL=1`).

**Open, and running**
- Four full stage-2 runs (160,000 rows = 2,499 steps = 1 epoch, seed 43, one A100 each, started 2026-11-30 18:04).
  Rows seen at the last logged loss (19:38): K 120,448 (.75 epoch), S 140,928 (.88), W 135,680 (.85), P 98,240 (.61).
  Mean of the last 10 logged losses: K .864, S .793, W .903, P .869 (R2's final .90; arms train different task
  mixes, so only K vs P compare). tqdm ends: S ≈ 12-01 23:05, W ≈ 12-02 00:20, K ≈ 12-02 02:40, P ≈ 12-02 08:55
  (P's `--time` ends 12-02 13:49: ≈ 5 h margin).
- provisional: wiring check (CAMPAIGN.md "Health per arm") PASSED at the first task-count print (20,008 rows, 4 workers
  summed). Document rows n 13,698: K image AE .277 / text .495 / continuation .050 / desc .077 / find .100; S .524 /
  .248 / .049 / .078 / .101 (.524 − K's fallback shift .077 = .447 vs .45); W image AE + window .282 vs K .277, window
  .033. The 1-pt bar is read on the last print.
- provisional: P (fp32 trainable weights) has a lower training loss than K on the same rows: P − K −.032 over the
  153 shared logs (0 to 97,920 rows), lower in 153 / 153. Training loss only; gate 1 decides.
- Arm L label judge, full (job 194777, started 19:39 homer-018): 20,000 document + 8,000 photo rows + 200 planted.
- Arm W readout plumbing on R2 (job 194780: 5 pages × 8 passes, first pass started 19:40, ≈ 35 s per page).
- Gate-1 references (job 194769, uncompressed transcription): 80 / 100 held-out dense pages at 19:40, then 360 eval pages.

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | 25:45 at write | 120,448 / 160,000 | ≈ 7 h | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00` | 25:45 | 140,928 / 160,000 | ≈ 3.4 h | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00` | 25:45 | 135,680 / 160,000 | ≈ 4.7 h | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00` | 25:45 | 98,240 / 160,000 | ≈ 13.3 h | `expQ/rebuild/P`
- 194767 | L label smoke | COMPLETED 0:0, closed | 3:14 | 600 + 200 planted rows | — | `expQ/rebuild/labels/smoke300/`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | RUNNING homer-012, `--time 8:35:00 --mem 4G` | 35 min | 80 / 460 pages | ≈ 2.5 h | `expQ/rebuild/recall/ref_{heldout,docqa}.json`, log `recall_194769.out`
- 194777 | L label judge, full | RUNNING homer-018, `-p gpu-be --exclude=homer-[005-009] --time 5:40:00 --mem 22G --env L_KEEP_GOLD_REFUSAL=1` | 3 min | 28,200 rows | ≈ 2 h | log `expQ/rebuild/labels_194777.out`, outputs `expQ/rebuild/labels/`, `data/rebuild_ft_clean_{docpages,natural}`
- 194778 | W long-page set smoke | COMPLETED 0:0, closed | 0:56 | 5 pages | — | `eval_data/rebuild_long100_smoke`
- 194779 | W long-page set, full build | COMPLETED 0:0, closed | 2:29 | 100 pages | — | `eval_data/rebuild_long100`, MaxRSS 1.3 GiB
- 194780 | W readout plumbing on R2 | RUNNING homer-012, `--env LIMIT=5 --time 1:05:00 --mem 16G` | 2 min | 5 pages × 8 passes | ≈ 20 min | `expQ/rebuild/recall/cued_lim5/`, log `expQ/rebuild/cued_194780.out`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | running, wiring OK | at the end: 2,499 steps, final loss within 10 % of R2's .90 (K, P comparable; S, W against their own mixes), the 1-pt task-share bar on the last print beside K's |
| L (cleaned labels) | label judge running (194777) | read health: rows judged = rows dumped (20,000 / 8,000), planted ≥ 48 / 50 each kind, unparseable ≤ 1 %, `[final] keep_gold_refusal=1`, kept rows per source, both `data/rebuild_ft_clean_*` written. Then `ft.sbatch L 42 20` smoke → L s42 and L s43 full `--dependency afterok:<smoke>`; `--time` = R's finetune s/step (184778: 437 steps in ≈ 11.2 h) × the L steps × 1.25 until the smoke measures its own |
| W's own gate-1 read | set built (194779); readout plumbing running (194780) | read `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued_lim5` (plumbing: non-empty texts, `mem_position_stride=8`, ref files written; 5 pages decide nothing); then ONE `cued_recall.sbatch rebuild_long100` job with the 8 passes on W and K after both end |
| gate-1 reads | after all four stage-2 runs | per page set ONE `recall.sbatch` job with K, S, W, P and a fresh R2 (owner rule, option A): dense100, dense100_heldout, docqa:120 (5 passes × 100 / 100 / 360 pages × 28 s ≈ 3.9 / 3.9 / 14 h); `--dependency afterok:194577:194578:194579:194580`; then `recall_pair.py` per pair |
| gate-2 finetunes | K-ft s42 always, after K ends | `ft.sbatch K 42 20` smoke `--dependency afterok:194577`, then `ft.sbatch K 42`; S-ft s42 if S passes gate 1 (inside the 225) |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch: eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, mmrl_teacher_split.py abfaf57f,
  judge_prompts.py bae44fa7, reward.py 615e643a, l_labels.py b4a47d0b, l_labels.sbatch 16fe3a9a (both committed),
  build_long100.py 4ece353e, long100.sbatch afe16d3d, cued_recall.py 2a02f8b4 (committed at 0155a1b).
- Edits this wake (`scripts/rebuild/`, freely patchable, uncommitted at launch): `cued_pair.py` 5d368266 (a pass
  with 0 paired pages exits 1 with a message instead of ZeroDivisionError; tested on a fake dir of empty files:
  "w_wae_last: 0 pages paired … rc=1"); `cued_recall.sbatch` 4b5a83e2 (`--mem` 10G → 16G). Both are the code
  review's two points; 194780 runs `cued_recall.sbatch` 4b5a83e2 (also passed `--mem 16G`).
- Law edits (CAMPAIGN.md, owner's REQUEST): budget line 225 with the measured split; arm L row: the refusal exception.
  known_issues.md: one row (the brief shows one REQUEST block only; gripe filed).
- Budget: sacct over every attempt of the 21 campaign jobs: **107.5 GPU-h of 225** at 19:41. Projected ≈ 211 if S
  fails gate 1, ≈ 225 if it passes (stage 2 ≈ 28 h left on the 4 runs). 21 of 60 cells.

## Blockers / needs the owner
- BLOCKED.md question 3 (move the loop's login to a slot with room; only the owner can, it is under `~/.claude`).
  It stops nothing.
