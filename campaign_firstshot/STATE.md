# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 — 2026-12-11 23:09 (first wake after arming). Everything below is re-derivable from `expmon grid
firstshot`, the recall files named, and the jobs named.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 passed, the campaign may train.** The eight new training sets (159,353 rows) read through the real
  collator with no row left without a target (job 196459, HEALTH OK), and the overlap check's drop list was
  accepted by the owner (job 196450).
- **There is room to improve.** Today's control model rebuilds **.629** of a new-type page's words (267 pages,
  job 196449) against **.777** on the dense PDF pages it was trained on; 4 of the 5 new page types are below
  the .727 bar (scans .761, charts .653, tables .622, app screens .541, web pages .494). Gate 0(c) = **PASS**.
- **The gate-1 reading tools are sound (re-derived this wake, 0 GPU-h).** `recall_pair.py` recovers the
  recorded known positive **+8.6 pt** [+4.9, +12.7], 68 pages up / 31 down, sign p .0003 (n 100,
  `expQ/rebuild/recall/{ref,k,p}_heldout.json`), and returns **exactly +0.000** for a file paired with itself
  on both the held-out (n 100) and the new-type (n 267) files.
- **The two training launchers exist and resolve as the law requires** (written by the pisco chat before
  arming): the new stage 2 differs from the recorded fp32 control in `data.training_dataset` only (config
  check job 196582, 0 unexpected), the finetune differs from its reference in `model_name_or_path` plus the
  same two dtype keys the control finetune used (job 196583, 0 unexpected).
- 42 jobs carry this campaign's label from the pisco chat's pre-arming data build; all 42 are closed "not a
  campaign cell". **This campaign's own cell count starts at 3** (the three launched this wake), not 42.

**Open, and running**
- **Arm D plumbing smoke — job 196713**, held until the tick commits `scripts/firstshot/` (untracked), then
  20 steps = 1,280 rows of the new stage 2 on 1 A100. It fixes arm D's wall-time and closes gate 0(d).
- **Control baseline re-read, seed 42 — job 196714** and **seed 43 — job 196715**: the two control finetunes
  on documents + photos + text in one job each, answer cap 512, today's code. Needed because the recorded
  control reads (campaign longread, jobs 195853 / 195854) predate the 2026-12-11 merge.
- **One owner question is open** (BLOCKED.md): may this campaign keep a copy of, and then regenerate, the
  three recorded no-compression baseline files? ≈ 2 GPU-h, reversible. Nothing waits on it this week.

## Owned jobs (jobid | arm | state | elapsed | step/total | eta | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 196713 | D_smoke — 20 steps (1,280 rows) of `scripts/firstshot/pt_fs.sbatch` | PENDING (JobHeldUser, `--after-commit`) | released by the tick after it commits this wake; gate 0(d) |
| 196714 | ctl — `ft_P_s42` re-read, documents + photos + text, MNT=512 PX=1003520 | PENDING (Priority, gpu-be) | writes `expQ/firstshot/ctl_P_s42/eval/` |
| 196715 | ctl — `ft_P_s43` re-read, same three sets | PENDING (Priority, gpu-be) | writes `expQ/firstshot/ctl_P_s43/eval/` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), verdict "not a campaign
  cell" in the ledger. Nothing of theirs is running.
- Live sibling jobs, never touched: `longread` 196320 / 196321 / 196322 / 196490, `qmem` 196396, daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) PASS, re-derived above; (d) running as 196713 | read 196713: config check lists only the data change, loss finite, no NaN/OOM, start-up task-mix line; take s/step |
| D — the new stage 2 (40 GPU-h) | not launched; waits on gate 0(d) | launch 1 cell, `--time` = smoke s/step × 2,490 × 1.25, `-p gpu -C gpu_a100 --requeue` |
| gate 1 — page word recall D − P | reading tools verified; cells need D | after D: one `recall.sbatch` job per set holding BOTH models (same job, same node) |
| A — two finetunes from D (22 GPU-h) | not launched; waits on D | launch both seeds `--dependency afterok:<D>` |
| control re-reads | 196714 / 196715 running (3 house sets × 2 seeds) | still owed: held-out documents, held-out charts, HotpotQA for both controls |
| uncompressed ceiling | recorded files exist for the 3 house sets (pre-merge code) | owner question open (BLOCKED.md); the 3 never-read sets need no permission |
| T-full / T-frozen (55 GPU-h) | not started, behind the owner checkpoint | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write; checkpoint comes after gates 1 and 2 |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line of this campaign. Capacity at launch: 3 free A100s, QOS `gpu` 1 of 8 in use.
  Disk 4.3 T free (floor 200 G).
- Gate-1 known positive +8.6 pt (bar: recover +8.6 ± 0.1) and null control +0.000 (bar: exactly 0.0) — both PASS.
- Re-derived gate 0(c) from the recorded files: pooled **.629 on 267 pages**, app screens **.541 on 60**. The
  law quotes .631 on 261 and .539 on 54 (the job's own summary line). The verdict is unchanged — every type
  but scans is far below the .727 bar — but the results document quotes the file-derived numbers.
- Code md5s recorded for every cell launched this wake (two cells pair only on these): `eval_mm_4b.sh`
  b46cb720, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748,
  `scripts/paired_judge.py` b1b5135d, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256,
  `scripts/longdoc/mem_recall.py` 9f241620; git b06223d.
- Spend so far: 0 GPU-h of 140 (this wake commits ≈ 0.5 h of smoke + ≈ 8 h of control reads).
- **Budget warning, provisional:** the law sizes evals from cap-32 reads (≈ 1 h per model for three sets). At
  the 512-token cap the same three sets took **3.3 h / 4.5 h** (jobs 195853 / 195854). Re-sized: control
  re-reads ≈ 12 h (law: 8) and arm A's own reads ≈ 12 h (law: 6), so round 1 lands near **97 GPU-h of the
  85 budgeted** and the whole campaign near 151 of 140 if arm T runs in full. Not over anything yet; the
  arm-T checkpoint will carry the re-sized table so the owner can trim sets instead of being surprised.

## Blockers / needs the owner
- BLOCKED.md — one question: keep a copy of, then regenerate, the three recorded no-compression baseline
  files (≈ 2 GPU-h, reversible). Nothing in the next three days waits on it; NEXT is not `waiting-owner`.
- No guard refusal, no patch, no code written this wake.
