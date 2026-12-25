# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 · 2026-12-26 04:05 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The measuring instrument works (gate 0(a) PASSED, job 206311, 0 GPU-h, 31 s).** On 360 gold document pages the
  label-and-value check reproduces this project's recorded known positive to the decimal: numbers rebuilt with both
  neighbours in order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 pages, against a
  **≥ +2.8 pt** bar. Its two controls pass: reference transcription against itself 98.7% (bar ≥ 95) and the
  shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10). Numbers in `expQ/passes/g0a_206311.out`.
- **The two stored reads of the old dataset are interchangeable (same job 206311).** `expQ/rebuild/recall/p_docqa.json`
  and `expQ/firstshot/recall/p2_docqa.json` agree to 0.1 pt on all six paired metrics, so the law's unresolvable path
  is a typo, not a missing file — CAMPAIGN.md:42 corrected in wake 1 (a clarification, no bar touched).
- **Gate 0(b)'s plumbing half is CLEARED (job 206364, 4 minutes in).** The 5-page pass on `checkpoint-2250` printed
  `pages 5 words [78, 56, 18, 18, 32] stride {8}` (`expQ/passes/recall_206364.out:43`) — slot stride 8 and non-empty
  rebuilt text, the launcher's own `exit 4` condition not triggered. The other half of the stop condition (both
  passes write 360 records) is what the next wake reads.
- **Pairing protection holds, and it is now an artifact on disk, not a tick-log line** (wake 1's version was
  downgraded to provisional by the verifier for exactly that reason). Two files, both 0 GPU-h:
  `expQ/passes/g0b_md5_check.txt` — the nine recall checksums today against job 198524's log (`diff` empty, 9 of 9);
  `expQ/passes/armC_md5_check.txt` — the answer-read checksums against all three control reads' logs (199747, 199748,
  201221), 4 of 4 of those the launcher prints, plus the two it does not (`paired_judge.py` b1b5135d,
  `mm_collator.py` 5a8bb256) against job 198524's log. **No control re-read is owed**, so the 4 GPU-h the law
  reserves for one stays unspent. Posted to the three sibling campaigns as news `n12b6ea`.
- **The control finetunes can be read on the 5,000 questions as soon as a submission is free (arm C).** The pointer
  directories `expQ/passes/ctl_D_s42` and `ctl_D_s43` now exist (each a `model` symlink to
  `expQ/firstshot/ft_D_s<seed>/model`), so their answer files land in this campaign's own output directory.

**Open, and running**
- **Gate 0(b) — job 206364, RUNNING on homer-010 since 03:58**, 360 gold pages from `checkpoint-2250` then 360 from
  `checkpoint-2489`, one job, one node. Due about **07:00**. It is the campaign's last stop condition before any
  training is paid for.
- **No model with more than one stage-2 pass exists yet.** Nothing is known about the campaign's actual question.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206364 | gate 0(b) | RUNNING homer-010 | since 03:58 | plumbing 5/5 pages done; pass 1 of 2 (360 pages from `checkpoint-2250`) under way | `--time 3:45:00`, about 3.0 GPU-h; `--requeue`, and a pass whose json exists is skipped, so a preemption resumes |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h (`--gres=gpu:0`) |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written: it broke the 1-submission cap and `afterok` cannot gate on numbers (known_issues row 105) |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205425, 205426,
205957-205959, 205969, 206056, 206202, 206225, 206228, 206245, 206247, 206259, 206340) plus the Reranking project's
jobs and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | (a) **PASSED** (206311). (b) running (206364), plumbing half cleared | read both record counts (`360` each) in `expQ/passes/recall/c2250_docqa.json` and `c2489_docqa.json`; if both are 360, gate 0 is closed and arm A may start |
| **A. two passes** (fresh from stage 1, one linear schedule) | not started; waiting on gate 0(b) | next submission after gate 0 closes: the **20-step smoke**, `expmon launch --exp passes --stage A_smoke --time 1:30:00 scripts/passes/pt_passes.sbatch 2 20` (the launcher runs its own config check and exits 3 on any difference but `num_train_epochs` + `max_steps`). The full run follows one wake later: `… --stage A --time 3-12:00:00 scripts/passes/pt_passes.sbatch 2` (4,978 steps = 318,578 rows = 2 passes). The cap of 1 submission per wake forbids chaining them in one wake |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **C. control reads on the 5,000 questions** | not started; pointer dirs ready | runs during arm A's training (law: "while waiting"), 3 GPU-h, one submission per seed: `expmon launch --exp passes --stage C_s42 --env MNT=512 --exclude='homer-[005-009]' --time <measured> scripts/lowrate/eval_rate.sbatch /beegfs/scratch/user/hdejean/pisco/expQ/passes/ctl_D_s42/model pisco PX=1003520 /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m` |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign (one acknowledged `CANCELLED OK (self-cancelled)` for 206313).
  Daemon 204808 RUNNING, last scan 21 min before the wake.
- Gate 0(b) landed immediately on homer-010 and was past model load, LoRA merge and the plumbing pass at 4 minutes.
- Capacity at launch: 5 free GPUs across `gpu`/`gpu-be`; 826 G free under the project root (floor 200 G).
- Wall-time basis, measured not guessed: a 360-page document pass took 5,067 s / 5,098 s / 4,816 s (jobs 198524,
  200735) and a load + 5-page plumbing pass 3:08 (job 204717) ⇒ 179 min, `--time 3:45:00` = 1.25 ×.
- Context for gate 0(b)'s slope, which reports and decides nothing: between the two checkpoints the schedule has
  fallen to near zero (learning rate 3.05e-6 at step 2250, 1.27e-7 at 2480, against a 3e-5 peak) and the loss is flat
  there (mean of the last 10 logged points 0.8542 vs 0.8559; `expQ/firstshot/D/checkpoint-*/trainer_state.json`).
  A flat slope there says nothing about a second pass run at full rate.

## Spend
- **0.0 GPU-h of 200 spent; about 3.0 GPU-h in flight** (gate 0(b)). 3 cells of CAMP_MAX_CELLS=26, 1 submission this
  wake of CAMP_MAX_SUBMIT_PER_WAKE=1.
- Wake 1's projection of 3.2 GPU-h for gate 0(b) is replaced by 3.0, from per-pass rather than per-page measurement.
- The pre-authorised control re-read (≤ 4 GPU-h) is **not** triggered: every checksum matches.

### The four preflight jobs under `expQ/passes/` (the verifier's second point, answered)
`204714`, `204715`, `204716` (CPU config checks, 41 / 40 / 46 s, no GPU) and `204717` (the 5-page plumbing smoke,
3:08 on one A100) ran on **2026-12-24 at git 1317c1b under the label `evalcheck`, stage `smoke_passes`**
(`.expmon/runs.jsonl:1562-1565`) — the pisco chat's own preflight of the three launchers, before this campaign was
armed. They are therefore correctly absent from this campaign's grid and from its spend line; the law names
`evalcheck` and `bigeval` as the chats' labels. What they prove, and this campaign relies on: all three config checks
read `1 difference / 0 unexpected` for arm A, `2 / 0` for arm B continued and `3 / 0` for a finetune from A, and the
recall launcher's plumbing pass already cleared on `checkpoint-2250`.

## Deviations this wake, stated plainly
- None. One submission, inside the cap; no code written or edited (CAMP_PATCH_LINES=0 respected); the two new files
  under `expQ/passes/` are check artifacts and two `model` symlinks, not code.
- One wasted turn: a long `expmon note` was refused for length and had to be re-sent with `--long`. That is
  known_issues row 98, which this wake did not consult first. Two new rows were added (the four-of-six md5 finding,
  the 400-character news cap).

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is far off — arm A has not started.
