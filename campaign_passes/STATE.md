# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 · 2026-12-26 02:55 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The measuring instrument works (gate 0(a) PASSED, job 206311, 0 GPU-h, 31 s).** On 360 gold document pages the
  label-and-value check reproduces this project's recorded known positive to the decimal: numbers rebuilt with both
  neighbours in order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 pages, against a
  **≥ +2.8 pt** bar. Its two controls pass: reference transcription against itself 98.7% (bar ≥ 95) and the
  shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **The two stored reads of the old dataset are interchangeable (same job 206311).** `expQ/rebuild/recall/p_docqa.json`
  and `expQ/firstshot/recall/p2_docqa.json` agree to 0.1 pt on all six paired metrics, so the law's unresolvable path
  is a typo, not a missing file — CAMPAIGN.md:42 corrected this wake (a clarification, no bar touched).
- **Pairing protection holds, checked at 0 GPU-h before any cell.** All nine recall code checksums today equal those
  of job 198524, the job that wrote the files being compared (eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35,
  judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, mem_recall 9f241620,
  probe_mem_recall 14730fed, recall.sbatch ca2c425b).

**Open, and running**
- Nothing is running. Gate 0(b) — the instrument on a checkpoint — is ready to launch and is the next cell.
- **No model with more than one stage-2 pass exists yet.** Nothing is known about the campaign's actual question.

## Owned jobs (jobid | arm | state | elapsed | epoch or step/total | eta | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h (`--gres=gpu:0`) |
| 206313 | gate 0(b) | CANCELLED at 0 s by this wake | 00:00:00 | — | verdict `closed`, 0 GPU-h spent, nothing written — see "Deviations" below |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. 13 jobs of this project run under the labels `textarm`, `textonly`, `textslots` or none (205425, 205426, 205957,
205958, 205959, 205969, 206056, 206202, 206225, 206228, 206245, 206247, 206259) plus the Reranking project's jobs and
the expmon daemon 204808. They are not this campaign's work and were not touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | (a) **PASSED** (206311). (b) not run | launch (b): one job, 360 gold pages rebuilt from `checkpoint-2250` and `checkpoint-2489`. Its plumbing pass and 360-record counts are the remaining STOP condition |
| **A. two passes** (fresh from stage 1, one linear schedule) | not started; blocked on gate 0(b) | after gate 0(b): the CPU config check + a 20-step smoke, then the 4,978-step run (2 passes = 318,578 rows) |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **C. control reads on the 5,000 questions** | not started | runs during arm A's training (law: "while waiting"); 3 GPU-h; buys `ft_D_s42` / `ft_D_s43` on the deciding set, which has never been read |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING, last scan 23 min before the wake.
- Capacity at launch: 30 free GPUs across `gpu`/`gpu-be`; 835 G free under the project root (floor 200 G).
- Idle CPUs on `gpu-be` outside the excluded `homer-[005-009]`: 2 to 6 per node, so the cell asked for 2
  (known_issues row 39). It landed on homer-010 immediately and ran 31 s inside its 45-minute limit.
- Gate 0(a) record counts: 360 pages read; 336 carry a number, 330 one with both neighbours, 353 a capitalised name.

## Spend
- **0.0 GPU-h of 200** (gate 0(a) ran with `--gres=gpu:0`; the cancelled cell spent nothing). 2 cells of CAMP_MAX_CELLS=26.
- **Correction to the law's cost estimate, for the next wake:** gate 0(b) is projected at **≈ 3.2 GPU-h**, not the
  2.5 the arms table carries. Basis: job 200735 read 460 pages (360 + 100) in 2:04:07 on one A100 including two model
  loads and a plumbing pass ⇒ ≈ 0.25 min/page; gate 0(b) reads 720 pages plus three loads and a plumbing pass ≈ 3:10,
  so `--time 4:00:00` (× 1.25) and ≈ 3.2 GPU-h of real spend. Whole-campaign budget unchanged at 200 GPU-h.

## Deviations this wake, stated plainly
- This wake made **2 submissions against CAMP_MAX_SUBMIT_PER_WAKE=1**: 206311, then 206313 chained
  `--dependency afterok:206311`. Nothing refused it (griped as a defect). The wake killed 206313 at 0 s, before any
  resource was used, for two reasons: it broke the cap, and the chain was unsound anyway — `afterok` tests only the
  exit status, and `binding.py` exits 0 whether or not gate 0(a) meets its +2.8-pt bar, so 3.2 GPU-h would have been
  spent even on a FAIL the law says STOPS the campaign. Gate 0(b) is relaunched as its own cell next wake.
- Gate 0(a) needed a CPU runner, and this campaign owns none. It ran `scripts/qgen/cpu.sbatch` **unedited**
  (`--gres=gpu:0` is baked into it) with `-o` / `-e` redirecting its log into `expQ/passes/g0a_206311.out`, so every
  write of this campaign stayed inside its own directory. No code was written or edited this wake.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is far off — arm A has not started.
