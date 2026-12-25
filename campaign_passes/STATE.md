# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 · 2026-12-26 07:10 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 0 IS CLOSED — the campaign may train (job 206364, COMPLETED 0:0, 02:49:20 on homer-010, 2.8 GPU-h).**
  Part (b), the instrument on a real stage-2 checkpoint, met both halves of the stop condition: the 5-page plumbing
  pass printed `pages 5 words [78, 56, 18, 18, 32] stride {8}` (`expQ/passes/recall_206364.out:43`) and **each pass
  wrote 360 records** — `expQ/passes/recall/c2250_docqa.json` and `c2489_docqa.json`, the 360 gold document pages
  rebuilt from `checkpoint-2250` and from `checkpoint-2489` in ONE job on ONE node, mean 195 rebuilt words per page
  in both (log lines 445, 847). Part (a) passed in wake 1 (job 206311, 0 GPU-h): numbers with both neighbours in
  order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 of 360 pages, bar ≥ +2.8 pt, with
  reference-against-itself 98.7% (bar ≥ 95) and the shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **Both pairing questions the verifier left provisional are now answered on disk, at 0 GPU-h.**
  - *Which model each arm-C pointer holds* (`expQ/passes/ctl_pointers.txt`): `ctl_D_s42/model` resolves to
    `expQ/firstshot/ft_D_s42/model` and `ctl_D_s43/model` to `ft_D_s43/model` (`readlink -f`); seed identity comes
    from each run's own hydra record, not its name — `ft_D_s43/.hydra/overrides.yaml` carries `+hf_training.seed=43`
    (and `training_config.yaml:24` reads `seed: 43`), while `ft_D_s42/.hydra/overrides.yaml` carries no seed
    override and no `pisco/configs/*.yaml` sets one, so that run took the HuggingFace default, 42. Both configs read
    `compr_rate 8`, decoder `Qwen/Qwen3.5-4B`, `mem_position_stride 8`.
  - *The two eval files no control read's log prints* (`expQ/passes/armC_md5_check.txt`, new section):
    `git log <c>..HEAD -- pisco/mm_collator.py scripts/paired_judge.py` is **empty** for all three reference commits
    (f15c672 of reads 199747 / 199748, dd0717c of 201221, 428feb5 of recall job 198524) and `git status --porcelain`
    on both files is empty. So all six files the law names are byte-identical to what every control read ran, by git
    as well as by md5 (5a8bb256, b1b5135d). **No control re-read is owed**; the 4 GPU-h reserved for one stays unspent.
- **The code the reads depend on has not moved** (wake 2, `expQ/passes/g0b_md5_check.txt`): the nine recall
  checksums are identical to job 198524's, which wrote the one-pass model's rebuild files, so every file this
  campaign compares pairs.

**Open, and running**
- **Arm A's 20-step smoke — job 206618, RUNNING on homer-012 since 06:59**, `scripts/passes/pt_passes.sbatch 2 20`.
  At 3 min it had loaded the dataset (159,289 train + 64 eval = the 159,353 rows) and printed the control's task mix
  `{'image_ae': 0.2, 'text': 0.5, 'image_cont': 0.05, 'desc': 0.15, 'find': 0.1}`; it was entering step 0 of 20.
  Due about **07:35**. It decides nothing — it proves the two-pass override is the only difference the config check
  finds before 71 GPU-h are committed.
- **No model with more than one stage-2 pass exists yet.** Nothing is known about the campaign's actual question.
- **Not yet scored, reports and decides nothing:** the paired slope `checkpoint-2489` − `checkpoint-2250` over the
  360 pages (a CPU cell, 0 GPU-h, queued behind the training launches by the 1-submission-per-wake cap). Over those
  239 steps the schedule holds the rate near 3.1e-6 against a 3e-5 peak and the loss is flat (0.8542 → 0.8559), so a
  flat slope there would say nothing about a second pass at full rate.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206618 | A smoke | RUNNING homer-012 | since 06:59 | dataset loaded, task mix = control's, step 0 of 20 | `--time 0:35:00` measured from the identical arm-D smoke 196713 (25:15 × 1.25); ≈ 0.42 GPU-h |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, gate 0 closed, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written: it broke the 1-submission cap and `afterok` cannot gate on numbers |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205957-205959,
205969, 206202, 206228, 206232, 206245, 206247, 206259, 206339, 206340, 206523, 206545, 206615, 206616) plus the
Reranking project's jobs and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none — the slope reading is reporting, not a decision |
| **A. two passes** (fresh from stage 1, one linear schedule) | smoke running (206618) | when the smoke ends: health list (20/20 steps, 0 NaN, config check **1 difference / 0 unexpected**, task mix = D's), then the one submission of the next wake is the full run — `expmon launch --exp passes --stage A --time 3-12:00:00 scripts/passes/pt_passes.sbatch 2` (4,978 steps = 318,578 rows = 2 passes, ≈ 68 h). If the config check reads anything but 1 difference / 0 unexpected, the arm does not start and BLOCKED.md says why |
| **C. control reads on the 5,000 questions** | ready, not started; pointers verified | runs during arm A's training (law: "while waiting"), 3 GPU-h, one submission per seed: `expmon launch --exp passes --stage C_s42 --env MNT=512 --exclude='homer-[005-009]' --time <measured> scripts/lowrate/eval_rate.sbatch /beegfs/scratch/user/hdejean/pisco/expQ/passes/ctl_D_s42/model pisco PX=1003520 /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m` |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING, last scan 13 min before the wake.
- Gate 0(b) ran clean end to end: `=== EXIT CODE 0 ===`, no requeue, both `wrote …json` lines present, MaxRSS
  11.5 G against `--mem 17G`. Its cost, 2.8 GPU-h, landed between the law's reserve (2.5) and wake 2's projection (3.0).
- Arm A's smoke landed immediately on homer-012 and was past model load and dataset load at 3 min.
- Capacity at launch: `gpucap land a100 1` = yes, 1 free A100 node, gpu QOS 4 of 8 used; 767 G free under the
  project root (floor 200 G).
- Wall-time basis for the smoke, measured not guessed: job 196713, the identical 20-step stage-2 smoke of the
  one-pass arm D (same start model, bs 8 × accum 8, px 1,003,520, fp32), took 00:25:15 with MaxRSS 34 G.

## Spend
- **2.8 GPU-h of 200 spent; about 0.4 GPU-h in flight** (the smoke). 4 cells of CAMP_MAX_CELLS=26; 1 submission this
  wake of CAMP_MAX_SUBMIT_PER_WAKE=1.
- Still unspent and now provably not needed: the ≤ 4 GPU-h the law reserves for a control re-read.
- Ahead: arm A's full run ≈ 68 GPU-h (the campaign's largest single cell), then 3 for the control reads, 3 for
  gate 1's reads, 22 for the two finetunes, 7 for their reads.

## Deviations this wake, stated plainly
- None. One submission, inside the cap. No code written or edited (CAMP_PATCH_LINES=0 respected); the three files
  written under `expQ/passes/` are check artifacts (`ctl_pointers.txt`, the new section of `armC_md5_check.txt`) and
  the results doc `docs/passes_results.md`, which the law names as the deliverable.
- One expmon gripe filed (gap): runs.jsonl stores only `git: <sha>+dirty` per run, so proving two reads pair means
  grepping md5 lines out of job logs by hand; suggested an `EXP_PAIR_FILES` list recorded at submit plus
  `expmon pairs <jidA> <jidB>`.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is far off — arm A has not
finished its smoke.
