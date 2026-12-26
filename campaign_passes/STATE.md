# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 · 2026-12-26 12:40 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED.** The second control read landed
  this wake (job 206773, COMPLETED 0:0 01:25:47 homer-013 = 1.43 GPU-h). The one-pass control finetune `ft_D_s43`
  scores judge accuracy **.6684** on the 5,000 document questions of `eval_data/mm_docqa_5000_bal_1m` (infographics
  .5117, scanned pages .7377, slides .7558), at 8 tokens per slot and **107.1 slots per page** (`mems_used` mean
  428.4 over 4 pages, `n_images` 4 on every row). All three checks the law puts on a control read PASS, as at seed 42.
  - *(1) Health:* 5,000 / 5,000 rows judged, `judge_unparseable` 0, 0 `exceeds`, 0 traceback / 0 OOM, 0 empty
    predictions, longest answer 685 characters (mean 16.6) so 0 of 5,000 near the 512-token cap
    (`expQ/lowrate/eval_rate_206773.out`, summary block at :5531-5551).
  - *(2) Pairing — the check that could have sent this campaign to BLOCKED.md:* the 1,500 gating rows inside the
    5,000 give back the model's stored 1,500-question file **exactly** — .646 vs .646, **+0.000 pt**
    [+0.000, +0.000], **0 won / 0 lost of 1,500 paired**, identical per source (infographics .500, scanned .712,
    slides .726) → **0 verdicts differ** (`expQ/passes/armC_s43_pairing_check.txt`).
  - *(3) Known positive on this set:* uncompressed decoder **.817** (job 204890's file) minus this read =
    **+14.8 pt [+13.7, +16.0]** SE 0.6, 916 won / 174 lost, exact McNemar p < 0.001, n 5,000 paired; bar ≥ +10 pt →
    **PASS** (`expQ/passes/armC_s43_known_positive_5000.txt`). Per source: infographics +20.0 [+17.4, +22.4],
    scanned +14.8 [+12.9, +16.7], slides +9.8 [+7.9, +11.6].
  - **The two control seeds land 0.4 pt apart on the deciding set (.6648 / .6684)** against a measured standard error
    of 0.56 pt per seed, so the one-pass recipe's seed-to-seed spread is inside the read's own noise — which is what
    makes the owner's "pooled two-seed difference ≥ +2 pt" a bar worth reading.
  - Five of the six eval-code md5s are printed by each job's OWN log and all equal the control reads'
    (`eval_rate_206773.out:2-7`); both files carry `judge_prompt rubric` / `judge_model Qwen/Qwen3-8B`. The 4 GPU-h
    the law reserves for a control re-read stays unspent and is now very unlikely to be needed.
  - The verifier's one unprovable half is now a file: `expQ/passes/ctl_pointers.txt` section 4 (raw output in `pointer_check.txt`) records that
    `expQ/passes/ctl_D_s42/model` and `ctl_D_s43/model` are symlinks to `expQ/firstshot/ft_D_s42/model` and
    `ft_D_s43/model`, and that their connectors differ (md5 6b8d9d23 against f3bc774d) — so the two reads are of two
    different models, re-derivable from a stored artifact instead of a wake's prose.
- **GATE 0 IS CLOSED, NOW INCLUDING ITS LAST REPORTING READING (jobs 206311, 206364; the slope scored this wake at
  0 GPU-h).** Part (a): numbers with both neighbours in order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt
  [+2.8, +9.1]**, n 330 of 360 pages, bar ≥ +2.8; reference against itself 98.7% (bar ≥ 95); shuffled floor
  6.0 / 6.2 / 7.2% (bar ≤ 10). Part (b): plumbing printed `pages 5 words [78, 56, 18, 18, 32] stride {8}`
  (`expQ/passes/recall_206364.out:43`) and each pass wrote 360 records; the nine page-rebuild checksums job 206364
  printed are identical value for value to job 198524's (`recall_206364.out:4-12` against `recall_198524.out:4-12`).
- **The late-schedule slope decides nothing, and now says so with numbers** (`checkpoint-2489` − `checkpoint-2250`,
  paired per page, 360 gold pages, CPU 0 GPU-h): page words rebuilt **+0.2 pt [−1.8, +2.2]** (sign test p 0.95, 140
  pages better / 138 worse), numbers rebuilt −0.3 pt [−2.4, +1.8] (n 336), numbers with both neighbours in order
  −1.4 pt [−3.5, +0.6] (n 330), capitalised names in order +0.2 pt [−1.9, +2.2] (n 350) — every interval covers 0.
  Over those 239 steps the linear schedule holds the rate at ≈ 3.1e-6 against a 3e-5 peak, so **a flat slope there
  says nothing about a second pass at full rate**, which is what arm A is. It is kept because it shows the instrument
  returns a believable null: the two UNPAIRED means the job prints (189 against 195 rebuilt words per page) looked
  like a gain and, paired page by page, are +0.2 pt
  (`expQ/passes/g0b_slope_recall.txt`, `g0b_slope_binding.txt`).

**Open, and running**
- **Nothing is known yet about the campaign's question. No model with more than one pass of page pretraining exists.**
  The first one (arm A, two passes) is **TRAINING and healthy**: job 206620 on homer-012, **377 of 4,978 optimizer
  steps = 24,128 of 318,578 rows seen** at 12:27, **45.8 s per step** measured from the progress bar's own deltas
  between step 100 (1:25:26) and step 377 (4:56:52), which projects **63.3 h of the 84 h asked for**. Loss **0.9214**
  at the last logged point (ce .8126, kd .2177, grad_norm 5.7, lr 2.92e-5), **0 NaN / 0 inf** in any logged point, no
  OOM, no traceback, and `checkpoint-250` already written, so the resume path has something to resume from.
  **Due 2026-12-28 late evening** (58 h left at 12:30 on the measured pace).
  - Plumbing signal, deciding nothing (owner's rule: a training loss alone decides nothing): arm A's first pass sees
    the control's rows in the control's order, so the two losses must track each other, and they do — mean of the
    last ten logged points **1.0145** against the control D's **1.0188** over the same rows seen (epochs 0.113 to
    0.149, `expQ/firstshot/D/checkpoint-2489/trainer_state.json`).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206620 | **A, two passes (the main cell)** | RUNNING homer-012 | since 07:30:39 | 377 of 4,978 steps = 24,128 of 318,578 rows, 45.8 s/step | projects 63.3 h against `--time 3-12:00:00` (84 h); `--requeue`, resumes from its last `checkpoint-N` |
| 206773 | **C, control read seed 43** | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | **C, control read seed 42** | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205959, 205969,
206259, 206615, 206616, 206768, 206769, 206772) plus the Reranking project's jobs (198427, 206233-206237, 206523,
206545, 206546) and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364); its reporting slope is now scored too | none |
| **C. control reads on the 5,000 questions** | **CLOSED — both seeds read and clean** (.6648 / .6684; 206673, 206773) | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINING** (206620), 24,128 of 318,578 rows at 12:27, due 2026-12-28 late evening | the health list when it ends (4,978/4,978 steps = 2 passes, 0 NaN, config check 1 difference / 0 unexpected, task mix = D's, `global_step` rising across any resume), **then gate 1 — a stop** |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## The gate-1 launch plan, settled this wake so the next wake can execute it at once
Gate 1 needs two jobs and `CAMP_MAX_SUBMIT_PER_WAKE=1` allows one per wake, so the order is fixed here:
1. **Recall, ONE job, THREE specs** (the launcher takes several `NAME:ARM:SET[:PER_SOURCE]` specs and reads them on
   one node, which is what makes them pair — the lesson of gate 0(b) and of `docs/batching_diagnosis.md`):
   `a_docqa:$R/expQ/passes/A/model:mm_docqa_1500_1m:120` · `a_dense:$R/expQ/passes/A/model:slotcheck_dense100_heldout:100`
   · `d_dense:$R/expQ/firstshot/D/model:slotcheck_dense100_heldout:100`.
   The third spec is needed because **D's dense-100 rebuild is NOT on disk** (`expQ/firstshot/recall/` holds
   `d_docqa.json`, `d_heldout.json`, `d_newtypes.json` and no dense file), while D's gold-page file
   `expQ/firstshot/recall/d_docqa.json` is. Reading both dense sides in the arm's own job is cheaper than a separate
   D cell and pairs better. `--time` to be re-derived next wake from gate 0(b)'s measured 1 h 20 min per 360 pages
   plus load (560 pages ⇒ about 2 h 20 min × 1.25 ≈ 2 h 55 min; the launcher's own `#SBATCH --time` is 2:15:00, so
   `--time` must be passed), `-p gpu-be --exclude='homer-[005-009]'`.
2. **The no-finetune read** of arm A's stage-2 model on the 1,500 document questions
   (`scripts/longdoc/eval_seq.sbatch`, `--env MNT=512 --env PX=1003520`, `-p gpu-be --exclude='homer-[005-009]'`),
   paired against D's stored read **.6033** (n 1,500, rubric judge, Qwen3-8B, 1,003,520 px — re-read from the file
   this wake: `expQ/qgen/D_s2/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`, job 201221).
Pairing references all exist today: `expQ/rebuild/recall/ref_docqa.json`, `ref_dense100.json`,
`expQ/firstshot/recall/d_docqa.json`. **Gate 1 stops the campaign if BOTH the gold-page recall and the no-finetune
read are inside ±1.2 pt** → BLOCKED.md with both readings and their CIs, recommendation "stop", NEXT
`waiting-owner`; `known_issues.md` row 1 requires campaign qv's counter-case to be quoted beside it.

## Why nothing was submitted this wake (the one submission went unused on purpose)
Arm A is the only training cell and needs no action for 58 h. Every gate-1 cell needs `expQ/passes/A/model`, which
does not exist yet. A dependent `--dependency afterok:206620` chain was considered and rejected: `afterok` fires on
exit 0, which cannot test the health list the law puts before gate 1's 3 GPU-h (4,978/4,978 steps, 0 NaN, config
check, task mix, `global_step` across resumes), and the `wake-when job:206620` contract already wakes this loop
within minutes of the run ending, at no cost. The two slope readings that were still outstanding were run in the wake
itself (stdlib, 0.7 s and 13.7 s single-core) instead of spending the submission on a CPU cell — recorded as
`known_issues.md` row 110.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign (`206620 RUNNING OK`). Daemon 204808 RUNNING, last scan 0 min before
  the wake.
- Arm A: 0 NaN / 0 inf in every logged loss point, 0 OOM, 0 traceback (grep -c on its own log); 45.8 s/step against
  the 48.9 s/step the one-pass control measured (job 199964), so the pace is the control's or a little faster.
- Arm C seed 43: exit 0, 5,000 / 5,000 rows judged, `judge_unparseable` 0, 0 `exceeds`, 0 answers near the cap, 0
  empty, mean answer 16.6 characters; compress 0.406 s and decode 0.366 s per question.
- Both files used by this wake's known positive carry the same judge (`judge_prompt rubric`, `judge_model
  Qwen/Qwen3-8B`), so `paired_judge.py` needed no override.
- Capacity: 1 free A100 cluster-wide at wake time; nothing of this campaign is pending. 698 G free under the project
  root (floor 200 G).

## Spend
- **6.08 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 smoke + 1.43 arm C seed 42 + 1.43 arm C seed 43); **arm A has
  burned 5.0 of its projected 63.3 h in flight**. **7 cells of `CAMP_MAX_CELLS=26`**; **0 submissions this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead: 3 for gate 1's two reads, 22 for the two finetunes, 7 for their four reads — about 106 GPU-h to arm A's
  decision, as the law budgeted.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h the law reserves for a control re-read.

## Deviations this wake, stated plainly
- No submission, no code written or edited (`CAMP_PATCH_LINES=0` respected), no campaign-owned job killed, no file
  touched outside `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- Four read-only analyses were run in the wake with `python3 -I` instead of through SLURM: two
  `scripts/paired_judge.py` comparisons (stdlib, 2 × 2.5 MB JSON, ~2 s each), `scripts/longdoc/recall_pair.py`
  (0.7 s) and `scripts/evalcheck/binding.py` (13.7 s, the longest). All are stdlib-only by their own docstrings, load
  no dataset, no model and no GPU; outputs were `tee`d to artifacts under `expQ/passes/`. The 13.7 s one is the
  heaviest thing this wake put on the login node.
- `expmon curves` is unusable here (`EXP_CURVES_CMD not set`, and `.expmon.conf` is outside `CAMP_WRITE_ROOTS`), so
  the law's curve deliverable was met by hand from HF Trainer's own records. Logged as a +1 on open gripe c83e537c
  (entry 772353bd) with a concrete suggestion: a built-in `--from-log` fallback parsing `{'loss': …, 'epoch': …}` and
  `trainer_state.json` `log_history`.
- `expmon display --exp passes` first built the page WITHOUT its results table (`0 results + 7 runs`): the wake's
  shell has no `~/.pixi/bin` on PATH while `.expmon.conf` sets `EXP_ENV='… pixi run'`, so `expmon results` died with
  `env: 'pixi': No such file or directory` and the empty output was read as "no results". Rebuilt as
  `PATH=$HOME/.pixi/bin:$PATH expmon display --exp passes` → 84 results + 7 runs, the campaign's own `ctl_D_s42` /
  `ctl_D_s43` reads among them (`expmon results --exp <label>` ignores `--exp`, so the project's legacy rows ride
  along; the decisive tables stay in `docs/passes_results.md`). +1 on open gripe 57f13677 (entry 790227fd),
  `known_issues.md` row 111.
- Files written: `docs/passes_results.md` (the law's named deliverable — "Where it stands", section 2's slope block,
  section 2b's health line and section 4's control-read block rewritten, not appended),
  `expQ/passes/armC_s43_pairing_check.txt`, `armC_s43_known_positive_5000.txt`, `g0b_slope_recall.txt`,
  `g0b_slope_binding.txt`, `pointer_check.txt`, `known_issues.md` (3 new rows), `display_passes.html`, this file.
- Posted to the three sibling campaigns that depend on this one (`expmon handoff tell`, news nae4409): both control
  seeds' numbers on the deciding set and the fact that a 1,500- and a 5,000-question read of the same model agree
  verdict for verdict at both seeds.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A
answers, which is 2026-12-28 late evening at the earliest.
