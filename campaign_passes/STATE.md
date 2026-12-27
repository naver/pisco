# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 · 2026-12-27 13:00 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773, 1.43 GPU-h
  each). The one-pass control finetunes read, for the first time, on the 5,000 document questions of
  `eval_data/mm_docqa_5000_bal_1m`: judge accuracy **.6648** at seed 42 and **.6684** at seed 43, 8 tokens per slot,
  107.1 slots per page. All three checks the law puts on a control read PASS at both seeds:
  - *(1) Health:* 5,000 / 5,000 rows judged, `judge_unparseable` 0, 0 `exceeds`, 0 traceback / 0 OOM, 0 empty
    predictions, longest answer 761 / 685 characters so 0 of 5,000 near the 512-token cap
    (`expQ/lowrate/eval_rate_206673.out`, `_206773.out`, summary blocks).
  - *(2) Pairing — the check that could have sent this campaign to BLOCKED.md:* the 1,500 gating rows inside the
    5,000 give back each model's stored 1,500-question file **exactly** — .641 vs .641 and .646 vs .646,
    **+0.000 pt**, **0 won / 0 lost of 1,500 paired** at both seeds, identical per source
    (`expQ/passes/armC_s42_pairing_check.txt`, `armC_s43_pairing_check.txt`).
  - *(3) Known positive on this set:* uncompressed decoder **.817** minus the control = **+15.2 pt [+14.0, +16.4]**
    (seed 42, 937 won / 177 lost) and **+14.8 pt [+13.7, +16.0]** (seed 43, 916 / 174), exact McNemar p < 0.001,
    n 5,000 paired, bar ≥ +10 pt → **PASS** (`armC_s42_known_positive_5000.txt`, `armC_s43_known_positive_5000.txt`).
- **HOW FAR APART TWO SEEDS OF ONE RECIPE LAND ON THE DECIDING SET — NOW MEASURED HERE, NOT TRANSFERRED** (this
  wake, CPU, 6 s, 0 GPU-h; `expQ/passes/armC_seed_spread_5000.txt`). The two control finetunes differ only in their
  training seed, so pairing them question by question measures the noise an arm's gain must beat: seed 43 − seed 42
  = **+0.4 pt, paired SE 0.5 pt, 95% CI [−0.6, +1.3], 307 won / 289 lost of 5,000 paired, exact McNemar p 0.486** —
  **two seeds of one recipe are not shown to differ**. The 0.5-pt paired SE measured on THESE two models matches the
  0.54 pt the set's own power study measured on a different pair (`docs/big_document_test.md` section 3), so the
  owner's bar (pooled two-seed difference ≥ +2 pt, both seeds positive) is a bar an arm can clear only by moving
  something real. Warning the same table carries: one SOURCE can swing nearly 2 pt between seeds (infographics
  +1.8 pt [+0.1, +3.7]), so per-source rows report and never decide.
  *(This replaces the previous wake's provisional wording, which borrowed a 0.56-pt standard error from another
  recipe and ran no paired test — the verifier was right to downgrade it; the claim is now a direct measurement.)*
- **GATE 0 IS CLOSED IN BOTH PARTS** (jobs 206311, 206364). Part (a): numbers with both neighbours in order, old
  stage-2 dataset 39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 of 360 pages, bar ≥ +2.8; reference against
  itself 98.7% (bar ≥ 95); shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10). Part (b): the plumbing pass printed
  `pages 5 words [78, 56, 18, 18, 32] stride {8}` (`expQ/passes/recall_206364.out:43`) and each pass wrote 360
  records; the nine page-rebuild checksums equal job 198524's (`expQ/passes/g0b_md5_check.txt`, 9 of 9).
- **The late-schedule slope decides nothing, and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`,
  paired per page, 360 gold pages, 0 GPU-h): page words rebuilt **+0.2 pt [−1.8, +2.2]** (sign test p 0.95, 140
  pages better / 138 worse), numbers rebuilt −0.3 pt [−2.4, +1.8] (n 336), numbers with both neighbours in order
  −1.4 pt [−3.5, +0.6] (n 330), capitalised names in order +0.2 pt [−1.9, +2.2] (n 350) — every interval covers 0.
  Over those 239 steps the linear schedule holds the rate at ≈ 3.1e-6 against a 3e-5 peak, so **a flat slope there
  says nothing about a second pass at full rate**, which is what arm A is (`expQ/passes/g0b_slope_recall.txt`,
  `g0b_slope_binding.txt`).
- **Pairing protection, stated precisely** (correcting the previous wake's "five md5s all equal the control reads'",
  which the verifier downgraded — it overstated by one file). Of the six eval-code files `CAMPAIGN.md` names:
  **four** (`eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `pisco/model.py`
  2a1cc007) are printed by the earlier control reads' own logs (199747 / 199748 / 201221) and are byte-identical
  today; the arm-C launcher prints a **fifth** (`pisco/mm_collator.py` 5a8bb256) in each of its own two logs,
  identical between them; that fifth and the sixth (`scripts/paired_judge.py` b1b5135d) appear in no control read's
  log and rest on git provenance (no commit since those reads' commits, working tree clean) plus job 198524's log
  (`expQ/passes/armC_md5_check.txt`). The direct evidence of pairing is stronger than any of this: 0 verdicts differ
  of 1,500 at both seeds. The 4 GPU-h the law reserves for a control re-read stays unspent.

**Open, and running**
- **Nothing is known yet about the campaign's question. No model with more than one pass of page pretraining
  exists.** Arm A (two passes) is **TRAINING, healthy, 46% done**: job 206620 on homer-012, **2,291 of 4,978
  optimizer steps = 146,624 of 318,578 rows seen = 0.92 of its FIRST pass** at 12:56, **46.0 s per step** measured
  over the 1,914 steps since the last wake, which projects **63.6 h of the 84 asked for**, **34.3 h left**, due
  **2026-12-28 late evening**. 0 NaN / 0 inf in all 229 logged points, 0 OOM, 0 traceback, `checkpoint-2250`
  written so the resume path has something recent to resume from. Last logged point: loss .9242 (ce .8422, kd .164,
  grad_norm 1.37, lr 1.706e-5). **The second pass — the thing the campaign asks about — begins in about 2.5 h.**
  - Plumbing signal, deciding nothing (owner: a training loss alone decides nothing): arm A's first pass sees the
    control's rows in the control's order, and the two losses track each other within 0.02 all through the pass —
    1.029 / 1.027 at 10–15% of a pass, 0.875 / 0.864 at 45–55%, 0.866 / 0.844 at 85–93% (arm A / control D,
    `expQ/passes/armA_curve_vs_D.txt`). Arm A sits slightly **above** late in the pass for the reason that IS the
    arm: one linear schedule stretched over two passes still holds lr at 1.76e-5 where the one-pass control has
    decayed to 3.49e-6. Same cause for the gradient norms (median 1.65 against D's 0.96, 6 points above 20 against
    2, largest 127.6 against 31.7) — both runs clip at `max_grad_norm: 1.0`, so a spike is bounded and none moved
    the loss.
  - A consequence of the single listed difference, written down so no later reader calls it an unlisted one: warm-up
    is configured as a share of the schedule (`warmup_steps: 0.05`), so arm A warms up over ≈ 249 steps where the
    one-pass control took ≈ 124. That is the same setting producing a longer schedule — exactly what "one linear
    schedule over two passes" means.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206620 | **A, two passes (the main cell)** | RUNNING homer-012 | since 2026-12-26 07:30:39 | 2,291 of 4,978 steps = 146,624 of 318,578 rows, 46.0 s/step | projects 63.6 h against `--time 3-12:00:00` (84 h); `--requeue`, resumes from its last `checkpoint-N` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs run under the labels `textarm` (206915 finetune, 206916 its chained read) or
none (the expmon daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364); its reporting slope is scored | none |
| **C. control reads on the 5,000 questions** | **CLOSED — both seeds read, clean, and their seed spread now measured** (.6648 / .6684, difference +0.4 pt p 0.49) | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINING** (206620), 146,624 of 318,578 rows at 12:56, due 2026-12-28 late evening | the health list when it ends (4,978/4,978 steps = 2 passes, 0 NaN, config check 1 difference / 0 unexpected, task mix = D's, `global_step` rising across any resume), **then gate 1 — a stop** |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## The gate-1 launch plan (settled wake 7, unchanged; the next wake executes it)
Gate 1 needs two jobs and `CAMP_MAX_SUBMIT_PER_WAKE=1` allows one per wake, so the order is fixed:
1. **Recall, ONE job, THREE specs** (one node, which is what makes them pair — the lesson of gate 0(b) and of
   `docs/batching_diagnosis.md`): `a_docqa:$R/expQ/passes/A/model:mm_docqa_1500_1m:120` ·
   `a_dense:$R/expQ/passes/A/model:slotcheck_dense100_heldout:100` ·
   `d_dense:$R/expQ/firstshot/D/model:slotcheck_dense100_heldout:100`. The third spec is needed because **D's
   dense-100 rebuild is NOT on disk** while its gold-page file `expQ/firstshot/recall/d_docqa.json` is.
   `--time` ≈ 2:55:00 (gate 0(b) measured 1 h 20 min per 360 pages; 560 pages ⇒ ≈ 2 h 20 min × 1.25; the launcher's
   own `#SBATCH --time` is 2:15:00, so `--time` MUST be passed), `-p gpu-be --exclude='homer-[005-009]'`.
2. **The no-finetune read** of arm A's stage-2 model on the 1,500 document questions
   (`scripts/longdoc/eval_seq.sbatch`, `--env MNT=512 --env PX=1003520`, `-p gpu-be --exclude='homer-[005-009]'`),
   paired against D's stored read **.6033** (n 1,500, job 201221,
   `expQ/qgen/D_s2/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`).
Pairing references all exist today: `expQ/rebuild/recall/ref_docqa.json`, `ref_dense100.json`,
`expQ/firstshot/recall/d_docqa.json`. **Gate 1 stops the campaign if BOTH the gold-page recall and the no-finetune
read are inside ±1.2 pt** → BLOCKED.md with both readings and their CIs, recommendation "stop", NEXT
`waiting-owner`; `known_issues.md` row 1 requires campaign qv's counter-case to be quoted beside it.

## Why nothing was submitted this wake (the one allowed submission went unused on purpose)
Arm A is the only training cell and needs no action for ~34 h. Every gate-1 cell needs `expQ/passes/A/model`, which
does not exist until arm A ends. A `--dependency afterok:206620` chain stays rejected for the reason wake 7 gave:
`afterok` fires on exit 0, which cannot test the health list the law puts before gate 1's 3 GPU-h, and the
`wake-when job:206620` contract wakes this loop within minutes of the run ending, at no cost. The two read-only
analyses this wake needed (the paired seed spread, the loss/grad-norm curve) are stdlib and ran in seconds in the
wake itself.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign (`206620 RUNNING OK`). Daemon 204808 RUNNING, last scan 5 min before
  the wake.
- Arm A: 0 NaN / 0 inf in 229 logged loss points, 0 OOM, 0 traceback (`grep -c -iE 'traceback|out of memory|cuda
  error'` on its own log = 0); 46.0 s/step against the 48.9 s/step the one-pass control measured (job 199964), so
  the pace is the control's or a little faster; `checkpoint-2000` and `checkpoint-2250` on disk.
- The two control reads and the uncompressed file all carry `judge_prompt rubric` / `judge_model Qwen/Qwen3-8B`, so
  `paired_judge.py` needed no override in any comparison this wake.
- Capacity: 2 free GPUs cluster-wide at wake time; nothing of this campaign is pending. 486 G free under the project
  root (floor 200 G).

## Spend
- **6.08 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 smoke + 1.43 arm C seed 42 + 1.43 arm C seed 43); **arm A has
  burned 29.4 of its projected 63.6 h in flight**. **7 cells of `CAMP_MAX_CELLS=26`**; **0 submissions this wake** of
  `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead: 3 for gate 1's two reads, 22 for the two finetunes, 7 for their four reads — about 106 GPU-h to arm A's
  decision, as the law budgeted.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h the law reserves for a control re-read.

## Deviations this wake, stated plainly
- No submission, no code written or edited (`CAMP_PATCH_LINES=0` respected), no campaign-owned job killed, no file
  touched outside `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- Two read-only analyses ran in the wake with `python3 -I` instead of through SLURM: `scripts/paired_judge.py` on
  the two control jsons (stdlib, 6.2 s) and a stdlib parse of the two runs' own training records (0.5 s). Both load
  no dataset, no model and no GPU; their outputs were written to artifacts under `expQ/passes/`.
- Files written: `expQ/passes/armC_seed_spread_5000.txt`, `expQ/passes/armA_curve_vs_D.txt`,
  `docs/passes_results.md` (the law's named deliverable — "Where it stands", section 2b's health block, section 4's
  seed-spread table and the two md5 sentences rewritten, not appended), this file.
- Posted to the three sibling campaigns that depend on this one (`expmon handoff tell`, news n47eac4): the measured
  seed-to-seed spread on the deciding set and the warning that a single source can swing 1.8 pt between seeds.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A
answers, which is 2026-12-28 late evening at the earliest.
