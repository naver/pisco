# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 · 2026-12-28 23:25 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the two-pass training run ENDED, healthy — and the first reading of it is launched

The wake condition `wake-when job:206620` fired. Job 206620 ended **COMPLETED 0:0** at 2026-12-28 23:19 after
2 d 15 h 48 min on one A100 = **63.8 GPU-h** (projected 63.7 two days earlier), in ONE segment, with no preemption and
no resume. The campaign's first trained arm exists: `expQ/passes/A/model`.

The wake's single allowed submission went to **gate 1's first read** (job 208321, RUNNING on homer-018).

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **ARM A — TWO PASSES OF PAGE PRETRAINING — IS TRAINED, AND ITS HEALTH PASSES ON EVERY LINE OF THE LAW**
  (job 206620, 63.8 GPU-h; evidence `expQ/passes/armA_health_206620.txt`, re-derivable line by line from
  `expQ/passes/pt_passes_206620.out`):
  - **2 of 2 passes = 318,578 rows seen** (4,978 of 4,978 optimizer steps, final epoch exactly 2.0; the training set
    is 159,289 rows = the 159,353 first-shot rows minus the 64-row in-training eval split).
  - **0 NaN / 0 inf** in all **527** logged points, **0** out-of-memory, **0** traceback.
  - Config check against the one-pass control's recorded configuration: **`1 difference(s), 0 unexpected -> OK`** —
    the arm's one knob, `hf_training.num_train_epochs` 1 → 2.
  - **The realised task mix equals the control's to 0.1 pt on all five tasks** (arm A, 286,640 draws over 8 worker
    counters, against control D job 196755, 143,398 draws over 4): text 51.8 / 51.7, page rebuild 20.7 / 20.8,
    describe 13.7 / 13.7, find 9.1 / 9.2, page continuation 4.6 / 4.6. So the longer run drew the same tasks in the
    same proportions — no unlisted second difference.
  - The saved model's `config.json` is **content-identical** to the control's (`expQ/firstshot/D/model/config.json`,
    json diff on sorted keys: no difference) — same 8 tokens per slot, spread layout, 1,003,520 px, fp32 trainable /
    bf16 frozen base — so both can be read by the same code and paired.
  - **This is health, not a result.** A training loss decides nothing here (owner, 2026-12-24).
- **The second pass ran, and its lower loss cannot be read as "the model learned the repeated rows"** (correction
  owed to the read-only verifier of 2026-12-28, accepted in full). Mean logged training loss **0.797 over the second
  pass (n 279 points) against 0.945 over the first (n 248)**; 0.822 against 0.953 in matched 25–35% windows; whole-run
  average 0.8718. **Three causes are mixed and these records separate none of them:** (1) the model has seen the rows
  before; (2) the single linear schedule decayed the rate over the same span (2.68e-5 → ≈ 1.05e-5 → 5.7e-8);
  (3) **the rows themselves differ** — the Trainer re-permutes the dataset at every epoch and the pretraining collator
  re-draws each row's task, so the same window of the two passes is not the same pages with the same targets.
  (`expQ/passes/armA_curve_vs_D.txt`, appendix of this wake.)
- **Gradient spikes in the first pass were bounded and left no mark** (same appendix, full-run figures replacing wake
  8's partial ones): median gradient norm over the shared first pass **1.56** for arm A against **0.95** for the
  control, 6 logged points above 20 against 2, largest 127.6 against 31.7, both runs clipping at
  `max_grad_norm: 1.0` so every quoted value is pre-clipping. Around each of the four largest spikes the loss stays
  inside the band the run shows at that point in the schedule, with no step change: 0.768–0.957 around the three near
  epoch 0.74–0.76, and 0.921–1.151 around the one at epoch 0.14 where the loss was still falling. Median gradient norm
  falls to 0.77 over the second pass.
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773, 1.43 GPU-h
  each; all three checks verified read-only on 2026-12-28). One-pass control finetunes on the 5,000 document
  questions of `eval_data/mm_docqa_5000_bal_1m`: judge accuracy **.6648** (seed 42) and **.6684** (seed 43).
  Health 5,000/5,000 judged, 0 unparseable, 0 `exceeds`, 0 near the 512-token cap. **Pairing: the 1,500 gating rows
  inside the 5,000 give back each model's stored 1,500-question file with 0 won / 0 lost of 1,500 at both seeds.**
  Known positive: uncompressed decoder .817 minus the control = **+15.2 pt [+14.0, +16.4]** and **+14.8 pt
  [+13.7, +16.0]**, bar ≥ +10 → PASS (`expQ/passes/armC_s4{2,3}_{pairing_check,known_positive_5000}.txt`).
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5 pt, 95% CI [−0.6, +1.3], 307 won / 289 lost of 5,000, exact McNemar
  p 0.486. One SOURCE can still swing nearly 2 pt (infographics +1.8 [+0.1, +3.7]), so per-source rows report and
  never decide.
- **Compression held constant, recomputed over all 5,000 rows** (`expQ/passes/armC_slots_per_page.txt`): every
  question carries exactly 4 pages, each control read used **2,141,991 slots over 20,000 pages = 107.10 slots per
  page**, at **8 tokens per slot**; both seeds identical to the decimal.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364). (a) Numbers with both neighbours in order, old stage-2 dataset
  39.0% → new 44.9% = **+5.9 pt [+2.8, +9.1]**, n 330 of 360 pages, bar ≥ +2.8; reference against itself 98.7%
  (bar ≥ 95); shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10). (b) Plumbing printed
  `pages 5 words [78, 56, 18, 18, 32] stride {8}` and each pass wrote 360 records; nine checksums equal job 198524's.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`, 360
  gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95, 140 better / 138 worse), numbers rebuilt
  −0.3 [−2.4, +1.8], numbers in order −1.4 [−3.5, +0.6], names in order +0.2 [−1.9, +2.2]. Over those 239 steps the
  rate was held near 3.1e-6 against a 3e-5 peak, so it says nothing about a second pass at full rate.

**Open, and running**

- **NOTHING IS YET KNOWN ABOUT THE CAMPAIGN'S QUESTION.** A two-pass model now exists; **no reading of it does.**
- **Gate 1, first read — RUNNING** (job 208321 on homer-018, launched 23:31, about 2.1 GPU-h, due ≈ 2026-12-29 01:50).
  One job, two passes of `scripts/passes/recall_passes.sbatch` (unedited): `a_docqa` = the 360 gold document pages of
  `mm_docqa_1500_1m` (120 per source) and `a_heldout` = the 100 held-out dense PDF pages of
  `slotcheck_dense100_heldout`, both rebuilt from arm A's slots alone. Its log already prints the nine code md5s
  **equal to job 198524's** (`expQ/passes/recall_208321.out:4-12`), so the files will pair with D's.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208321 | **A, gate 1(i): page rebuild** | RUNNING homer-018 | since 2026-12-28 23:31 | plumbing pass started; 2 passes to write (360 gold pages, then 100 held-out dense) | `--time 2:40:00` measured from job 200735 (same shape, 02:04:07) × 1.25; expect ~2.1 GPU-h |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h, health passes on every line; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs run under the labels `textonly` (207829 finetune, 207830 its chained read) or none
(the expmon daemon 204808), plus the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured, compression recomputed | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620, 63.8 GPU-h) | gate 1, now running its first half |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | released only if gate 1 does not stop; one submission per wake, so seed 42 first, then seed 43 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## The gate-1 plan, as corrected and now half executed
Gate 1 is a **stop**, not a pass. Two reads, and `CAMP_MAX_SUBMIT_PER_WAKE=1` makes them serial:

1. **Page rebuild — LAUNCHED this wake, job 208321.** One job, two specs, so both rebuilds are made on one node with
   one model-load pattern (the pairing lesson of gate 0(b) and `docs/batching_diagnosis.md`):
   `a_docqa:$R/expQ/passes/A/model:mm_docqa_1500_1m:120` (deciding half) and
   `a_heldout:$R/expQ/passes/A/model:slotcheck_dense100_heldout:100` (reports only, the memorisation read).
   Pairing references, all on disk and all md5-matched: `expQ/rebuild/recall/ref_docqa.json`,
   `expQ/rebuild/recall/ref_heldout.json`, `expQ/firstshot/recall/d_docqa.json` (job 198524),
   `expQ/firstshot/recall/d_heldout.json` (job 198525, the same nine checksums).
   **Two corrections to the plan STATE.md had carried since wake 7**, both made before a GPU-hour was spent:
   - *D's rebuild of the 100 held-out dense pages IS on disk* — it is named `d_heldout.json`, not `d_dense100.json`,
     because this project names the file after the pass, and `*_dense100.json` belongs to the DIFFERENT set
     `slotcheck_dense100`. The third spec the old plan budgeted is therefore dropped: **40 minutes of GPU saved.**
   - *The reference for that set is `ref_heldout.json`*, not `ref_dense100.json` (also a different set).
     Both corrections are in `known_issues.md` as one row.
2. **The no-finetune read — NEXT WAKE'S submission.** Arm A's stage-2 model read with no finetune at all on the 1,500
   document questions: `scripts/longdoc/eval_seq.sbatch`, `--env MNT=512 --env PX=1003520`,
   `-p gpu-be --exclude='homer-[005-009]'`, paired against D's stored read **.6033** (n 1,500, job 201221,
   `expQ/qgen/D_s2/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`).

**The stop rule, written before any of this data existed:** the finetunes start unless BOTH the gold-page rebuild and
the no-finetune read land inside ±1.2 pt of the control; the same stop fires if page word recall falls ≥ 3 pt with its
CI wholly below 0. **Either read landing outside ±1.2 pt releases the gate**, so if job 208321's gold-page reading is
outside the band the seed-42 finetune may be launched next wake and the no-finetune read follows after it — the law
asks for both readings, not for a fixed order. If the stop fires: BLOCKED.md with both readings and their CIs,
recommendation "stop", NEXT `waiting-owner`, and `known_issues.md` row 1 requires campaign qv's counter-case
(a flat pre-finetune read that still gave +2.6 pt after the finetune) to be quoted beside it.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`. Gate 1's two reads are two jobs, so the second one waits for the next wake; a
`--dependency afterok` chain would have spent two submissions, not one. No code was written or edited this wake
(`CAMP_PATCH_LINES=0` respected), so nothing was owed `--after-commit`.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING.
- Arm A, final: exit 0, 4,978/4,978 steps, 527 logged points with 0 NaN / 0 inf, 0 OOM, 0 traceback, 46.1 s/step
  against the one-pass control's 48.9 s/step (job 199964) — the pace was the control's or faster.
- Job 208321 printed its nine code md5s equal to job 198524's before starting its first pass.
- Capacity at wake time: 21 free GPUs across `gpu` / `gpu-be`, 2.2 T free under the project root (floor 200 G).

## Spend
- **69.9 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 smoke + 1.43 + 1.43 arm C + **63.8 arm A**); about **2.1 h in
  flight** (208321). **8 cells of `CAMP_MAX_CELLS=26`**; **1 submission this wake** of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's decision: ≈ 1.3 for the no-finetune read, 22 for the two finetunes, 7 for their four reads ≈ **30**,
  which lands the campaign near **102 GPU-h**, inside the 106 the law budgeted for arm A.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read.

## Deviations this wake, stated plainly
- One submission (208321), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- Read-only analyses ran in the wake with `python3 -I` instead of through SLURM: parsing arm A's own log (task mix,
  NaN scan, spike windows, per-pass means) and a json diff of two `config.json` files — stdlib, seconds, no dataset,
  no model, no GPU. Their output is written to artifacts under `expQ/passes/` so the read-only verifier can check it.
- Files written: `expQ/passes/armA_health_206620.txt` (new), an appendix in `expQ/passes/armA_curve_vs_D.txt`,
  `docs/passes_results.md` (rewritten in place: "Where it stands", section 2b now the completed-run health block,
  gate 1 now a section with its table and stop rule), `campaign_passes/known_issues.md` (one new row), this file.
- **The verifier's one downgrade is fixed, not argued**: every place that said the second pass's lower loss was
  measured "on the repeated rows" now says the windows hold different rows with different targets, and names the
  three mixed causes. Wake 8's partial gradient-norm and spike-band figures are replaced by the completed run's.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A's
gate 2, which is at least two finetunes and four reads away.
