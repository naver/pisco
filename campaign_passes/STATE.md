# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 11 · 2026-12-29 01:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: gate 1's page-rebuild read came back — and it releases the gate

The wake condition `wake-when job:208321` fired. The job ended **COMPLETED 0:0** after 2 h 13 min on homer-018 =
**2.23 GPU-h**. Its two readings were paired against the one-pass control on the frontend with `python3 -I`
(stdlib-only scripts, seconds; artifacts under `expQ/passes/gate1/`). **A second pass over the same page rows makes
the compressed slots hold markedly more of a page**, so gate 1's stop does not fire and the campaign may pay for the
finetunes. The wake's single allowed submission went to the 20-step finetune smoke the law requires before a full
training run (job 208399, RUNNING on homer-019).

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h;
  `expQ/passes/gate1/gate1_gold_A_minus_D.txt`). Share of the reference page's words rebuilt from the slots alone,
  360 gold document pages, paired page by page: two-pass arm A **.794** against one-pass control D **.749** =
  **+4.5 pt [+2.3, +6.7]**, 210 pages better / 88 worse, sign test p 1.2e-12. Per source: infographics +5.4
  (.605 → .659), scanned pages +4.3 (.793 → .836), slides +3.9 (.848 → .888). Pages whose own answer string appears
  in the rebuilt text: 208 → 225 of 360. **±1.2 pt was the "no change" band, so the gate is released.**
- **AND IT IS NOT MEMORISATION: +12.7 pt on 100 dense PDF pages no stage 2 ever trained on** (same job, same model
  load, `expQ/passes/gate1/gate1_heldout_A_minus_D.txt`): .826 against .699 = **+12.7 pt [+8.9, +16.6]**, 87 better /
  13 worse, sign p 1.3e-14 — almost three times the gain on the evaluation pages. A second pass buys a better
  page-rebuilding skill, not a stored copy of the rows it saw twice.
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own file paired against
  itself gives **+0.000 pt** on every row, 0 better / 0 worse — the +4.5 is not an artefact of the pairing script.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO, BETTER THAN THE FIRST-SHOT DATASET REBUILD DID**
  (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages, `scripts/evalcheck/binding.py`): numbers with both
  neighbours in order **44.9 → 52.8 = +7.9 pt [+5.4, +10.4]** (n 330 pages); numbers rebuilt at all +3.5
  [+0.8, +6.2]; numbers with their label words beside them +6.7 [+4.0, +9.4]; capitalised names in order +6.2
  [+4.2, +8.3]. Shuffle floors stay far below both models (numbers in order 7.1% control / 7.7% arm), so what moved
  is binding, not a larger bag of loose values. For scale: the whole first-shot dataset rebuild bought **+5.9 pt** on
  that same reading; **running the OLD dataset a second time buys +7.9 pt**, same 330 pages, same code.
- **THE FILES PAIR.** Job 208321 printed the nine recall code checksums; all nine shared paths are byte-identical to
  job 198524's, which wrote the control's rebuild files. (198524 prints its block five times — it was preempted and
  requeued — and each campaign's launcher prints its own path as a tenth line, so the two raw blocks differ while the
  nine shared pairs are equal; `known_issues.md` row added.)
- **Health of job 208321**: plumbing printed `pages 5 words [79, 58, 18, 22, 32] stride {8}`, both passes wrote their
  full record count (`a_docqa.json` 360, `a_heldout.json` 100), 0 traceback, 0 OOM, exit 0.
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE OF THE LAW** (job 206620, 63.8 GPU-h, one segment, no
  preemption; `expQ/passes/armA_health_206620.txt`): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978 optimizer
  steps, final epoch exactly 2.0); 0 NaN / 0 inf in 527 logged points; 0 OOM; 0 traceback; config check
  **1 difference, 0 unexpected** (`hf_training.num_train_epochs` 1 → 2, the arm's one knob); saved `config.json`
  content-identical to the control's. Model at `expQ/passes/A/model`.
- **The realised task mix equals the control's to 0.1 pt on all five tasks, re-derived this wake in a form anyone can
  repeat** (`expQ/passes/armA_taskmix_pooled.txt`, which carries the script verbatim): pool the LAST
  `[mm-pretrain] task counts pid=…` line of EVERY worker pid (arm A shows 8 counters because the data loader
  re-creates its 4 workers at the pass boundary; the one-pass control shows 4). Folding `image_ae_over_cap` back into
  page rebuild (280,016 / 140,008 draws): text **53.0 / 52.9**, page rebuild **18.8 / 18.9**, describe **14.1 / 14.1**,
  find **9.4 / 9.4**, continuation **4.8 / 4.7**. Counting it as its own draw (286,640 / 143,398, wake 10's
  denominator): 51.8 / 51.7, 20.7 / 20.8, 13.7 / 13.7, 9.1 / 9.2, 4.6 / 4.6. **Equal to 0.1 pt under either
  denominator** — no unlisted second difference. (This answers the read-only verifier's one downgrade of wake 10.)
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773, 1.43 GPU-h
  each). One-pass control finetunes on the 5,000 document questions: judge accuracy **.6648** (seed 42) and **.6684**
  (seed 43). Health 5,000/5,000 judged, 0 unparseable, 0 `exceeds`, 0 near the 512-token cap. Pairing: the 1,500
  gating rows inside the 5,000 give back each model's stored 1,500-question file with **0 won / 0 lost of 1,500 at
  both seeds**. Known positive: uncompressed decoder .817 minus the control = **+15.2 pt [+14.0, +16.4]** and
  **+14.8 pt [+13.7, +16.0]**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set** (`expQ/passes/armC_seed_spread_5000.txt`):
  seed 43 − seed 42 = **+0.4 pt**, paired SE 0.5, 95% CI [−0.6, +1.3], 307 won / 289 lost of 5,000, McNemar p 0.486.
  One SOURCE can still swing nearly 2 pt (infographics +1.8 [+0.1, +3.7]), so per-source rows report and never decide.
- **Compression held constant** (`expQ/passes/armC_slots_per_page.txt`): 2,141,991 slots over 20,000 pages =
  **107.10 slots per page** at **8 tokens per slot**, both seeds identical to the decimal.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order, old dataset 39.0% → new 44.9% =
  **+5.9 pt [+2.8, +9.1]** (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor 6.0 / 6.2 / 7.2%
  (bar ≤ 10); plumbing printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers** (`checkpoint-2489` − `checkpoint-2250`, 360
  gold pages, paired): page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95). Over those 239 steps the rate was held near
  3.1e-6 against a 3e-5 peak.

**Open, and running**

- **NOTHING IS YET KNOWN ABOUT THE ANSWERS — and that is the campaign's question.** Gate 1 measured what the slots
  *hold*, not what the model *answers*. This project has watched a +2.3-pt stage-2 head start become −0.9 / 0.0 pt
  after the question finetune (`docs/firstshot_dataset.md`), which is exactly why this law calls a pre-finetune gain
  a reason to continue and never a result. **Gate 2 decides**, and it is two finetunes (11 GPU-h each) and four
  judged reads away.
- **The 20-step finetune smoke — RUNNING** (job 208399, homer-019, launched 02:12, ~0.4 GPU-h, due ≈ 02:55).
  `scripts/passes/ft_passes.sbatch A 42 20`, writing `expQ/passes/ft_A_s42_smoke20/` (a different directory from the
  full run's, so it cannot collide).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208399 | **A-ft, 20-step smoke, seed 42** | RUNNING homer-019 | since 2026-12-29 02:12 | 20 steps to take | `--time 1:10:00` = 20 × 86 s/step (437 steps in 10:55:14, job 201166) + ~10 min model load, × 1.25 |
| 208321 | **A, gate 1(i): page rebuild** | COMPLETED 0:0 | 02:13:34 | 360 gold pages + 100 held-out dense pages written | verdict `best`, 2.23 GPU-h; +4.5 pt gold, +12.7 pt held-out, null control 0.0 |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h, health passes on every line; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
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
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED and released the gate** (208321) | the finetunes: smoke running, then seed 42, then seed 43 |
| **A-ft. finetunes from A**, seeds 42 / 43 | smoke 208399 running | if the smoke is clean, launch the full seed-42 finetune next wake, then seed 43 the wake after (one submission per wake) |
| **gate 1(ii), the no-finetune answer read** | **demoted to a report** — the law stops only if BOTH readings are inside ±1.2 pt, and (i) is at +4.5 | worth its 1.3 GPU-h, but it queues behind the two finetunes, which are the critical path |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers at gate 2 |

## How gate 1 was read, against the rule written before the data
The law: *"The finetunes start unless BOTH (i) on gold pages and (ii) are inside ±1.2 pt."* Read (i) is **+4.5 pt**,
outside the band, so the stopping condition is false whatever (ii) says, and the finetunes are released. The second
stop clause — page word recall ≤ −3 pt with its CI wholly below 0 — is the opposite sign and does not apply. Read
(ii) therefore stays in the plan as a **report**: it is the only reading that would say whether richer slots already
answer better *before* a finetune, which is interesting but no longer gates anything.

**The prediction this law wrote before any cell is right on gold pages.** It said arm A would raise page word recall
by **+2 to +5 pt**: measured **+4.5**. It is far UNDER on the held-out dense pages (+12.7, unpredicted). The rest of
the prediction — no-finetune documents +1 to +3 pt, gate 2 between 0 and +2 pt — is untested.

## Why exactly one submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1`. The law requires a CPU `cfg` cell **and** a 20-step smoke before a full training run.
The `cfg` cell for this exact cell already passed on 2026-12-24 (job 204716: `3 difference(s), 0 unexpected -> OK`,
which is also the law's finetune health line), so the one submission went to the smoke. A `--dependency afterok`
chain of smoke + full run would have spent two submissions, not one. No code was written or edited this wake
(`CAMP_PATCH_LINES=0` respected), so nothing was owed `--after-commit`.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign. Daemon 204808 RUNNING.
- Job 208321: exit 0, 02:13:34, both passes wrote their full record count, 0 traceback / 0 OOM, nine md5s equal to
  job 198524's.
- Null control inside the gate-1 analysis: the control file paired with itself = +0.000 pt, 0 better / 0 worse.
- `gpucap land a100 1` before the submission: `VERDICT: yes — 9 free node(s)`, per-user cap gpu 8 with 1 in use.
- Capacity at wake time: 24 free GPUs across `gpu` / `gpu-be`, 2.2 T free under the project root (floor 200 G).

## Spend
- **72.1 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 stage-2 smoke + 1.43 + 1.43 arm C + 63.8 arm A +
  **2.23 gate 1(i)**); about **0.4 h in flight** (208399). **9 cells of `CAMP_MAX_CELLS=26`**; **1 submission this
  wake** of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead to arm A's decision: 22 for the two finetunes, 7 for their four reads, 1.3 for the no-finetune report ≈ **30**,
  which lands the campaign near **102 GPU-h**, inside the 106 the law budgeted for arm A.
- Unspent and now very unlikely to be needed: the ≤ 4 GPU-h reserved for a control re-read; the 40-minute pass wake 10
  dropped when it found D's held-out rebuild already on disk.

## Deviations this wake, stated plainly
- One submission (208399), no code written or edited, no campaign-owned job killed, no file touched outside
  `expQ/passes/**`, `campaign_passes/**` and `docs/passes_results.md`.
- Read-only analyses ran in the wake with `python3 -I` instead of through SLURM: `scripts/longdoc/recall_pair.py`
  (0.7 s per pairing, stdlib, two ~550 KB JSONs), `scripts/evalcheck/binding.py` (14 s, 360 pages) and a stdlib
  parse of two training logs for the task mix. Both scripts declare themselves stdlib-only in their own docstrings
  and were run UNEDITED; `known_issues.md` already carries this as an allowed pattern. Every output is written to an
  artifact under `expQ/passes/` so the read-only verifier can check it.
- Files written: `expQ/passes/gate1/` (four artifacts: gold, held-out, binding, null control),
  `expQ/passes/armA_taskmix_pooled.txt` (new, carries its own script), `docs/passes_results.md` (rewritten in place:
  "Where it stands", the task-mix note, and section 3 now carries gate 1's four tables),
  `campaign_passes/known_issues.md` (two new rows), this file.
- One line posted to the sibling campaign `textonly` (`expmon handoff tell`, news `n76476d`), as the brief requires
  for a settled result it depends on.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A's
gate 2, which is two finetunes and four reads away.
