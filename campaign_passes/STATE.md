# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 · 2026-12-26 10:35 · model claude-opus-5 · window open until 2027-03-24

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE DECIDING TEST IS NOW WIRED AND PROVEN TO PAIR — arm C seed 42 is read and all three checks the law puts on a
  control read PASS (job 206673, COMPLETED 0:0 01:25:50 homer-012 = 1.43 GPU-h).** The one-pass control finetune
  `ft_D_s42` scores judge accuracy **.6648** on the 5,000 document questions of `eval_data/mm_docqa_5000_bal_1m`
  (infographics .4937, scanned pages .7437, slides .7570), at 8 tokens per slot and **107.1 slots per page**
  (`mems_used` mean 428.4 over 4 pages, `n_images` 4 on every row).
  - *(1) Health:* 5,000 / 5,000 rows judged, `judge_unparseable` 0, 0 `exceeds` in the log, 0 of 5,000 answers near
    the 512-token cap (longest 761 characters, mean 16.1), 0 traceback / 0 OOM
    (`expQ/lowrate/eval_rate_206673.out`, summary block at its end).
  - *(2) Pairing — the check that could have sent this campaign to BLOCKED.md:* the 1,500 gating rows inside the
    5,000 give back the model's stored 1,500-question file **exactly** — .641 vs .641, difference **+0.000 pt**
    [+0.000, +0.000], **0 questions won / 0 lost of 1,500 paired**, and identical per source (infographics .480,
    scanned pages .738, slides .704). So **0 verdicts differ**, as `docs/big_document_test.md` section 3 requires
    (`expQ/passes/armC_s42_pairing_check.txt`; `scripts/paired_judge.py` keys on `query_id`, so the two files pair
    exactly the gating subset — its "3500 questions are in only one file" warning is expected here).
  - *(3) Known positive on this set:* uncompressed decoder **.817** (job 204890's file) minus this read **.665** =
    **+15.2 pt [+14.0, +16.4]** SE 0.6, 937 questions won / 177 lost, exact McNemar p < 0.001, n 5,000 paired;
    bar ≥ +10 pt → **PASS** (`expQ/passes/armC_s42_known_positive_5000.txt`). Per source: infographics +21.8
    [+19.2, +24.2], scanned pages +14.2 [+12.3, +16.0], slides +9.7 [+7.8, +11.6].
  - Five of the six eval-code md5s are printed by this job's OWN log and all equal the control reads'
    (`eval_rate_206673.out:2-7` — `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py` ef3c2b35,
    `scripts/judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256), both files
    carry `judge_prompt rubric` / `judge_model Qwen/Qwen3-8B`. The 4 GPU-h the law reserves for a control re-read
    stays unspent.
- **GATE 0 IS CLOSED — both parts passed (jobs 206311 and 206364), which is why the campaign is allowed to train.**
  Part (a), 0 GPU-h: numbers with both neighbours in order, old stage-2 dataset 39.0% → new 44.9% = **+5.9 pt
  [+2.8, +9.1]**, n 330 of 360 pages, bar ≥ +2.8 pt; reference against itself 98.7% (bar ≥ 95); shuffled floor
  6.0 / 6.2 / 7.2% (bar ≤ 10). Part (b), 2.8 GPU-h: the plumbing pass printed `pages 5 words [78, 56, 18, 18, 32]
  stride {8}` (`expQ/passes/recall_206364.out:43`) and **each pass wrote 360 records** — the 360 gold document pages
  rebuilt from `checkpoint-2250` and from `checkpoint-2489` in ONE job on ONE node. The nine page-rebuild checksums
  job 206364 printed are identical, value for value, to job 198524's (`recall_206364.out:4-12` against
  `recall_198524.out:4-12`), so these files pair with the one-pass model's reference reads.
- **The campaign's blocking known positive also holds on the 1,500 gating questions, at 0 GPU-h** (the law asks for
  it before any answer read is paid for): uncompressed .824 − `ft_D_s42` .641 = **+18.3 pt [+15.9, +20.5]**, 319
  won / 44 lost, n 1,500 paired, bar ≥ +10 → PASS (`expQ/passes/armC_known_positive.txt`). It now has its twin on
  the deciding 5,000 questions (+15.2 pt, above).

**Open, and running**
- **Nothing is known yet about the campaign's question.** No model with more than one pass of page pretraining
  exists. The first one (arm A, two passes) is **TRAINING and healthy**: job 206620 on homer-012, **219 of 4,978
  optimizer steps = 14,016 of 318,578 rows seen** at 10:28, **48.2 s per step** measured over its first 2 h 56 min,
  which projects **66.6 h of the 84 h asked for** — no segmenting needed unless it is preempted. Loss **1.012** at
  the last logged point against 1.312 at step 60, **0 NaN / 0 inf** in any logged point, no OOM, no traceback. Its
  single-difference start condition stands on its own log: `[config_check] 1 difference(s), 0 unexpected -> OK`
  against `expQ/firstshot/D/training_config.yaml`, the one difference `hf_training.num_train_epochs: 1 -> 2`
  (`pt_passes_206620.out:101-103`), bar opening at `0/4978` = 2 × the 2,489 steps of one pass. **Due 2026-12-29
  about 02:00.**
- **Arm C seed 43 is READING — job 206773, launched 10:30, this wake's one submission** (`scripts/lowrate/eval_rate.sbatch`
  unedited, md5 45f94e82; pointer `expQ/passes/ctl_D_s43/model` → `expQ/firstshot/ft_D_s43/model`; `--env MNT=512
  --exclude=homer-[005-009] --time 2:05:00`, `-p gpu-be`). Argv-for-argv the seed-42 cell with only the pointer
  changed (checked against the recorded run row of 206673). The same three checks will be read off it.
- **The paired slope `checkpoint-2489` − `checkpoint-2250` over the 360 pages is still unscored** — a CPU cell,
  0 GPU-h, queued behind `CAMP_MAX_SUBMIT_PER_WAKE=1`. It reports and decides nothing in either direction: over
  those 239 steps the linear schedule holds the learning rate near 3.1e-6 against a 3e-5 peak, and the training loss
  is flat there — **the mean of the last ten logged loss points is 0.8542 at `checkpoint-2250` and 0.8559 at
  `checkpoint-2489`** (means over ten points each, not a loss value at either step; corrected on the verifier's
  reading of 2026-12-26_1025). A flat slope at a near-zero learning rate says nothing about a second pass at full
  rate.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206620 | **A, two passes (the main cell)** | RUNNING homer-012 | since 07:30:39 | 219 of 4,978 steps = 14,016 of 318,578 rows, 48.2 s/step | projects 66.6 h against `--time 3-12:00:00` (84 h); `--requeue`, resumes from its last `checkpoint-N` |
| 206773 | **C, control read seed 43** | RUNNING | since 10:30 | started, model loading | last control read; `--time 2:05:00`, ≈ 1.5 GPU-h |
| 206673 | **C, control read seed 42** | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other jobs run under the labels `textarm`, `textonly`, `textslots` or none (205959, 205969,
206228, 206259, 206615, 206616, 206768, 206769, 206772) plus the Reranking project's jobs (198427, 206232, 206523,
206545) and the expmon daemon 204808. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none — the slope reading is reporting, not a decision |
| **A. two passes** (fresh, one linear schedule) | **TRAINING** (206620), 14,016 of 318,578 rows at 10:28, due 2026-12-29 ≈ 02:00 | the health list when it ends (4,978/4,978 steps = 2 passes, 0 NaN, config check 1 difference / 0 unexpected, task mix = D's, `global_step` rising across any resume), then gate 1 — a **stop**: the recall job and the no-finetune read, and if BOTH land inside ±1.2 pt the 22 GPU-h of finetunes do not start (BLOCKED.md, recommendation "stop") |
| **C. control reads on the 5,000 questions** | **seed 42 DONE and clean (.6648, 206673); seed 43 READING (206773)** | off 206773, the same three checks: health, the 0-verdicts-differ pairing check against `expQ/firstshot/ft_D_s43/eval/…mm_docqa_1500_1m.json` (stored .646), and the known positive (uncompressed .817 minus the read ≥ +10 pt). Then arm C closes and nothing else is launchable until arm A ends |
| **A-ft. finetunes from A**, seeds 42 / 43 | not started | gated by gate 1 |
| **B. four passes** | behind the single owner checkpoint | not reachable before arm A answers |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line for this campaign (`206620 RUNNING OK`). Daemon 204808 RUNNING, last scan 5 min before
  the wake.
- Arm A: 0 NaN / 0 inf in every logged loss point, no OOM, no traceback; 48.2 s/step over 219 steps against the
  48.9 s/step the one-pass control measured (job 199964), so the pace is the control's.
- Arm C seed 42: exit 0, 5,000 / 5,000 rows judged, `judge_unparseable` 0, 0 `exceeds`, 0 answers near the cap,
  mean answer 16.1 characters; compress 0.409 s and decode 0.359 s per question.
- Both answer files used by this wake's known positive carry the same judge (`judge_prompt rubric`,
  `judge_model Qwen/Qwen3-8B`), so `paired_judge.py` needed no override.
- Capacity: 2 free A100s cluster-wide at wake time; the seed-43 read landed immediately anyway. 718 G free under the
  project root (floor 200 G).

## Spend
- **4.65 GPU-h of 200 finished** (2.8 gate 0(b) + 0.42 smoke + 1.43 arm C seed 42); **≈ 65 GPU-h in flight** (arm A
  has burned 3.0 of its projected 66.6, arm C seed 43 1.5). **7 cells of `CAMP_MAX_CELLS=26`**; 1 submission this
  wake of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Ahead: 3 for gate 1's two reads, 22 for the two finetunes, 7 for their reads — about 106 GPU-h to arm A's
  decision, as the law budgeted.
- Still unspent: the ≤ 4 GPU-h the law reserves for a control re-read. It is now very unlikely to be needed — five of
  the six eval-code md5s came back equal from job 206673's own log, and the pairing check it exists to protect came
  back at 0 verdicts differing of 1,500.

## Deviations this wake, stated plainly
- None. One submission (the seed-43 control read), no code written or edited (`CAMP_PATCH_LINES=0` respected), no
  campaign-owned job killed, no file touched outside `expQ/passes/**`, `campaign_passes/**` and
  `docs/passes_results.md`.
- The two checks on job 206673 were run as plain `python3 scripts/paired_judge.py` (stdlib only, 2 × 2.5 MB JSON,
  about 2 s each, no pixi env / no dataset load / no GPU — the script's own docstring sanctions it), with both
  outputs `tee`d to artifacts under `expQ/passes/`. The wake's one submission went to the read itself.
- One expmon +1 filed on gripe 362c119a (entry ff9ab53f): `expmon handoff tell` refused a 589-character news line
  and posted nothing, and `--help` documents the 500-character overflow rule for `handoff add` but never states
  `tell`'s 400-character cap. Suggested: print the cap in `--help` and keep the text (first 400 characters as news,
  the rest into the detail, as `add` already does).
- Files written: `docs/passes_results.md` (the law's named deliverable — "Where it stands", the reference table and
  section 4's control-read block rewritten, not appended), `expQ/passes/armC_s42_pairing_check.txt`,
  `expQ/passes/armC_s42_known_positive_5000.txt`, `known_issues.md` (one new row), `display_passes.html`, this file.
- Posted to the three sibling campaigns that depend on this one (`expmon handoff tell`, news n294ffd): the control
  read's number on the deciding set and the fact that a 1,500- and a 5,000-question read of the same model agree
  verdict for verdict, so their stored 1,500-question reads pair with 5,000-question reads.

## Blockers / needs the owner
None. No BLOCKED.md. The single owner checkpoint of this law (arm B, four passes) is reachable only after arm A
answers, which is 2026-12-29 at the earliest.
