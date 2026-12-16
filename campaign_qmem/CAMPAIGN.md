# CAMPAIGN qmem — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-10 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-03-10** (launches allowed through that day 23:59) · owner herve.dejean@naverlabs.com · wakes run `claude-opus-5-5`

## Mission
Successor of campaign 'qcomp' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_qcomp/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm.
**Question (owner, 2026-12-10, `campaign_qmem/QUESTION.md`):** can the QUESTION itself be given to the decoder as
`<MEM>` slots — compressed on its own, the documents still compressed without it (no OSCAR) — with only the chat
template and the answer instruction in plain text, **at no loss of accuracy** against today's plain-text question, and
**at what tokens-per-slot rate for the question**? The point is one uniform design (every input goes through slots).
**The number that decides it:** judge accuracy on documents, QC-finetune − control, paired per question, at BOTH seeds.
**Regime of every number:** judge accuracy in [0, 1], pt = .01, Qwen3-8B rubric judge (`scripts/judge_mm_docqa.py`,
greedy), **answer cap `MNT=512`** (campaign_longread/CAMPAIGN.md:11), paired per `query_id` by
`scripts/paired_judge.py` (bootstrap 95% CI + exact McNemar). Sets, n 1,500: documents `eval_data/mm_docqa_1500_1m`,
photos `eval_data/mm_naturalqa_1500`, text `eval_data/text_mrqa_ood_1500` (`CML=4096`); mixed n 500
`eval_data/slotcheck_docqa_imgtext_500` (`TOPK=8`, `CML=2048`, no `CHUNK`). `PX=1003520`, `TOPK=4`. Documents are
compressed at 8 tokens per slot = 107.7 slots per page, 430.7 per question; photos 52.9, text 53.3
(`docs/stage2_rebuild.md:91-92`). A question is 10-15 tokens, so at rate 8 it is 2-3 slots ≈ +0.5% of the prompt
(QUESTION.md:25-27): the gain in prompt length is negligible — uniformity is the aim, lost wording is the risk.
**Models, held fixed as campaigns longread and qcomp:** start `expQ/rebuild/P/model` (fp32 stage 2 of campaign
rebuild); control = its ordinary finetunes `expQ/rebuild/ft_P_s42/model` / `ft_P_s43/model`
(`scripts/rebuild/ft.sbatch P <42|43>`: 28,000 rows, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, ≈ 11 h on one A100).
**Headline score:** documents judge accuracy, `eval_data/mm_docqa_1500_1m`, n 1,500 paired — now **.650 / .646**, target **≥ .620 / .616** (seeds 42 / 43; the arm's lower 95% bound above control − 3 pt).
The bar is on the PAIRED DIFFERENCE, not on the arm's mean: QC-ft − control with its 95% CI lower bound above −3 pt
(.620 / .616 are only the control minus 3 pt, written for scale; an arm mean above them does not pass by itself).
Now = the control at the 512 answer cap (campaign longread arm C, health job 195859, 2026-12-10; at cap 32 it was
.649 / .645, `docs/stage2_rebuild.md:97, 100`); uncompressed decoder .824 on the same questions at cap 512. This campaign aims to HOLD that
score while the question stops being plain text: **target = QC-ft − control with the 95% CI's lower bound above
−3 pt at both seeds** (the owner's "at no loss of accuracy against today's plain-text question", QUESTION.md:12-13);
a gain ≥ +3 pt with the CI above 0 is reported as a bonus, never the aim.
**Owner rules that bind (QUESTION.md:41-44):** one variable per round; judge-scored paired gates; every capability read
on text, image and mixed documents; probe before training; no route-then-expand / raw-page proposals; document slots
stay question-free (no OSCAR); never compute on the login node.
**Code state:** the `compress_query` code is committed (251acd8, 2026-12-10) (`pisco/mm_collator.py`, `scripts/eval_mm_docqa.py`, `eval_mm_4b.sh`, `scripts/expmon_factors.py`,
`test_mm_collators.py`; 67/67 CPU tests green, job 195861, EXPERIMENTS.md:1986-1989). Every arm is a committed recipe
and the wake may not touch `pisco/**`.
If it replicates or extends a paper, `papers/<slug>.md` (`expmon paper`, skill `paper`) is the source of every number
quoted here — cite the card, not the PDF.

## Arms — what varies, what is held constant
The ONE change of arm Q is the Hydra append form `+collator_kwargs.compress_query=true` at finetune (a plain override
fails: job 171696, EXPERIMENTS.md:152) and `QC=1` at eval (`eval_mm_4b.sh`:52-53 → `--compress_query`, file suffix
`_qc`, factor `compress_query=1`). Training and eval build the question's slots through the same helper
(`MultimodalFineTuningCollator.query_chunks`, `pisco/mm_collator.py:582-597`; eval `scripts/eval_mm_docqa.py:277-279`).
| arm | recipe file (committed) | factors (what varies) | held constant | gate (metric ≥ X vs whom) | budget (GPU-h) |
|---|---|---|---|---|---|
| U. unit tests (CPU, with G0) | `test_mm_collators.py` (run, never edit) via `scripts/qmem/tests.sbatch` (to write) | — | — | 67/67 green incl. the five `compress_query` tests (`test_mm_collators.py:560-614`); red → BLOCKED.md (`pisco/**` is never-patch) | 0 |
| G0. shake-out | `scripts/qmem/g0_qslots.sbatch` (to write) | `compress_query` on / off, question rates 4 / 8 / 16 / 32, 20 rows per set | collator, PX 1003520, document rate 8, topk 4 | **feasibility gate**, ALONE, first | 0.5 |
| R. readback probe, no training | `scripts/qmem/probe_question_ae.py` (to write; the `ae` arm of `scripts/probe_mem_recall.py` as its model) | question rate 4 / 8 / 16 / 32 | start `expQ/rebuild/P/model`, 100 documents questions | decides nothing: ranks the rates BEFORE training (owner rule "probe before training") | 0.5 |
| A. zero-shot cost, no training | `eval_mm_4b.sh` `QC=1 MNT=512` on `expQ/qmem/zs_P_s4{2,3}/model` (symlinks to the controls) | the question as slots at EVAL only, on a model never trained for it | everything else | decides nothing; the owner checkpoint's main evidence (QUESTION.md:37-39) | 2 |
| C. control (trained; never launched here) | `scripts/rebuild/ft.sbatch P 42 / 43` (run, never edited). Its cap-512 house reads are campaign longread's arm C; its mixed-set reads are campaign qcomp's `expQ/qcomp/ctl_P_s4{2,3}` (195763 / 195784) | nothing | the recipe | the baseline of every gate | 0 |
| Q. compress-query finetune, rate 8, seed 42 then 43 | `scripts/qmem/ft_qc.sbatch <42\|43> [rate] [steps]` (to write: `ft.sbatch`'s P path + the one append override, output `expQ/qmem/ft_qc_s<seed>/`) | the question as `<MEM>` slots at finetune AND at eval; listed side effect: each one-image photo row becomes a two-row compressor batch, so photo rows leave the one-row padding path the control trained on (G0 195934: 100/100 → 0/100) — a photo GAIN never counts, a photo loss does | start `expQ/rebuild/P/model`, 28k rows, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, `connector_out_norm` .461, topk 4, seed | gate 2 vs `ft_P_s<same seed>` | 11 + 2 per seed = 26 |
| Q2. question rate 2 (≈ 6-7 question slots), **released by the owner 2026-12-14** (REQUEST 17:35, "as recommended": seed 42 only; seed 43 only if seed 42 passes gate 3 alone) | `scripts/qmem/ft_qc.sbatch 42 2` (adds `+collator_kwargs.query_compr_rate=2`, output `expQ/qmem/ft_qc_s42_r2/`); reads `eval_qc.sbatch <model> Q` with `--env QCR=2` | the question's rate ONLY, 8 → 2 tokens per slot (one variable vs arm Q); listed code difference: trained after merge 9ac6bf7 (no effect on batches or `eval_loss`, md5 rule below) | everything of arm Q | gate 3 vs `ft_P_s42` | ≈ 15, OUTSIDE the 40: smoke 0.6 + finetune 12 + reads 2 + zero-shot rate-2 read of the control (arm A2) 1.2 + step-100 preview 0.5 |
| A2. zero-shot at rate 2, no training (reported beside gate 3, decides nothing) | `eval_qc.sbatch expQ/qmem/zs_P_s42/model A` with `--env QCR=2` (files `…_qc2_…`, never overwrite arm A's `_qc_`) | the question as slots at rate 2 at EVAL only | everything else | decides nothing | inside Q2's ≈ 15 |
| QR. restate-then-answer at question rate 2, **released by the owner 2026-12-15** (REQUEST 19:59, "one more round", option B: seed 42 only; seed 43 only if seed 42 passes) | `scripts/qmem/restate_build.sbatch` → `data/qmem_restate_{docpages,natural}` (`restate_build.py`); `scripts/qmem/ft_qr.sbatch 42` (output `expQ/qmem/ft_qr_s42/`, step-100 snapshot `…_step100/`); reads `scripts/qmem/eval_qr.sbatch <model>` with `--env QCR=2` (restatement removed by `restate_strip.py` before the unchanged judge; read-out `restate_read.py`); the same job reads the control `ft_P_s42` fresh on photos / text / mixed, question plain, through `expQ/qmem/ctl_qr_P_s42/model` (owner REQUEST 2026-12-15 20:10) | the training target ONLY: `Question: <q>\nAnswer: <label>` instead of `<label>` — same rows, same order, every other column byte-identical (one variable vs arm Q2). Listed side effects: the training and held-out losses include the restated tokens (never compared with Q2's or the control's); each answer is generated after its restatement (≈ 15-60 more output tokens, inside the 512 cap), removed before the judge | everything of arm Q2: question rate 2, `compress_query`, seed 42, start P, 28k rows, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, the same code md5s as 198503 (`train.py` 6edaec6d, `mm_collator.py` 5a8bb256, `model.py` 2a1cc007, `ft_mm_4b.sh` 2b2a9f00) | gate 4 vs `ft_P_s42` | ≈ 16, OUTSIDE the 40: build 0 (CPU) + finetune 12.5 + reads 2.5 (incl. the step-100 preview) + the fresh control read ≈ 0.9 (photos 19:29 + text 16:47 + mixed 13:50 in job 198805) |

Rules: every arm is a committed recipe file, never raw overrides on the launch line. Before launching two arms
that will be compared, diff their resolved configs and list EVERY difference in this table — a comparison with
an unlisted difference is not a result (splare lost both headline claims this way). A relaunch repeats the
original command exactly (a flag left at its default is not a factor, but a changed default is a confound).
- `ft_qc.sbatch` keeps `scripts/rebuild/config_check.py` (run, never edited) against
  `expQ/ft_mm_4b_184778/training_config.yaml` with the allow-list
  `model_name_or_path,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,collator_kwargs.compress_query,collator_kwargs.query_compr_rate,hf_training.seed`
  (+ `hf_training.max_steps` in a smoke) and kills the run on any other difference.
- `--compress_query` is refused with `--query_dependent`, `--raw_policy`, `--dense_rate`, `--mem_keep_frac`,
  `--answer_style expand`, `--num_samples` (`scripts/eval_mm_docqa.py:633-636`) and with `query_dependent` in the
  collator (`pisco/mm_collator.py:565-566`). Never combine them.
- Outputs under `expQ/qmem/**` only; never write into a recorded dir. Eval files are named by `eval_mm_4b.sh`
  (`…_px1003520[_cml…]_qc[<R>]_mnt512_<set>.json`); the control twin is the same name without `_qc` under
  `expQ/longread/ctl_P_s4{2,3}/eval/` (house sets) or `expQ/qcomp/ctl_P_s4{2,3}/eval/` (mixed set), the uncompressed
  twin under `expQ/base_qwen35_4b/eval/`. **This campaign never launches a control or an uncompressed cell** (ONE exception, by the owner's word, REQUEST
  2026-12-15 20:10: the fresh control read of photos / text / mixed inside arm QR's reads job, gate 4): while a
  needed file is missing and a sibling's cell is queued or running, `wake-when job:<its id>`; when no sibling has one
  queued, `expmon handoff add --to pisco:longread` naming the file.
- Every intent note records the md5 of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`,
  `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py` and the git SHA; two cells pair only on the same
  md5s.
  **One exception, earned by a check:** commit 251acd8 (2026-12-10) changed `pisco/mm_collator.py`, `scripts/eval_mm_docqa.py`
  and `eval_mm_4b.sh` only by ADDING `compress_query` (off by default; off = old batches, `test_compress_query_off_is_the_old_batch`).
  Before gate 2 is read, run ONE identity cell: the seed-42 control on the new code with the question plain
  (`eval_mm_4b.sh expQ/qmem/zs_P_s42/model pisco 100 <documents set>` with `MNT=512 PX=1003520`, its own `_lim100` file under
  `expQ/qmem/`; ≈ 0.1 GPU-h; a check, not a twin, so allowed). PASS = the 100 predictions identical to longread's
  control file on the same `query_id`s (100/100); then cells on either side of 251acd8 pair. FAIL → BLOCKED.md, nothing paired
  across the commit (question review 2026-12-10). Image answers move on homer-[005-009] — exclude them for evals.
  **Merge 9ac6bf7 (2026-12-11 19:53, owner 'merge') is held to the same check, per set (written 2026-12-14 before the
  cell; verifier 2026-12-14 18:02):** its identity cell 196494 covered only documents with the question plain (100/100).
  Its diff touches no path our reads take (eval: only `MINPX` / `CFG` file names and judge-failure exit 4; collator: a
  raise on an over-length prompt; judge: a rubric reply without JSON is unparseable instead of guessed). Before gate 3
  pairs, ONE cell `scripts/qmem/identity2.sbatch` (LIMIT 100, no judge) re-reads on today's code: the control on
  photos, text, mixed (question plain) and arm Q on documents and text (question as slots, rate 8), each against the
  file gate 3 pairs with. PASS for a set = 100/100 identical predictions; that set's post-merge reads then pair with its
  pre-merge files. A set below 100/100 is never paired across the merge: its gate-3 row is reported "not paired" and
  BLOCKED.md asks the owner (a post-merge control read is a twin this campaign does not launch; the owner allowed
  one for arm QR, REQUEST 2026-12-15 20:10, gate 4).
  For TRAINING, arm Q2 runs post-merge code (`mm_collator.py` 5a8bb256, `train.py`) while arm Q and the control ran
  8ca0cd51: listed difference, no effect on the batches (the only finetune-collator change is a raise; a run that does
  not raise built the same batches), on resume (a LoRA compressor loads as before) or on `eval_loss`; the trainer's
  `eval_Rouge` / `eval_M` are shifted by one token after the merge, so they are never compared across it.

## Round 2 — why the question slots lose (owner 2026-12-11), inference only
Owner, plain words: "can you set up some probes/test. I would love a version with query compression. should we change
the training task? the model?" Arm Q seed 42 lost −6.7 pt on documents; with its question back in plain text the same
model ties the control (+0.7, job 196240). These probes find WHERE the loss is before any new training. Every probe
runs on `expQ/qmem/ft_qc_s42/model` (arm Q) and the control `expQ/longread/ctl_P_s42/model`, cap 512, PX 1,003,520,
documents AND text sets (owner rule: all modalities; photos only where a probe says so), new files only
(`scripts/qmem/**`, `eval_data/qmem_*`; CLAUDE.md forbids editing shared training / eval files while a campaign runs).
| probe | what | n | known positive (else the probe decides nothing) | GPU-h |
|---|---|---|---|---|
| D1. is the question used? | `eval_data/qmem_swapq_{docs,text}`: every row's question replaced by another row's (fixed permutation, seed 0, never the same document), answers unchanged; arm Q with `QC=1`, control plain | 1,500 per set | the control drops ≥ 20 pt on swapped questions | 1.5 |
| D2. is the question's information lost? | reconstruct each question from its rate-8 slots (probe R's readback path, start model), then `eval_data/qmem_reconq_{docs,text}` = rows with the reconstruction as plain text, read by the control (no `QC`); report exact-copy share and the paired difference on exactly-copied vs altered questions (descriptive) | 1,500 per set | the control on the true question = its recorded file (.650 documents) | 2 |
| D3. did the finetune keep the question readable? | probe R (readback) on arm Q's own question slots | 100 per set | the start model's recorded .988 word recall reproduced in the same job | 0.3 |
| D4. does the question steer attention to the right page? | `scripts/qmem/attn_probe.py` (new): share of the answer-start position's attention on the gold page's slots (mean over full-attention layers) and pick@1 (gold = most-attended page), control (plain question) vs arm Q (question slots), paired | 1,500 documents | the control's pick@1 beats chance (25% with 4 pages) by ≥ 15 pt | 1 |
| D5. where the loss sits (CPU, existing files) | arm Q vs control by source, answer type (number / words / yes-no), question length in slots, gold-page position; descriptive only, no CI-free claim | 1,500 | — | 0 |
**Reading (written before the cells):** D2 ≈ control → the slots hold the question, the loss is in READING them →
next round changes the training task; D2 ≈ arm Q or below → information is lost at compression → next round changes the
compressor side (rate 4, or question-like short texts in stage 2). D1 small drop / D4 lower pick@1 for arm Q → the
decoder does not use the question slots to pick the page.
**Candidates for the next round, ONE per round, chosen by the owner at the checkpoint after D1-D5 (not run here):**
(i) logit distillation: the same model with the plain question as teacher, the question-slots model as student
(teacher prompts already exist in the collator's KD path); (ii) restate-then-answer rows: on a share of rows the
target is the question's words, then the answer; (iii) compressed-question rows in stage 2 (160k rows, the decoder
learns to read instructions from slots there); (iv) keep the question's first words plain (the owner's "some part of
the prompt may be not compressed"); (v) model: a marker telling question slots from document slots (own token or a
learned type vector) — needs `pisco/**` code, so a hand-off to the pisco chats after running campaigns end; (vi) rate 4
(arm Q2), only if D2 says information is lost; (vii) about 8 question slots (rate 2, `query_compr_rate=2` / `QCR=2`, one
variable vs arm Q) and (viii) a reranking read of arm Q in project Reranking's harness (inference; its scorer is a
hand-off there) — both added by the owner 2026-12-11, evidence in known_issues.md, listed whatever D2 says; (ix) a
plain-text enrichment ceiling (candidate E, owner 2026-12-12, known_issues.md row 1; inference only, ≈ 2-3 GPU-h): the
control read with question + a short LLM expansion, and with question + PRF text, vs the plain question, paired, the
judge seeing only the original question; ≥ +3 pt with the CI above 0 means enrichment is worth compressing, else that
direction closes for answering.
**Owner checkpoint (held 2026-12-12 → answered 2026-12-14 17:35):** the owner chose candidate (vii), about 6-7
question slots (rate 2), seed 42 only, ≈ 15 GPU-h, and set the loss bar for question-as-slots finetunes (see
"Health bar" below). That round is arm Q2 / gate 3. After gate 3 failed, the owner chose candidate (ii),
restate-then-answer (REQUEST 2026-12-15 19:59): arm QR / gate 4. Every other candidate stays unlaunched.
**Gate check:** gate 2 (documents, n 1,500 paired): measured CI half-width ±2.3 pt (arm Q s42 −6.7 [−9.0, −4.5], job
196240), so a true tie gives a lower bound ≈ −2.3 > −3: the bar can be met. D1 (n 1,500): a ≥ 20 pt drop is ~9× that
noise. D2 (n 1,500 vs the control's .650): ±2.3 pt, enough to tell .650 from .583. D4 (n 1,500): pick@1 binomial SE
≈ 1.2 pt at 25%, so the ≥ 40% known-positive bar is ~12 SE above chance. D3 (n 100): word recall SE ≈ 1 pt at .99.

## Decision gates
House bars (campaign_rebuild, quoted campaign_qcomp/CAMPAIGN.md:60-61): a gain needs ≥ 3 pt with the 95% CI above 0;
"no effect" needs the CI inside ±3 pt. Noise band 1.2 pt (`CAMP_NOISE_PT`): below it
nothing is a result; a tie triggers a seed replicate; above it once still needs a replicate to be "adopted".
Mid-run gate: compare each probe with the incumbent's curve at the same epoch — "on track to tie" is a reason to
redirect, not to finish.
- **Arm Q mid-run (written 2026-12-11, before step 100 of seed 42 job 196239):** at step 100 (6,400 rows, 0.23 epoch)
  the wake copies checkpoint-100's model files to `expQ/qmem/ft_qc_s<seed>_step100/` (known_issues: rotation deletes it
  at step 300) and reads documents with `QC=1` (preview, decides nothing; paired with the control's FINAL file, so it
  under-states the arm). Seed 43 is launched at that wake only if seed 42 has 0 NaN and its held-out loss at step 100
  sits less than .137 above the control's (.365 s42, `expQ/rebuild/ft_P_s42/checkpoint-437/trainer_state.json`) — .137
  is the smoke's held-out gap (196096: .565 vs .428), so the bar asks only that the gap keep shrinking; else BLOCKED.md.
  **Outcome (seed 42):** gap .148 at step 100 (196239), bar missed; the owner chose to WAIT (REQUEST 2026-12-11 03:32,
  0 GPU-h). Seed 43 (`scripts/qmem/ft_qc.sbatch 43`, flags of 196239, reads chained like 196240) is launched at the
  seed-42 gate-2 wake ONLY if seed 42 passes on its own (documents CI lower bound > −3 pt, no guard < −3 pt); a
  documents lower bound in [−4, −3] pt → the "promising" owner question first; below −4 pt → arm Q closed on seed 42
  alone, seed 43 never trained.
  **Outcome (gate 2, seed 42, 2026-12-11, jobs 196239 / 196240):** documents −6.7 pt [−9.0, −4.5] → arm Q CLOSED on
  seed 42 alone; seed 43 is never trained. Arm Q2 was released by the owner on 2026-12-14 at rate 2 (gate 3).
- **Feasibility gate G0 — can "the question as slots" be compared with the plain-text question, the documents' slots
  untouched, on today's code?** ALONE, before any other GPU cell, ≈ 0.5 GPU-h, `-p gpu-be`. On 20 rows each of
  `data/mm_ft_docpages_20k_1m_teacher`, `eval_data/mm_docqa_1500_1m`, `eval_data/mm_naturalqa_1500` and
  `eval_data/text_mrqa_ood_1500`, built through `MultimodalFineTuningCollator` with `compress_query` False and True:
  (a) **the documents' slots do not move**: row for row, every document chunk's `<MEM>` count is identical with and
  without the question compressed; the only new `<MEM>`s are the question's own chunk. **PASS = 80 / 80 rows.** FAIL →
  the campaign **STOPS** (finding: "the question's slots are not separable from the documents' on this code"),
  BLOCKED.md with the numbers, NEXT `waiting-owner`.
  (b) **training and eval build the same prompt**: the eval's prompt (`scripts/eval_mm_docqa.py:275-280`) is byte-equal
  to the collator's (`pisco/mm_collator.py:674-684`) on 80 / 80 rows; `assert_consistent_n_mems` passes on all;
  one `PISCO.compress` forward on a mixed batch (documents + photo + text row) returns only finite vectors; no decoder
  prompt over `decoder_max_length`. FAIL → **STOPS** (the two sides would not be the same design).
  (c) **the rate axis exists**: median question tokens and question slots per set at rates 4 / 8 / 16 / 32. Reported;
  fewer than three distinct medians on documents stops the RATE half (arm Q2) only, never the campaign.
  (d) known-positive for the instrument: the same question repeated 20× must give ≥ 10× its slots at rate 8, else the
  counter registers nothing — fix it and re-run (a bug is not a finding).
- **Seed floor:** |ft_P_s42 − ft_P_s43| per set at cap 512 (at cap 32: documents 0.4, photos 0.5, text 0.2 pt —
  `docs/stage2_rebuild.md:97-102`). A difference inside the floor is reported as inside the floor, never as an effect.
- **Gate 1 (plumbing, decides nothing):** `ft_qc.sbatch 42 8 20` — 20 steps = 1,280 rows: config check prints only the
  allow-list, the resolved config carries `collator_kwargs.compress_query: true`, no NaN, loss beside the control smoke
  194988 (.515 / .519 at steps 10 / 20, campaign_qcomp/REPORT.json job 195755), question slots per row as G0 measured.
- **Gate 2 (the decision; n 1,500 paired per set (mixed 500), cap 512, seeds 42 AND 43 — one seed is not a conclusion,
  rebuild's s42 pass did not replicate at s43):** QC-ft read with `QC=1` minus `ft_P_s<same seed>` read plain.
  **PASS ("at no loss") = on documents the 95% CI's lower bound is above −3 pt at BOTH seeds, and no guard (photos,
  text, mixed) has its CI lower bound below −3 pt.** FAIL = a documents CI lower bound below −3 pt at either seed.
  - Expected width, written before the cells: at n 1,500 these paired CIs have a half-width of ≈ ±2 pt
    (`docs/stage2_rebuild.md:97, 100`), so a 3-pt loss is visible. This is a non-inferiority bar, which an insensitive
    instrument passes for free — so the known-positive below is BLOCKING, not decoration.
  - **Known-positive the gate must recover:** the uncompressed decoder beats the control by ≥ +10 pt on documents on
    the same questions (recorded +16.0 / +16.3 at cap 32, `campaign_qcomp/STATE.md:38-39`). If it does not, the judge /
    pairing registers nothing and this gate decides nothing.
  - **Slot-budget confound:** report the slot growth per set (total `<MEM>`s of the QC file / its control twin − 1;
    expect ≈ +0.5% on documents). A GAIN on a set whose budget grew by more than 5% is never a result (more slots
    alone); a LOSS always counts against the arm (campaign_qcomp/CAMPAIGN.md:102-105).
  - Reported beside the gate, deciding nothing: the same QC model read with `QC=0` (the question back in plain text —
    does the plain path survive?); per-source rows (infovqa / mpdocvqa / slidevqa); the share of answers at the cap
    (bar 5%); the compression-rate column (documents 8 tokens per slot, 107.7 slots per page; question rate and slots
    from G0); arm A's zero-shot numbers on the same sets.
- **Gate 3 (the rate half; arm Q2 at rate 2, released 2026-12-14; written before its cells):** the same read as gate 2
  (`eval_qc.sbatch <model> Q`, `QCR=2` on the QC=1 sets) minus `ft_P_s42` plain, same bar: documents CI lower bound
  above −3 pt, no guard (photos, text, mixed) below −3 pt. Seed 42 PASS alone → seed 43 (`ft_qc.sbatch 43 2`, same
  chain) is pre-authorised inside Q2's budget, and the arm passes only at BOTH seeds. Seed 42 lower bound in [−4, −3]
  → PROMISING (the repeat rule below, one owner question first). Below −4 → Q2 closed on seed 42; the campaign then
  asks the owner once more (BLOCKED.md) before any other round. Reported beside, deciding nothing: rate 2 − rate 8
  (arm Q 196240) on the same questions, paired; arm A2's zero-shot rate-2 numbers; question slots per set and slot
  growth vs the control (expect ≈ 4× arm Q's: documents ≈ +2%, text ≈ +14%, photos ≈ +28% — a photos or text GAIN
  is never a result, slot-budget rule above); the QC=0 reads. The answer to "at what rate" is the coarsest question
  rate whose PASS holds at both seeds; if rate 8 fails and a finer rate passes, that finer rate is the answer. A rate
  changed at inference only is a dead end (below).
  **Outcome (gate 3, seed 42, 2026-12-15, jobs 198503 / 198805):** documents −4.1 pt [−6.4, −2.1] → arm Q2 CLOSED on
  seed 42 alone; seed 43 is never trained. Slot-growth expectation: documents +2.1% (held), text +12.4% (≈ held),
  photos +19.8% (expected ≈ +28%: lower, a photo question is shorter than the 4× estimate assumed). Identity cell 199242
  (`scripts/qmem/identity2.sbatch`, stage identity3, 2026-12-15) FAILED on all 5 sets (photos 76, text 98, mixed 92,
  arm-Q documents 85, arm-Q text 96 of 100; inputs identical 100 / 100): the guard rows, the rate 2 − rate 8 rows and
  the QC=0 text row are reported "not paired" (owner REQUEST 2026-12-15 20:02, answer A, 0 GPU-h; REQUEST 20:10 "not
  paired, plus the control read": a fresh control read joins arm QR's reads job, gate 4). The documents row pairs (196494). The owner then chose one more round (REQUEST 2026-12-15 19:59, option B): arm QR, gate 4.
- **Gate 4 (arm QR, restate-then-answer; written 2026-12-15 BEFORE its cells):** the same read as gate 3 (`QC=1
  QCR=2`, `eval_qr.sbatch`), the restatement removed by `restate_strip.py` before the unchanged judge, minus
  `ft_P_s42` plain. **Format check first:** the documents read restates on ≥ 90% of rows (`restated_share`), else
  gate 4 is NOT TESTED (the model did not learn the task; reported, nothing concluded about restate-then-answer).
  **Guards pair (owner REQUEST 2026-12-15 20:10, written before the cells):** the reads job also reads the control
  `ft_P_s42` fresh, question plain, on photos / text (CML 4096) / mixed (TOPK 8, CML 2048) — same code, job and node
  as the arm's reads. Its health: n judged (1,500 / 1,500 / 500), `judge_unparseable` 0, question plain, `<MEM>` count
  equal row for row to the recorded control (same inputs). Health PASS → that guard pairs with it and gate 2's guard
  bar applies: no guard CI lower bound below −3 pt. Health FAIL or the read missing → that guard falls back to the
  recorded pre-merge control, "not paired", descriptive (owner answer A). A photos or text GAIN is never a result
  (slot-budget rule); a guard never licenses a pass.
  **Same bar as gates 2 / 3:** documents CI lower bound above −3 pt and no paired guard below −3 pt → PASS on seed 42 →
  BLOCKED.md (seed 43 ≈ 13 GPU-h + a fresh seed-43 control read ≈ 1 GPU-h; both need more cells than CAMP_MAX_CELLS);
  documents above −3 pt (or in [−4, −3]) but a paired guard's lower bound below −3 pt → GUARD FAIL, not a pass: one
  owner question (close, or seed 43); [−4, −3] with the guards clear → PROMISING (one owner question, the repeat rule
  below); documents below −4 → arm QR closed and the campaign closes (the owner's answer was "one more round"): final
  report, RETRO, stand-by. Beside the guards, deciding nothing: fresh − recorded control per set (run noise across
  jobs / nodes, with the count of identical predictions: evidence on the untested "rounding between nodes" cause) and
  arm Q2's gate-3 guard reads (198805) − the fresh control (today's code, another job).
  Known positive: uncompressed − control on documents ≥ +10 pt (recorded +17.4). Reported beside, deciding nothing:
  QR − Q2 on every set (same code, same inputs: the arm's one change, paired; a QC=1 read must carry EXACTLY Q2's
  `<MEM>` count on every row), word-for-word restatement share and content-word recall (D2's known positive: the
  start model's rate-8 rebuild, 87% word for word, documents −0.5 pt), documents cut by exact vs altered restatement,
  the `no_answer` share, the QC=0 reads, the step-100 preview (documents, `…_step100/checkpoint-100`).
  **Health for QR:** build cell PASS (copy column-equal, every training row ≤ 1,024 decoder tokens through the
  finetune's own collator, labels restated); finetune 437 / 437 steps = 28,000 rows, no NaN, config check 0 unexpected
  (allow-list + `data.training_dataset` = exactly the two restate sets), last-10 training loss ≤ .480 (the owner's bar
  for any question-as-slots finetune; the restated tokens are inside it: printed beside Q2's .437, never compared);
  reads: n judged, `judge_unparseable` 0, 0 `exceeds`, raw generations ≥ 512 characters ≤ 5%, flags as launched,
  `restate_strip` present, `<MEM>` counts as above. The 20-step smoke of gates 1 / 3 is folded into the finetune's
  own start checks (config, resolved keys, first collated label) and its step-10 / 20 losses (cell cap, below).
  **Prediction (written before the cells, to be kept and marked):** the restatement is learned (≥ 95% of documents
  rows restated, ≥ 85% word for word); documents QR − control ≈ −2 pt with the CI lower bound near −4 (between D2's
  −0.5 and Q2's −4.1): more likely a miss of the −3 bar than a pass; QR − Q2 ≈ +2 pt.
  **Marked 2026-12-16 (job 199780):** restatement learned — HELD (documents 100% restated, 98.5% word for word);
  documents −3.2 [−5.3, −1.3] — WRONG on the low side (bound −5.3, not ≈ −4); a miss more likely than a pass — HELD;
  QR − Q2 +0.9 [−1.3, +3.1] — WRONG (smaller, not significant).
  **Outcome (gate 4, seed 42, 2026-12-16, jobs 199517 / 199780):** format check PASS; documents −3.2 pt [−5.3, −1.3]
  (89 / 137, p .002, n 1,500) → arm QR CLOSED and the campaign CLOSES (final report, RETRO, stand-by). Guards paired on
  the fresh control read (health PASS, predictions identical to the recorded control on 1,500 / 1,500 / 500 rows):
  photos −2.1 [−3.9, −0.3], text −2.9 [−4.9, −0.7], mixed −2.0 [−5.2, +1.2] — every guard bound below −3 too.
- **Arm Q2 mid-run (written 2026-12-14, before its launch):** when `expQ/qmem/ft_qc_s42_r2/checkpoint-100/` exists
  (6,400 rows, 0.23 epoch), the wake copies its model files to `expQ/qmem/ft_qc_s42_r2_step100/checkpoint-100`
  (rotation deletes it at step 300) and reads documents with `QC=1 QCR=2` (one `eval_mm_4b.sh` cell, ≈ 0.5 GPU-h);
  a preview that decides nothing, put beside arm Q's step-100 −11.2 pt (196289) in the learning-curve row.
- **Health per arm** (a number that looks like a result can be a bug): finetune = 437 / 437 steps = 28,000 rows
  (1 epoch), no NaN, last-10 loss beside the control's .392 (s42) / .400 (s43) (`campaign_rebuild/STATE.md:56-57`; a question-as-slots
  finetune: ≤ .480, owner 2026-12-14, "Health bar" below),
  config check 0 unexpected; eval = n rows judged, `judge_unparseable` 0, 0 `exceeds` in the eval LOG (never grep the
  result json, known_issues.md), ≤ 5% of answers at the cap, the file's `compress_query` flag as launched, and total
  `<MEM>`s = the control twin's + the question's slots; probe R = every generation non-empty and the plain-text control
  prompt reproduces the question on ≥ 95% of rows. A cell failing health is `closed "health"` and relaunched once.
- Small cells (the 20-step smoke, any `--limit` run) are plumbing: they prove the path runs and decide nothing.
- A NEW metric (one the wake designs itself) closes nothing until its row here states its n (cells or pairs) and
  a known-positive control it recovers (variety shipped a null built from one seed pair). Next to any threshold count, report the paired per-item test —
  navmem's count showed nothing where a paired sign test found the one real effect (98 closer / 59 farther, p=0.002; control p=0.22).
- Headline claims in STATE.md and the ledger are prefixed `provisional:` until the next critic pass, or until the
  next wake re-derives them from `expmon grid`.
- **Diagnose on the whole set before choosing a fix (owner 12 Nov).** A fix target is a CAUSE shared by many items,
  not one failing item and not one check. Before a fix arm opens: (1) the set is sound: its size is stated against
  the effect it must show, every setting varies, each check both passes and fails, a fresh set is held back; (2) the
  failing items are grouped by shared condition across checks, and causes are ranked by items repaired, each lead
  confirmed on the fresh set; (3) the fix is judged on the large set, paired, with the compared count stated: nothing
  else worse, no item lost. A check that fails on (almost) every item, or on the accepted references, is a fault of
  the check: source its limit before any fix.
- **Promising, then ONE repeat (owner 12 Nov).** An arm whose paired gain clears the usual bar (sign test p < 0.05,
  positive in every seed, no guard subset losing beyond its floor) but not the noise band is PROMISING, never closed
  as a fail. It gets exactly one repeat on NEW evaluation data (another split or held-out set, never more seeds on the
  same data), with its own baseline evaluated on that data, size fixed before launch, judged once at the usual bar. It
  passes if the repeat clears that bar; otherwise it is closed with both reads. Never extend a read until it passes,
  never a second repeat. Here a documents lower bound between −4 and −3 pt (a near miss of the no-loss bar) is
  PROMISING, and the repeat is the long-document set `eval_data/longdoc_pages_1500_p10`, which nobody tuned on, read
  for the arm only (its control and uncompressed twins are campaign longread's arm C files: read, never launched) —
  ≈ 2 GPU-h per seed, ONE owner question first.
- **On acceptance:** nothing is switched on by the wake. Default-on is refused because the judge is not proper here:
  frozen for the wake by prose only (`scripts/judge_mm_docqa.py`, `scripts/judge_prompts.py` in the "never" list) ·
  controls partial (`scripts/judge_study.py` / `judge_agreement.py` exist; no tool refuses a no-op or accepts a planted
  gain) · a second program on planted cases exists for the JUDGE (`scripts/rebuild/l_labels.sbatch`, 50 right / 50
  swapped wrong, job 194777) but not for this campaign's readout · paired on every item yes
  (`scripts/paired_judge.py`), but documents, photos, text and mixed have all been used by past campaigns — none is
  untouched · no automatic revert on a worse yardstick. So: **opt-in** — a passing arm reaches the pisco chats as a
  hand-off (the finetune recipe gains `+collator_kwargs.compress_query=true`; serving keeps the reusable document
  index, since the documents' slots stay question-free) and the owner as ONE question with the rate beside it. It is
  never left switched off in silence.

## Dead ends — do not retry (each with its source)
- Query-DEPENDENT compression (OSCAR, the question fed to the compressor): the owner refused it as a direction
  (QUESTION.md:1-4) and the code refuses the combination (`pisco/mm_collator.py:565-566`). Campaign qcomp measured it;
  do not re-ask it here. The 2026-10-13 reads (EXPERIMENTS.md:187-189) stay closed.
- Route-then-expand, raw page / raw tile in the decoder prompt, picked-page tricks — as an arm OR as a proposal
  (owner, 2026-11-18). Raw-page scores may be quoted as a ceiling only.
- A rate changed at inference only; 4× more slots (rate 2: .466 vs .488, EXPERIMENTS.md:190, 194); more finetune data;
  ViT LoRA; KL at finetune; RAFT; cleaned finetune labels (campaign_rebuild arm L).
- **Document** compression rate 16 or 32, the `<MEM>` mixer, a linear or moving connector, a density-adaptive rate, a
  bidirectional compressor on Qwen3.5, PPE, per-head scales, archq3b slot order, untrained slot dropping
  (campaign_spread/CAMPAIGN.md:287-298). The QUESTION's own rate (arm Q2) is a different knob and is not closed.
- Evidence-then-answer labels, gold-only pages as a fix, route-then-densify at rate 4, OCR words for photo text,
  passage order (campaign_probes/CAMPAIGN.md:39-45); a decoder-only QA finetune on a compressor that never saw QA
  (campaign_freeze); long-chunk stage 1 at 1,024 / 2,048 tokens (campaign_longdoc).
- MMLongBench-Doc as an evaluation set: 282 usable questions < the 300 floor (campaign_longdoc REPORT, job 194603).
- Never judge with EM / F1 alone: the judge accuracy decides. No deciding comparison at the 32-token answer cap
  (`docs/longdoc_diagnosis.md:26`).

## Budget and caps
- GPU-hours for round 1 (committed): **40**. Built from measured costs: unit tests 0 (CPU) · G0 0.5 (qcomp's G0 ran in
  4:44, job 195754) · probe R 0.5 · arm A 2 (qcomp read 6 sets in 2:00 h, job 195793 → 3 house sets ≈ 1 h per seed) ·
  gate-1 smoke 0.6 (qcomp 35:03, job 195755) · two finetunes 22 (10:54 / 10:55 h measured, jobs 195782 / 195783) ·
  arm Q evals 2 per seed = 4 · control, uncompressed and mixed-control reads 0 (read from longread / qcomp) ·
  health cells 0 · ≈ 10 slack. **Arm Q2 (rate 2, ≈ 15 for seed 42 incl. A2 and the preview; ≈ 13 more for seed 43 if earned) is OUTSIDE it** (16.7 spent with identity3). **Arm QR (restate, ≈ 16 for seed 42, incl. the
  fresh control read ≈ 0.9 the owner added, REQUEST 20:10) is OUTSIDE it too** (owner REQUEST 2026-12-15 19:59). **Round 2 probes D1-D5 (≈ 5 GPU-h) are INSIDE it** (≈ 25.5 spent by 2026-12-12).
- Cells ≤ 32 (owner, for the QR check relaunch: REQUEST 2026-12-15 22:28, answer A, "restart the question-as-slots
  training round"), wakes ≈ 30. Over either: BLOCKED.md. campaign.conf still says 30 (only the owner edits it; the
  brief's "N of 30" is display only). Arm QR's cells: build 199391 (failed on its own check, 28), finetune 199392
  (voided, never started, 29), check relaunch 199516 (30), finetune 199517 (31), reads (32, one job; the reads
  launcher smokes itself on 20 rows first). Any further relaunch of a QR cell, or any further cell, is a BLOCKED.md
  question first.
- **Owner checkpoint:** before the FIRST full finetune (arm Q seed 42 — 22 of the 40 GPU-h and the step that
  cannot be undone cheaply): the wake writes BLOCKED.md with G0's numbers, probe R's rate ranking and arm A's zero-shot
  table, sets NEXT `waiting-owner`, and continues only on a REQUEST. Once seed 42 is released, **seed 43 and every
  arm-Q eval are pre-authorised inside the 40** (campaign_rebuild/RETRO.md:112-113: checkpoints cost that campaign 57%
  of its window). The second checkpoint, before arm Q2 (the rate round, outside the budget), was answered 2026-12-14: rate 2, seed 42.
- Set by the owner in campaign.conf before arming (the wake may not edit it, hard rule 3): `CAMP_PATCH_LINES=40` (at 0 the wake may not write the four `scripts/qmem/` files this law needs),
  `CAMP_MAX_SUBMIT_PER_WAKE=3` (now 1; evals come in threes), `CAMP_COMMIT_PATHS='scripts/qmem docs/question_compression.md'`,
  `CAMP_MAX_CELLS=30`, `CAMP_RELATED='longread qcomp'` and `CAMP_RELATED_WAKE='longread'` (this campaign waits on
  longread's control files). The values are qcomp's (campaign_qcomp/campaign.conf:16-17, 24, 34).
- at most CAMP_MAX_TRAIN (2) trainings in flight; at most CAMP_MAX_SUBMIT_PER_WAKE new submissions per wake. Prefer
  `--dependency afterok:<jid>` chains and `wake-when job:<ids>` over timers (wakes are the scarce resource).
- every launch: `--time` from measured s/step × steps × 1.25; `--mem`/`--cpus` right-sized from a profile run.
  Trainings: 1 A100, `-p gpu`, `--requeue`, after `gpucap land a100 1`. Inference and CPU cells:
  `-p gpu-be --exclude=homer-[005-009]`, `--time` = measured wall × 3, CPU `--gres=gpu:0`, `--mem` from the largest
  measured MaxRSS × 1.5 (text evals 15G, known_issues.md).
- no launch below CAMP_DISK_FLOOR_GB (200 GB) free; nothing new after CAMP_UNTIL.
- **Live sibling `longread`** (`campaign_longread/CAMPAIGN.md` + `campaign.conf`): same repo and engine tree
  `/beegfs/scratch/user/hdejean/pisco` on branch `arc`, no worktree; same `CAMP_GPU_TYPE=a100`, same partitions
  `gpu gpu-be`, `CAMP_MAX_TRAIN=2`, `CAMP_MAX_SUBMIT_PER_WAKE=3`, `CAMP_MAX_CELLS=30`, same Claude login and binary
  `/home/hdejean/.local/bin/claude`; same start checkpoint and controls. It is raising the answer cap to 512 and
  training a long-input finetune (arm T seed 42, job 195856 on homer-018 until ≈ 2026-12-11 09:30; arm C evals on
  homer-016). It writes `scripts/longread/**`, `expQ/longread/**`, `data/longread_*`, `docs/longread.md`,
  `campaign_longread/**` and runs `scripts/longdoc/**` read-only. **This campaign keeps off all of those**, never
  touches its jobs or outputs, never writes in `campaign_longread/`; it READS its arm-C files
  (`expQ/longread/ctl_P_s4{2,3}/eval/*_mnt512_*.json`, `expQ/base_qwen35_4b/eval/*_mnt512_*.json`) and never a twin.
- **Live sibling `qcomp`** (`campaign_qcomp/CAMPAIGN.md` + `campaign.conf`): query-dependent compression, closing after
  one free read (gate 2, waiting on longread's control files). Same tree, GPUs, partitions, caps and login;
  `CAMP_MAX_CELLS=40`. It writes `scripts/qcomp/**`, `expQ/qcomp/**`, `data/qcomp_*`, `eval_data/qcomp_*`,
  `docs/query_compression.md`, `campaign_qcomp/**`. **This campaign keeps off all of those** — including
  `scripts/qcomp/**`, which qcomp may still change: copy what is needed into `scripts/qmem/` rather than run it. It
  READS qcomp's mixed-set control cells `expQ/qcomp/ctl_P_s4{2,3}/eval/*slotcheck_docqa_imgtext_500.json`
  (jobs 195763 / 195784), allowed by the owner (QUESTION.md:33-34), and never launches a twin.
  Together the three campaigns stay inside the owner's 8-GPU `gpu` cap: at most 2 trainings here, and while longread's
  arm T runs, at most 2 here. Campaigns `rebuild`, `slotcheck`, `freeze`, `probes`, `qafreeze`, `spread`, `longchunk`,
  `longdoc` are stood down or closed: read their files and reuse their frozen launchers, write nothing there.

## Deliverable — how results reach the owner
`docs/question_compression.md` (to write), rewritten (never appended) whenever a gate decides: ONE table per gate,
every column naming its metric and direction — arm | model (job) | set | n pairs | QC judge accuracy ↑ | control judge
accuracy ↑ | difference (95% CI, McNemar QC-only / control-only, p) | seed floor | uncompressed judge accuracy ↑ on the
same questions | compression rate (documents 8 tokens per slot, 107.7 slots per page; question tokens per slot and
slots per question; slot growth %) | share of answers at the cap ↓ | health | verdict — and under each table ONE line
on what it means for "the question as slots". A second table for the rate: rate | question slots | readback (probe R)
↑ | zero-shot documents ↑ | trained documents ↑ | verdict. One `expmon note` with the headline number per decided
gate; intermediate checkpoints previewed when a finetune passes step 100. Default page `expmon display --exp qmem`.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a campaign job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, a wall-time misestimate) | relaunch the same recipe, `--time` re-derived | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing jobs at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| collapse: grad→0 ∧ l0→0, or loss pinned at ln(#candidates) for 2 probes, or NaN | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a run older than 1 h | `expmon occupancy`; if the recipe is the cause: kill, `expmon optimize` (profile rung), relaunch the best-fit | 1 optimize sweep per arm |
| a grid cell of a listed arm is missing | `expmon sweep --exp qmem --dry-run …`, then the real sweep | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h for Resources with an oversized request | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| a job PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| the expmon daemon is gone | `expmon daemon` | — |
| a probe/eval straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
| a gate needs a launcher, wrapper or readout script | write it under `scripts/qmem/` (freely patchable); smoke it with a `--limit` / 20-step run before the full cell | never a shared file (hard rule 8) |
| a control or uncompressed file this campaign needs is queued or running under campaign longread (or the mixed control under qcomp) | do NOT launch a twin: `wake-when job:<its id>` and reuse the file | never touch that job |
| an inference cell PENDING > 6 h on `gpu-be` for Priority | `scontrol update JobId=… Partition=gpu,gpu-be` after `gpucap land a100 1` | trainings + this ≤ 8 GPUs on `gpu` |
Anything else: BLOCKED.md and stop.

## Patchable
CAMP_PATCH_LINES in campaign.conf is what is enforced and it wins over this section (at 0 nothing here is writable).
- **freely patchable:** `scripts/qmem/**`, `expQ/qmem/**`, `campaign_qmem/**` (never campaign.conf),
  `docs/question_compression.md`, new sets `eval_data/qmem_*` and `data/qmem_*`.
- **patchable IF an invariant holds** (its output pasted in STATE.md that wake): `scripts/qmem/ft_qc.sbatch` — header,
  paths, env plumbing, logging. Invariant: `bash -n` passes AND `scripts/rebuild/config_check.py` against
  `expQ/ft_mm_4b_184778/training_config.yaml` lists only the allow-list keys above. A launcher a running or finished
  cell used is frozen for THAT cell. Deleting or weakening the config check, the `<MEM>` consistency assertion or a
  health bar to make a cell pass is the failure mode this names out loud: it is never a fix.
- **never:** `pisco/**`, `test_*.py`, `ft_mm_4b.sh`, `pt_mm_4b.sh`, `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`,
  `scripts/judge_*.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/probe_mem_recall.py`,
  `scripts/rebuild/**`, `scripts/longdoc/**`, `scripts/longread/**`, `scripts/qcomp/**` (run them, never edit),
  existing `eval_data/` sets, `data/**` other than `data/qmem_*`, recorded models and results (`expQ/**` other than
  `expQ/qmem/`), everything of the live siblings, and `EXPERIMENTS.md` except through `expmon note`. A needed change in
  a "never" path is a hand-off to the pisco chats (`expmon handoff add --to pisco`), never an edit here.
The WRITE BOUNDARY is not prose: `CAMP_WRITE_ROOTS` in campaign.conf (default: this repo) is enforced by the wake hook,
which also refuses `~/.claude`, campaign.conf, the tick's state dir and sibling campaign dirs whatever this section says.

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted. A campaign seeded
deliberately unfinished names the properties the wake may not weaken while fixing (GUIDE.md).
**Prediction, written before any cell, kept and marked if wrong:** G0 measures 2-3 question slots at rate 8 and ≈ +0.5%
prompt growth on documents; arm A (no training) loses ≥ 10 pt on documents (the decoder has never read a question from
slots); the trained arm Q ties the control within ±1.5 pt on documents and loses most on text, where exact numbers and
entities matter; probe R reproduces the question verbatim at rates 4 and 8 and starts dropping content words at 16-32.
**Marked 2026-12-11 (gate 2, seed 42, job 196240):** G0 and arm A held. The arm-Q prediction was WRONG: −6.7 pt
[−9.0, −4.5] on documents, and text lost the same −6.7 (not "most"); photos −5.3, mixed −4.2. Probe R: provisional, not
"held" (its cell 196095 failed health on the photo plain-text control, 65 / 100); on documents the shape was as predicted
but not verbatim: exact copy .92 / .89 at rates 4 / 8, word recall .87 / .74 at 16 / 32 (n 100).
**Health bar for a question-as-slots finetune (owner REQUEST 2026-12-14 17:35, option (b) of the checkpoint: "set to
arm Q's own level — its miss came from the arm, not from an unhealthy run"):** for arm Q2 (and any later
question-as-slots finetune) the loss bar is **last-10 training loss ≤ .480** (arm Q seed 42, job 196239), with the gap
to the control's .392 (s42) / .400 (s43) printed beside it; the other bars are unchanged (437 / 437 steps, no NaN,
config check 0 unexpected). Arm Q seed 42's own miss of the OLD bar stays reported as MISSED (.480 vs .392): the new
reading applies from Q2 on and is never written back onto 196239.

## Hard rules
1. Submissions only via `expmon launch --exp qmem` / `expmon sweep --exp qmem`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND a replicate.
5. Report epochs / rows seen, never bare step counts (steps are incomparable across effective batch).
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Settled by campaign 'qcomp' (hold constant what won, do not retry what closed): cap-32 count (provisional, decides nothing): health_q.sbatch e12e9adf CAP=32 on 18 files, COMPLETED 0:0 3 s homer-020. Control finetunes' recorded cap-32 files, answers with >= 30 tokens: documents 20 / 17 of 1,500 (1.3% / 1.1%), photos 109 / 108 (7.3% / 7.2%), text 43 / 39 (2.9% / 2.6%). Only those rows can change at the 512 cap: worst case documents QD - control +10.8 pt [+8.7,+12.9] s42, +4.5 [+2.5,+6.5] s43; text +2.2 / +0.1; photos -3.9 / -4.4 (cannot be settled without the real control read) — job 195809, closed; health cell PASS (s43 eval dir): 6 files, 0 unparseable, at the 512 cap 0-2 / 1,500 (photos 2 = 0.13%), same slot totals as s42; COMPLETED 0:0 2 s homer-020 — job 195798, closed; health cell PASS (s42 eval dir): 6 files, 0 unparseable, at the 512 cap 0 on every file, slots docs 662,293 (QD) / 646,042 (no question), text 83,114 / 80,003, mixed 335,036; COMPLETED 0:0 2 s homer-020 — job 195797, closed; health OK: arm Q s43 reads, 6/6 sets rc 0, COMPLETED 0:0 1:58:55 homer-010, n 1,500 (mixed 500), judge on every row, 0 unparseable, 0 exceeds, 0 Error 802, answers at the 512 cap <= 2/1,500 (195798), query_dependent as launched. Same model with vs without the question: documents .702 vs .623 = +7.9 pt [+5.9,+9.8] (173/55), text .745 vs .711 = +3.4 [+1.4,+5.3]; photos .707; mixed guard vs control s43 .686 vs .646 = +4.0 [-0.2,+8.0] p .07, slots +3.3% — job 195794, closed; health OK: arm Q s42 reads, 6/6 sets rc 0, COMPLETED 0:0 1:59:24 homer-010, n 1,500 (mixed 500), judge on every row, 0 unparseable, 0 exceeds, 0 Error 802, 0 answers at the 512 cap (195797), query_dependent as launched. Same model with vs without the question: documents .770 vs .619 = +15.1 pt [+12.9,+17.3] (272/46), text .767 vs .704 = +6.3 [+4.4,+8.3]; photos .718; mixed guard vs control s42 .744 vs .664 = +8.0 [+4.4,+11.6] p<.001, slots +3.3% — job 195793, closed; health OK: arm Q finetune s43, 437/437 steps = 28,000 rows (1 epoch), COMPLETED 0:0 10:55:10 homer-018, no NaN, config check 5 diffs 0 unexpected, query-dependent collator line once; last-10 loss .353 vs control .400 (195192); final held-out loss .348 vs .338. Gate 2 waits on the control's cap-512 reads (campaign longread) — job 195783, closed
8. No shared file is edited here (the "never" list): they are RUN; cells pair on their md5s.
9. The only trainings are arm Q's two finetunes under `expQ/qmem/`, arm Q2's (released 2026-12-14) and arm QR's seed 42
   (released 2026-12-15; its seed 43 only by the owner's word). Any
   other training, or a second change inside an arm, is a proposal to the owner, never an arm here (one variable per
   round, owner 2026-10-30).
10. The documents' slots stay question-free (owner, QUESTION.md:3-4): never `query_dependent`, never a question in a
    document chunk. NO route-then-expand, no raw page or raw tile in the decoder prompt, no picked-page trick — as an
    arm or as a proposal (owner, 2026-11-18). Raw-page scores may be quoted as a ceiling only.
11. Never run python, pixi, a dataset load or a model load on the login node: every script goes through
    `expmon launch` (CPU cells on `gpu-be --gres=gpu:0`). Stdlib python on small JSON (`paired_judge.py`) is fine.
12. Never touch the live siblings `longread` and `qcomp` (their jobs, dirs, scripts, outputs), and never the expmon
    daemon except through `expmon daemon`.

## Wake checklist (expmon grid tooling)
1. `expmon grid qmem` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon sweep --exp qmem --stage <S> --parent <jid> --dry-run <launcher> 'V=a,b'`, then for real.
4. `expmon probe <jid> --step <rows seen> <metric>=<val>` for in-flight arms.
5. Rewrite STATE.md and `docs/question_compression.md`; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails herve.dejean@naverlabs.com and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO qmem: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
