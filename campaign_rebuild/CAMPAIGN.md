# CAMPAIGN rebuild — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-11-25 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-02-23** (launches allowed through that day 23:59) · owner herve.dejean@naverlabs.com · wakes run `claude-opus-5-5`

## Mission
Successor of campaign 'slotcheck' (report `campaign_slotcheck/REPORT.md`, brief `campaign_slotcheck/SUCCESSOR.md`,
findings `docs/slot_checks.md`). **Question (owner, 2026-11-25 18:40 / 18:54 / ~19:25, hand-offs 4c0b26 + d30825):**
rebuild stage 2 so the image slots keep the page's words. Owner's words: "A — a new campaign, stage 2 with a larger
share of page transcription on document pages (one change) plus a second seed of the current stage-2 recipe as
control; gate 1 = page word recall on the 100 untrained dense pages and on eval pages, stop at ~63 GPU-h if it fails;
gate 2 = finetune + paired judge on documents, photos, text"; "build BOTH stage-2 runs on the spread <MEM> layout";
"yes" to three more arms: transcription from anywhere on the page, fp32 training, a finetune with the wrong labels removed.
**Why (slotcheck):** text slots of the page's transcription beside the image slots +5.0 pt [+2.5, +7.6] (1,000 paired Q);
~120 slots per page hold a dense page's words once trained on it (recall .921 vs .702, 100 pages). The limit is what
stage 2 teaches, not the slot count.
**The numbers that decide it:** gate 1 = page word recall, change − control, paired per page; gate 2 = judge accuracy
on documents, change − control, paired per question, photos and text as guards.
**Regime of every number:** page word recall in [0, 1] = share of the reference transcription's words found in the
model's rebuild from the slots (`scripts/longdoc/mem_recall.py --arm ae` vs `--arm ref`, paired by
`scripts/longdoc/recall_pair.py`; plain `<AE>` prompt, 768 new tokens). Judge accuracy in [0, 1], pt = .01, Qwen3-8B rubric
judge (`scripts/judge_mm_docqa.py`), greedy, answer cap 32 (the shared `eval_mm_4b.sh` default, kept so files pair with
the recorded ones), paired per `query_id` by `scripts/paired_judge.py` (bootstrap 95% CI + exact McNemar). Sets:
documents `eval_data/mm_docqa_1500_1m`, photos `eval_data/mm_naturalqa_1500`, text `eval_data/text_mrqa_ood_1500`
(`CML=4096`), PX=1003520. Compression rate everywhere: 8 tokens per slot, ≈ 108 slots per document page (646,042 / 1,500
questions / 4 pages). Uncompressed decoder on the same questions: recorded files in `expQ/base_qwen35_4b/eval/`.
Models: R2 = the recorded stage 2 `expQ/archq3/pt_mm_5M_spread/model` (seed 42, code e936195, 2026-11-04); R = its
finetunes `expQ/ft_mm_4b_184778/model` (s42) / `expQ/ft_mm_4b_184780/model` (s43); R's documents / photos evals sit in
their `eval/`, R's text evals in `expQ/freeze/ref_s4{2,3}/eval/` (R s43 text .724).

## Arms — what varies, what is held constant
Stage-2 recipe = the recorded overrides of `expQ/archq3/pt_mm_5M_spread/.hydra/overrides.yaml`, exactly: start
`expQ/archq3/pt_text_5M_spread/model`; data `mm_pretrain_pdfa_1m_desc:80000, mm_pretrain_wiki_1m_desc:30000,
mm_pretrain_natural_desc:50000`, 160k rows (the dense sets exclude exactly these pdfa rows: build 191891); task mix
image AE .2 / text .5 / image continuation .05 / desc .15 / find .1; bs 8 × accum 8, lr 3e-5, bf16, KD .5, teacher
inputs (6,144), merger LoRA, 1,003,520 px, `ae_target_max_tokens` 768. **Every stage-2 arm runs seed 43**
(`++hf_training.seed=43`, as 184780 did) on today's committed code, so change − K is one variable on one code date.
| arm | launcher (committed) | the one change | held constant | baseline | gate | GPU-h |
|---|---|---|---|---|---|---|
| K. control | `scripts/rebuild/pt_stage2.sbatch K` | none (seed 43) | the recipe | R2 (seed floor + code drift) | — | 30 |
| S. transcription share | `scripts/rebuild/pt_stage2.sbatch S` | document rows (`source` = `pdfa` or `wiki-ss`): image AE .45 / text .25 / cont .05 / desc .15 / find .1; photo rows (`cauldron/*`) keep today's mix. Collator kwargs `mix_sources` + `mix_override` (`pisco/mm_collator.py`) | everything else | K | gate 1, then gate 2 | 30 + 14 |
| W. window targets | `scripts/rebuild/pt_stage2.sbatch W` | on document rows whose page text exceeds 768 tokens, half of the image-AE rows (`ae_window_p` .5) target a 768-token window starting at a uniform random token ≥ 1 (a full window fits) instead of the top; its first 16 tokens (`ae_window_cue`) are given in clear: `<AE> cue <MEM>*n <bos> window[16:] <eos>`, the cue masked. Rows ≤ 768 tokens, the other half, continuation and find unchanged | task mix, everything else | K | gate 1 (W) | 30 |
| P. fp32 masters | `scripts/rebuild/pt_stage2.sbatch P` | `++model_config_overrides.torch_dtype=float32 ++model_config_overrides.frozen_base_dtype=bfloat16`: trainable weights in fp32, frozen base and bf16 autocast unchanged; lr 3e-5 held (owner 2026-11-25). Round 1 found fp32 at the bf16 rate too high for finetuning (loss .662 vs .600 at step 10), so a tie or loss closes ONLY "fp32 masters at lr 3e-5", never fp32 in stage 2; only a pass is clean | everything else | K | gate 1 | 30 (smoke measures) |
| L. cleaned finetune labels | `scripts/rebuild/ft.sbatch L <42\|43>` over `data/rebuild_ft_clean_{docpages,natural}` (to build) | finetune rows whose teacher label the Qwen3-8B rubric judge scores wrong against the dataset gold are DROPPED, not replaced (owner 2026-11-25); a refusal label ("the document does not specify …") counts as wrong UNLESS the dataset gold is itself a refusal (owner 2026-12-01 19:30, BLOCKED.md option B; launcher env `L_KEEP_GOLD_REFUSAL=1`): `scripts/mmrl_teacher_split.py dump` → `judge_mm_docqa.py` → `build --out_pd` (run, never edited), on BOTH `mm_ft_docpages_20k_1m_teacher` (first 20,000 rows) and `mm_ft_natural_8k_teacher` (first 8,000). The old split (`expQ/mmrl_split/`) judged the 451k-px labels, not these: never reused. Report rows and optimizer steps beside R's (28,000 rows, 437 steps): neither a tie nor a pass separates cleaner labels from fewer rows: a pass means "dropping the judged-wrong rows helps" (adoptable), never "wrong labels cause the loss"; a random-drop control finetune would separate them (≈ 14 GPU-h, not in the budget: an owner question only if L passes) | start R2, the 184778 (s42) / 184780 (s43) finetune recipe, 1 epoch | R s42 / s43 | gate 2 (L) | 28 |
Gate-2 finetunes of a stage-2 arm: `scripts/rebuild/ft.sbatch <ARM> 42` = the 184778 argv exactly (28k rows, bs 1 × accum
64, lr 2e-5, bf16, connector_out_norm init .461) from `expQ/rebuild/<ARM>/model`; K is finetuned the same way.
P's checkpoint saved `torch_dtype=float32`, so P's finetunes add exactly `++model_config_overrides.torch_dtype=bfloat16
++model_config_overrides.frozen_base_dtype=null` (`ft.sbatch`:37-39) and train in bf16 like K-ft; the config check
allows these two keys for P only (clarified 2026-12-04; every P finetune ran this way, jobs 194989 / 195192).
Start order: the feasibility gate ALONE (Decision gates); then K, S, W, P side by side after each passes its 20-step
smoke; L at once after the gate (CPU dump + judge first). Arms run in parallel, never one after another.

**Code path held equal to R's (question review 2026-11-25):** a photo finetune row holds one image
(`scripts/build_mm_natural_qa.py:82`) and the finetune runs bs 1 padded to 64, so R's finetunes trained the 8,000 photo
rows through the one-row pad leak (docs/slot_checks.md, check 2a, corrected). The pad guard of hand-off 2de131 is now
opt-in (`PISCOConfig.one_row_pad_guard`, default False) and no launcher here turns it on, so L − R and K-ft − R differ
only in what the arm changes. Turning it on is its own arm, parked (rule 9). Pre-arm proof (the pisco chat, 2026-11-25):
`scripts/rebuild/preflight_cpu.sbatch` = the unit tests (`TestRebuildOptions`: off = the old collator's RNG stream draw
for draw, against commit 69869340) + every arm's resolved config through the committed launchers (Hydra `--cfg job`, no
training) passing `config_check.py`. The first wake re-reads its RESULT line and `git status pisco/` (clean); else BLOCKED.md.

Rules: every arm is a committed launcher. `pt_stage2.sbatch` / `ft.sbatch` check the run's resolved
`training_config.yaml` against the recorded one as soon as it is written (`scripts/rebuild/config_check.py`, an
allow-list per arm: seed, that arm's change, `max_steps` in a smoke; finetunes: the start model, or L's data) and kill
the run on any other difference.
A comparison with a difference not listed here is not a result. A relaunch repeats the original command exactly.
- Outputs: `expQ/rebuild/<arm>/` (stage 2), `expQ/rebuild/ft_<arm>_s<seed>/` (finetunes), eval cells on symlinked
  model dirs `expQ/rebuild/<cell>/model`, recall under `expQ/rebuild/recall/`. Never write into a recorded dir.
- Every intent note records the md5 of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`,
  `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py`, `scripts/longdoc/mem_recall.py` and the git SHA.
  Two cells pair only on the same md5s; image answers move on homer-[005-009] (exclude them for evals).
- R's recorded eval files are the gate-2 baseline of arm L only if a re-run of R s42 on documents with today's md5s
  gives ≥ 99.5% identical answers (the 188419 check); otherwise R's six evals are re-run first (+6 GPU-h).

## Decision gates
House bars (campaign_longdoc/CAMPAIGN.md:107): a gain needs 3 pt with the 95% CI above 0; "no effect" needs the CI
inside ±3 pt. Noise band 1.2 pt: below it nothing is a result. Decide each arm as soon as its cells end.
- **Feasibility gate (first, ALONE, ≈ 1.5 GPU-h): can gate 1 be read on today's code?** `scripts/rebuild/recall.sbatch`
  (to write: slotcheck's `recall.sbatch` with outputs under `expQ/rebuild/recall/` and any model dir as ARM; same
  `mem_recall.py`, md5 recorded) on `eval_data/slotcheck_dense100`: R2 must give .702 ± .01 (job 191893), the slotcheck
  overfit model `expQ/slotcheck/o_bf16/model` .921 ± .01 (known positive, job 192209), the reference paired with itself
  1.000. FAIL → the campaign STOPS before any training: BLOCKED.md "gate 1 cannot be read on today's code" with the
  numbers, NEXT `waiting-owner`. A bug in the new launcher is not a finding: fix it and re-run.
  **Read 2026-11-25, decided by the owner 2026-11-30 17:10 ("stage 2: yes", option A): PASSED.** o_bf16 .921 (100 / 100
  identical, 193566), reference 1.000 (193567); R2 .715 (193565) missed .702 ± .01 by .003 = greedy-readout noise of a
  non-confident model (today − recorded +1.3 pt [−2.4, +5.2], sign p .54), counted as passed. In exchange, gate 1 below
  reads every model of one page set in ONE recall job (one node), with a fresh R2 pass beside K.
- **Seed floor (first read of gate 1):** K − R2 per page on every gate-1 set. A change arm's gain must exceed |K − R2|
  on that set, or it is reported as inside the floor, never as a gain.
- **Gate 1 (S, P; n = 100 + 100 + 360 pages, paired per page, sign test + bootstrap CI):** plain-AE page word recall on
  `eval_data/slotcheck_dense100_heldout`, `eval_data/slotcheck_dense100` (both untrained, R2 .670 / .702, text-layer
  ceiling .983 / .974, job 191893) and the gold pages of `mm_docqa_1500_1m` (`mem_recall.py --per_source 120`, 360 pages;
  reference = one `--arm ref` pass shared by every model). PASS = change − K ≥ +3 pt with the CI above 0 and above the
  seed floor on held-out dense pages AND on eval pages → its gate-2 finetune. FAIL on both → `closed`, no finetune.
  One of two → reported, ONE owner question. Report beside it: recall by fifth of the page (the .87 → .75 top-to-bottom
  slope) and the share of document AE targets cut at 768 tokens. **Read rule (owner, option A, 2026-11-30):** all models
  of one page set (K, S, W, P and a fresh R2) are read in ONE `recall.sbatch` job (one node, several `NAME:MODEL:SET`
  passes); R2's read-to-read difference (fresh − 193565 on dense100) is reported beside the seed floor.
- **Gate 1 for W (n = 100 long pages + the sets above):** guard = W's plain-AE recall on the three sets above is not
  below K by more than the seed floor. Its own read: on 100 untrained pdfa pages of at least 1,536 tokens, so the last
  window shares no token with the top window every arm trains on (`eval_data/rebuild_long100`, built from the untrained
  tail like build 191891 by `scripts/rebuild/build_long100.py`; readout `scripts/rebuild/cued_recall.py`, reference = the
  window's own text layer after the cue, paired by `scripts/rebuild/cued_pair.py`), the cued readout of each page's LAST 768 tokens (the W prompt,
  same cue length), for W and K, each with the page's own slots and with another page's slots. Content gain = own −
  other recall. K is read twice: in the W prompt and in the image-continuation prompt (the same 16 tokens in clear
  before the slots, no `<AE>` — a format K trained on); K's content gain is the LARGER of the two, so a W pass cannot
  come from W merely knowing the cue format. PASS = W's content gain − K's ≥ +3 pt with the CI above 0, guard held.
  The other-page read is the known-negative control (no content → near the floor). Known-positive control: the same
  cued readout of the TOP window of each long page in the continuation format, on K: own − other must be ≥ +10 pt
  with the CI above 0, else the readout registers no content and W's gate decides nothing (fix the readout, re-run).
- **Finetune floor:** K-ft (s42) is ALWAYS trained and evaluated, whatever gate 1 says. Floor = |K-ft − R s42| per set
  (stage-2 seed + code drift at finetune level).
- **Gate 2 (S, and W / P if the owner releases them; n = 1,500 paired Q per set, finetune seed 42):** change-ft − K-ft.
  PASS = documents ≥ +3 pt with the CI above 0 AND above the finetune floor, and neither photos nor text loses ≥ 3 pt
  with the CI below 0. Report beside it: the uncompressed decoder on the same questions, the compression-rate column,
  per-source rows (infovqa / mpdocvqa / slidevqa).
- **Gate 2 for L (n = 1,500 paired Q per set, both seeds):** L s42 − R s42 and L s43 − R s43. PASS = documents ≥ +3 pt
  with the CI above 0 at both seeds AND the s42 gain above the finetune floor (so a shift from today's training code
  cannot pass as a label effect), guards as above. Report rows dropped per source (n kept / n judged). Prior, a
  different model: dropping teacher-wrong rows was null at 500 Q, one seed, old judge (`mmrl_ft_20k_pd` .510 vs .510,
  docs/data_review.md:47).
- **Promising, then ONE repeat (owner 12 Nov).** A gain with McNemar / sign p < .05, positive everywhere it was read,
  no guard losing beyond its floor, but under the 3-pt bar is PROMISING, never closed as a fail. No untouched document
  set exists, so its repeat is the seed-43 finetune pair (change-ft s43 vs K-ft s43, ≈ 24 GPU-h): ONE owner question
  with that cost, judged once at the same bar. Never a second repeat.
- **Health per arm** (a 0.0 that is a bug looks exactly like a negative result): smoke = s/step (the tqdm clock from
  step 10 to step 20, start-up excluded), peak memory, the loss falling, the config diff as the Rules say; `<MEM>`s per
  page are fixed by the rate and pixel keys the config check holds equal. S and W: the collator prints its task counts
  only every 5,000 rows per dataloader worker (4 workers), so a 20-step smoke (320 rows per worker) prints none. Wiring
  check at the full run's first print (20,000 rows, ≈ step 312, summed over the 4 workers): a task share more than 5 pt
  off its mix (S: the document-row override and the photo-row mix; W: `image_ae` + `image_ae_window` vs .2 on document
  rows, and `image_ae_window` > 0) → `expmon kill`, `closed "health"`. "Off its mix" is read after K's fallback
  shift on the same source (K, first print, document rows: image_ae .277 / desc .077 for a .2 / .15 mix, +7.7 / −7.3 pt:
  desc rows without a chat become image_ae): an arm's share minus K's shift, vs its mix (read 2026-12-01: S .524 − .077
  = .447 vs .45, W .282 vs K .277, all others within 1 pt). The 1-pt bar is read on the last print (≈ 160,000
  rows) with K's counts on the same source beside it (a desc / find row without a chat falls back to `image_ae` in
  every arm, so K shows the fallback floor). Stage 2 ends at 2,499 steps (160k rows, 1 epoch) with a
  final loss within 10% of R2's .90; recall cells print `mem_position_stride=8` and non-empty text on a 5-page
  plumbing pass; eval cells 1,500 rows, a `judge` on every row, 0 unparseable, no "exceeds" error. L
  (`scripts/rebuild/l_labels.sbatch`, smoke = its first 300 rows per set): rows judged = rows dumped; 100 planted rows
  per set, 50 exact copies of gold scored right and 50 golds swapped with another row's different gold scored wrong,
  each kind ≥ 48 / 50. A cell that fails health is `closed "health"` and relaunched once.
- Small cells are plumbing (`LIMIT`, `--limit`, the 20-step smoke): they prove the path runs and decide nothing.
- A NEW metric (one the wake designs itself) closes nothing until its row here states its n (cells or pairs) and
  a known-positive control it recovers. Next to any threshold count, report the paired per-item test.
- Headline claims in STATE.md and the ledger are prefixed `provisional:` until the next critic pass, or until the
  next wake re-derives them from `expmon grid`.
- **On acceptance:** nothing is switched on by the wake; this campaign delivers trained models and findings. Default-on
  is refused because the judge is not proper: frozen for the wake by prose only; no tool plants a gain; no second
  program tested on planted cases; paired on every item yes, but every set has been reused by past campaigns; no
  automatic revert. So: a passing arm reaches the pisco chats as a hand-off (adopt the stage-2 recipe) and the owner
  as ONE question.

## Budget and caps
- GPU-hours: **225** (raised from 190 by the owner, REQUEST 2026-12-01 19:30, "yes" to BLOCKED.md question 1 option A:
  every gate as written, incl. S's finetune if S passes gate 1; first set 2026-11-25 at 190 = owner's ≈ 175 + 15 for the
  label judge, arm L's evals and recall on five models). Measured split (wake 2026-12-01 19:00, from sacct and tqdm): spent 104.4 by 12-01
  19:00 · stage 2 (4 runs) ≈ 130 in all · gate-1 recall ≈ 31 (28 s/page, job 193565; 22 s/page reference, 193567) ·
  K-ft + 3 evals ≈ 14 (finetune 11:14 h, 183814) · arm L (judge, 2 finetunes, 6 evals) ≈ 31 · S-ft + 3 evals ≈ 14 if S
  passes → ≈ 225. Cells: ≤ 60. Over either: BLOCKED.md.
- **Owner checkpoints:** (1) W or P passes gate 1 → their gate-2 finetunes (≈ 14 GPU-h each) are outside the 225:
  ONE question. **Answered for P (REQUEST 2026-12-02 21:08, "yes" to option A): P's finetune s42 + its 3 evals, ≈ 12.7
  GPU-h, nothing more; W closed, so no other checkpoint-1 spend exists.** (2) A PROMISING gate 2 → the seed-43 repeat, ONE question. A gate-2 PASS on one finetune seed (P, read 2026-12-03) is
  not a conclusion (hard rule 4): its seed-43 pair (change-ft s43 vs K-ft s43 + 6 evals, ≈ 24 GPU-h) is the same ONE
  question, and the adopt hand-off to the pisco chats waits for its read. **Answered for P (REQUEST 2026-12-03 17:55,
  "yes" to option A): `ft.sbatch P 43` + `ft.sbatch K 43` + their 6 evals, ≈ 24 GPU-h inside the 225, read once at the
  gate-2 bar; never a third seed.** (3) P's smoke projects stage 2 over 40 GPU-h → ONE question before its full run.
  (4) The end: the verdicts as ONE question. **S and L ruled early (REQUEST 2026-12-03 17:56, "yes" to option A): S
  closed at gate 1, its low stage-2 loss (.795) accepted as its task mix, no relaunch; L closed, no pass, no repeat.**
  **P ruled (REQUEST 2026-12-04 16:38, "yes" to option A): "consistent with a gain of about 2-3 pt on documents and
  photos, not confirmed at the bar"; candidate hand-off to the pisco chats (227024), not adopted. Every checkpoint is
  answered; the campaign closed (report, retro, standby) the same day.**
- at most CAMP_MAX_TRAIN (6) trainings in flight; at most CAMP_MAX_SUBMIT_PER_WAKE (4) new submissions per wake.
- Trainings: 1 A100, `-p gpu` (the owner's shared 8-GPU cap; `--requeue`, resumable), after `gpucap land a100 1`;
  `--time` = the smoke's s/step × steps × 1.25. Inference and CPU cells: `-p gpu-be --exclude=homer-[005-009]`,
  `--time` = measured cell wall × 3, CPU jobs `--gres=gpu:0`. `--mem` from the smoke's MaxRSS × 1.5 (160k rows load into RAM).
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL.
- **Live sibling `longdoc`** (armed; campaign_longdoc/CAMPAIGN.md): inference cells on `gpu-be`, at most 2 on `gpu`, no
  training; writes `scripts/longdoc/**`, `expQ/longdoc/**`, `docs/longdoc_diagnosis.md`, `eval_data/longdoc_*`; may
  patch `scripts/eval_mm_docqa.py` and `eval_mm_4b.sh` (record md5s with every cell). This campaign never touches its
  jobs, dirs or outputs. Campaigns `slotcheck`, `freeze`, `probes`, `qafreeze`, `spread`, `longchunk` are stood down or
  closed: read their files, write nothing there.

## Deliverable — how results reach the owner
`docs/stage2_rebuild.md` (to write), rewritten (never appended) whenever a gate decides: ONE table per gate, columns
naming metric and direction — arm | model | set | n (pages or pairs) | metric ↑ | K (control) ↑ | difference (95% CI,
sign / McNemar p) | seed floor | uncompressed judge accuracy ↑ on the same questions (gate 2) | compression rate (8
tokens per slot; slots per page) | health | verdict — and under each table ONE line on what it means for the stage-2
recipe. Every decided gate also gets one `expmon note` with its headline number. The default page is
`expmon display --exp rebuild`.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, wall-time misestimate) | relaunch the same command, `--time` re-derived; a training resumes from its checkpoint | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` | relaunch the dead cells with `--exclude=<n>` | 1 exclude-relaunch per cell |
| collapse: NaN loss, or the loss at its first value for 2 probes | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a training older than 1 h | `expmon occupancy`; record it; kill only if the GPU is idle (dataloader stall) | 1 kill-relaunch per arm |
| a cell of a listed arm is missing | `expmon launch --exp rebuild …` | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h with an oversized `--time` or `--mem` | `scontrol update JobId=… TimeLimit=…` / `MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| an inference cell PENDING > 6 h on `gpu-be` for Priority | `scontrol update JobId=… Partition=gpu,gpu-be` after `gpucap land a100 1` | trainings + this ≤ 8 GPUs on `gpu` |
| the expmon daemon is gone | `expmon daemon` | — |
| a straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a gate needs a launcher, builder, set or readout script | write it under `scripts/rebuild/` (freely patchable); smoke with a `LIMIT` / `--limit` run, then the full cell | never a shared file (hard rule 8) |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md | 1 patch per symptom, then BLOCKED.md |
Anything else: BLOCKED.md and stop.

## Patchable
CAMP_PATCH_LINES in campaign.conf is what is enforced and it wins over this section.
- **freely patchable:** `scripts/rebuild/**`, `expQ/rebuild/**`, `campaign_rebuild/**` (never campaign.conf),
  `docs/stage2_rebuild.md`, new sets `eval_data/rebuild_*` and `data/rebuild_*`.
- **patchable IF an invariant holds** (its output pasted in STATE.md that wake): `scripts/rebuild/pt_stage2.sbatch` and
  `ft.sbatch` — header, paths, env plumbing, logging. Invariant: `bash -n` passes and the printed config diff against the
  recorded `training_config.yaml` (stage 2: `expQ/archq3/pt_mm_5M_spread`; finetune: `expQ/ft_mm_4b_184778`) lists only
  seed, the arm's change, data path (L only) and output paths. A launcher a running or finished cell used is frozen for
  THAT cell.
- **never:** `pisco/**`, `test_*.py`, `pt_mm_4b.sh`, `ft_mm_4b.sh`, `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`,
  `scripts/judge_*.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/probe_mem_recall.py`,
  `scripts/mmrl_teacher_split.py`, `scripts/longdoc/**`, `scripts/slotcheck/**` (run them, never edit), existing
  `eval_data/` sets, `data/**` other than `data/rebuild_*`, recorded models and result files (`expQ/**` other than
  `expQ/rebuild/`), everything of the live sibling, and `EXPERIMENTS.md` except through `expmon note`. A needed change
  in a "never" path is a hand-off to the pisco chats (`expmon handoff add --to pisco`).

## The wake owns the science
The arms are the owner's and fixed before launch (window rule, share, label rule): never tuned on gate 1. The wake
launches the cells, reads the gates, closes decided arms, writes readouts and sets the gates name, and amends this law
when evidence refutes it — a wrong prediction is kept and marked, never quietly deleted.
The prediction written before any cell, kept and marked if wrong: S raises held-out dense-page recall by ≥ 3 pt (the
overfit reached .921) and gains 1-3 pt on documents at gate 2; W leaves plain-AE recall inside the floor and raises
bottom-window content recall; P ties K inside the floor (fp32 tied bf16 at finetune, round 1); L ties R within ±2 pt
at both seeds (prior null).
**Marked 2026-12-02 (gate 1 / gate 2 read):** S — WRONG (held-out dense +2.3 pt [−2.5, +6.9], eval pages +1.6; job
194826 / 194828). W — WRONG on both halves (plain recall −4.0 pt on dense100, beyond the 1.7 floor, job 194827;
bottom-window content gain W − K −0.6 pt, job 194801). P — WRONG at gate 1 (+8.6 pt held-out dense, +5.9 dense100,
+1.5 eval pages) and at gate 2 (marked 2026-12-03: P-ft − K-ft documents +3.3 pt [+1.2, +5.3] p .003, photos +2.2,
text −0.5; job 194990 / 194991 / 195047, finetune seed 42; marked 2026-12-04, seed 43: documents +2.1 [+0.1, +4.2]
p .049, photos +2.7, text +0.5; job 195194 / 195296 / 195297 — above the 0.9-pt floor, under the 3-pt bar). L — held at s42 (+0.9), missed at s43 (+2.4).

## Hard rules
1. Submissions only via `expmon launch --exp rebuild` / `expmon sweep --exp rebuild`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND the repeat.
5. Report rows seen / epochs and n (pages, pairs) with every number, never bare step counts.
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Settled by campaign 'slotcheck' (hold constant, do not retry): the finetune 4-document cap drops no answer page (0 of
   20,000 rows, job 191663); training-style padding costs nothing (+0.5 / +0.9 pt, 1,500 Q × 2 seeds); a one-row padded
   compressor batch leaks pads (latent, no training path takes it; hand-off 2de131); text slots of the transcription beside
   image slots +5.0 pt [+2.5, +7.6] (1,000 Q, jobs 192223 / 192239); slot capacity is not the limit (overfit recall .921 vs
   .702, job 192209).
8. No shared file is edited here (the "never" list): they are RUN; the live sibling pairs on their md5s.
9. The only trainings are arms K, S, W, P (stage 2) and their gate-2 finetunes, and arm L's two finetunes, under
   `expQ/rebuild/`. Any other training, or a second change in an arm, is a proposal to the owner, never an arm here.
10. NO route-then-expand, no raw page or raw tile in the decoder prompt, no picked-page trick — as an arm or as a
    proposal (owner, 2026-11-18). Raw-page scores may be quoted as a ceiling only.
11. Never run python, pixi, a dataset load or a model load on the login node: every script goes through
    `expmon launch` (CPU jobs on `gpu-be --gres=gpu:0`). Stdlib python on small JSON (`paired_judge.py`) is fine.
12. Dead ends — do not retry: compression rate 16 or 32; the `<MEM>` mixer, a linear or moving connector, a
    density-adaptive rate, a bidirectional compressor on Qwen3.5, PPE, per-head scales, archq3b slot order, untrained
    slot dropping (campaign_spread/CAMPAIGN.md:287-298); evidence-then-answer labels, gold-only pages as a fix,
    route-then-densify at rate 4, OCR words for photo text, passage order (campaign_probes/CAMPAIGN.md:39-45); a
    decoder-only QA finetune on a compressor that never saw QA (campaign_freeze); long-chunk stage 1 at 1,024 / 2,048
    tokens; query-dependent compression, more finetune data, ViT LoRA, KL at finetune, RAFT, a rate changed at
    inference only. Never judge with EM / F1 alone: the judge accuracy decides.
13. Never touch the live sibling `longdoc` (its jobs, dirs, outputs) and never the expmon daemon job 188764 except
    through `expmon daemon`.

## Wake checklist (expmon grid tooling)
1. `expmon grid rebuild` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon launch --exp rebuild --stage <S> --parent <jid> --dependency afterok:<jid> …`.
4. `expmon probe <jid> --step <rows seen> <metric>=<val>` for in-flight trainings.
5. Rewrite STATE.md and `docs/stage2_rebuild.md`; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails herve.dejean@naverlabs.com and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO rebuild: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
