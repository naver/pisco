# CAMPAIGN qcomp — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-09 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-03-09** (launches allowed through that day 23:59) · owner herve.dejean@naverlabs.com · wakes run `claude-opus-5-5`

## Mission
Successor of campaign 'rebuild' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm.
**Question (owner, 2026-12-09, `campaign_qcomp/QUESTION.md`):** does query-dependent compression (OSCAR style — the
question is fed to the compressor too, so a page's `<MEM>` slots are written for that question) make the slots better
on today's model, measured fairly, and is the gain worth losing the reusable index (every new question re-compresses
its pages)?
**Owner direction (REQUEST 2026-12-10 17:24, binding, tightens everything below):** the owner wants document
compression INDEPENDENT of the question; question-aware (OSCAR-style) compression is not the direction. So: launch
NOTHING new (no arm Z, no extra reads, no relaunch of a read). Gate 2 is read ONCE, with no GPU
(`scripts/qcomp/gate2_read.py`), when campaign longread's 9 cap-512 house files (control s42 / s43 + uncompressed,
documents / photos / text) are judged and pass its health job; the final table in `docs/query_compression.md` is framed
as "the gap question-free slots leave"; then report, retro, standby. If those files never come (longread's cells end
without them and nothing of its arm C is queued), close with the worst-case bound already measured (job 195809). No
opt-in hand-off and no owner question follow a pass: the owner already chose the direction.
**The number that decides it:** judge accuracy on documents, QD-ft − control, paired per question, at BOTH finetune
seeds. The cost (compression time per question; index reusable yes / no) is reported beside every score and is never
traded against it by the wake — the owner weighs it.
**Regime of every number:** judge accuracy in [0, 1], pt = .01, Qwen3-8B rubric judge (`scripts/judge_mm_docqa.py`,
greedy), paired per `query_id` by `scripts/paired_judge.py` (bootstrap 95% CI + exact McNemar). Sets, n 1,500 each:
documents `eval_data/mm_docqa_1500_1m`, photos `eval_data/mm_naturalqa_1500`, text `eval_data/text_mrqa_ood_1500`
(`CML=4096`); `PX=1003520`, `TOPK=4`. Compression rate everywhere 8 tokens per slot: 107.7 slots per document page,
52.9 per photo, 53.3 per text question (docs/stage2_rebuild.md:91-92). Answer cap: the raised cap campaign longread
fixes — `MNT=512` (longdoc's cap; 2.1-2.7% of answers at the cap, bar 5%, EXPERIMENTS.md:1425) unless
`campaign_longread/CAMPAIGN.md` states another; read that law (read-only) before the first eval and record the cap used.
Models: start, held fixed = `expQ/rebuild/P/model` (fp32 stage 2 of campaign rebuild, hand-off 227024); control = its
ordinary finetunes `expQ/rebuild/ft_P_s42/model` and `ft_P_s43/model` (`scripts/rebuild/ft.sbatch P <42|43>`: 28,000
rows, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, ≈ 11 h on one A100 — jobs 194989 / 195192).
**Headline score:** documents judge accuracy, `eval_data/mm_docqa_1500_1m`, n 1,500 paired — now **.649 / .645**, target **≥ .679 / .675** (seeds 42 / 43).
Now = the control at cap 32, uncompressed decoder .809 (docs/stage2_rebuild.md:97, 100); target = QD-ft − control
**≥ +3 pt with the 95% CI above 0 at both seeds** at the raised cap (the control's raised-cap value, from longread's
arm C, replaces the cap-32 base once measured), photos and text not losing ≥ 3 pt.

## Arms — what varies, what is held constant
Finetune recipe = `scripts/rebuild/ft.sbatch P <seed>` field for field (its own config check against
`expQ/ft_mm_4b_184778/training_config.yaml`). The ONE change of arm Q is the Hydra append form
`+collator_kwargs.query_dependent=true` (a plain override fails: job 171696, EXPERIMENTS.md:152) at finetune, and
`QD=1` at eval (`eval_mm_4b.sh`:51 → `--query_dependent`, files `_qd`, factor `query_dependent=1`). Training and eval
add the question the same way (both go through `MultimodalFineTuningCollator.example_chunks`, mm_collator.py:596-629).
| arm | recipe file (committed) | factors (what varies) | held constant | gate (metric ≥ X vs whom) | budget (GPU-h) |
|---|---|---|---|---|---|
| G0. shake-out | `scripts/qcomp/shakeout.sbatch` (to write) | `query_dependent` on / off on 20 document rows, 20 photo rows, 20 text eval rows | collator, PX 1003520, rate 8 | **feasibility gate**, ALONE, first | 0.6 |
| C. control (already trained) | `scripts/rebuild/ft.sbatch P 42 / 43` (run, never edited); its raised-cap evals are campaign longread's arm C (read here, never launched) | nothing; re-evaluated at the raised cap only | the recipe | the baseline of every gate | 0 (longread runs them) |
| Q. query-dependent finetune | `scripts/qcomp/ft_qd.sbatch <42\|43>` (to write: ft.sbatch's P path + the one append override, output `expQ/qcomp/ft_qd_s<seed>/`) | the question in the compressor input at finetune AND at eval | start `expQ/rebuild/P/model`, 28k rows, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, `connector_out_norm` .461, seed | gate 2 vs `ft_P_s<same seed>` | 11 + 3 per seed = 28 |
| X. cost | `scripts/qcomp/bench_qd.sbatch` (to write: wraps `scripts/bench_compress_cost.py` unchanged, `--data eval_data/mm_docqa_1500_1m --pixels 1003520 --rate 8`) | — | — | reported, decides nothing: the QUERY-TIME compression per question = pages per question × measured ms per page (with the question prefix), against 0 with a stored index, for documents, photos and text (the bench times one page; a plain with-vs-without run would hide that every page is recompressed per question — question review 2026-12-09) | 0.5 |
| Z. stage 2 with questions | — | — | — | **dropped by the owner 2026-12-10 17:24** (not the direction) | 0 |

Rules: every arm is a committed recipe file, never raw overrides on the launch line. `ft_qd.sbatch` keeps
`scripts/rebuild/config_check.py` (run, never edited) against `expQ/ft_mm_4b_184778/training_config.yaml` with the
allow-list `model_name_or_path,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,collator_kwargs.query_dependent,hf_training.seed`
and kills the run on any other difference — a comparison with a difference not listed here is not a result. A relaunch
repeats the original command exactly.
- Never `QD=1` with `CHUNK=1`: the collator asserts them incompatible (`pisco/collator.py`:1045-1047).
- Outputs under `expQ/qcomp/**` only; never write into a recorded dir. Eval files are named by `eval_mm_4b.sh`, e.g.
  `expQ/qcomp/ft_qd_s42/eval/mm_docqa_pisco_px1003520_qd_mnt<N>_mm_docqa_1500_1m.json`; the control's twin is the same
  name without `_qd` under `expQ/longread/ctl_P_s4{2,3}/eval/` (campaign longread's arm C, fixed names in its law), the
  uncompressed twin under `expQ/base_qwen35_4b/eval/`. **This campaign never launches a control or uncompressed eval on a
  house set (longread's arm C runs those; the mixed guard's controls are this campaign's own, below): while the file is missing and longread's cell is queued or running, `wake-when job:<its id>`; when longread has none
  queued, `expmon handoff add --to pisco:longread` naming the file.**
- Every intent note records the md5 of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`,
  `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py` and the git SHA; two cells pair only on the same
  md5s. Image answers move on homer-[005-009] — exclude them for evals. The md5s that count are the ones each SET
  loaded (an `eval_seq` cell prints them per set), not the launch-time ones.
  - Applied 2026-12-10 (verifier 17:43): longread's cells 195853 / 195854 / 195855 started 17:24; the compress_query
    edit (commit 251acd8, off by default) landed 17:28:24-17:29:05. Their documents set loaded arm Q's md5s (eval_mm_4b.sh
    3bc52a92, eval_mm_docqa.py dfe32aa0; mm_collator.py 12d80001 recorded 17:24, not printed by the cell) → it pairs.
    Their photos and text sets loaded 09ae66f9 / ef3c2b35 (/ 8ca0cd51) → they do NOT pair with arm Q. Gate 2 is read
    with `gate2_read.py --unpaired photos,text`: documents + known positive decide; photos / text are printed,
    labelled "not paired", and decide nothing; the verdict names the guards unread. No relaunch (owner direction).
    known_issues.md row 1 (added by the pisco chat with that commit, committed 089084c) says cells across this edit
    pair; the wake cannot relax this line, so the verdict takes the strict reading and the report shows both.

## Decision gates
House bars (campaign_rebuild/CAMPAIGN.md:75): a gain needs ≥ 3 pt with the 95% CI above 0; "no effect" needs the CI
inside ±3 pt. Noise band 1.2 pt (`CAMP_NOISE_PT`): below it nothing is a result.
- **Feasibility gate G0 — can query-dependent compression be compared at an equal slot budget on today's code?** ALONE,
  before any training, ≈ 0.6 GPU-h, `-p gpu-be`. On 20 rows of `data/mm_ft_docpages_20k_1m_teacher`, 20 of
  `data/mm_ft_natural_8k_teacher` and 20 text rows of `eval_data/text_mrqa_ood_1500`, built through
  `MultimodalFineTuningCollator.example_chunks` at PX 1,003,520, with `query_dependent` True and False:
  (a) plumbing: `assert_consistent_n_mems` passes and one `PISCO.compress` forward runs on a mixed batch, no crash;
  (b) **slot inflation** = (slots per page QD − slots per page control) / control, median per set. The question prefix
  `"Query: " + q + "\n Document: "` counts toward the `<MEM>` budget (`pisco/mm_utils.py`:199-203; text docs via
  `preprend_query_to_docs`, `pisco/collator.py`:790-796). **PASS = documents ≤ 5%** (expected ≈ +2%: ~17 prefix tokens
  / 8 on 107.7 slots). FAIL → the campaign STOPS before any training: BLOCKED.md "query-dependent compression cannot be
  compared at an equal slot budget on this code" with the measured numbers, NEXT `waiting-owner`. Photos and text
  inflation are measured and REPORTED, never a stop (text passages are short: expect ≈ +16%);
  (c) **placement**: for an image chunk every `<MEM>`'s compressor position id lies inside the image grid — the spread
  layout tiles image slots over the grid and ignores a text prefix (`pisco/model.py`:349-363), so on images no slot
  sits on the question; on text chunks the slots spread over the whole chunk, prefix included (`:364-374`): report the
  share of text slots whose segment centre falls in the prefix;
  (d) known-positive control for the instrument: the same measurement with the question repeated 20× must show
  inflation ≥ 20% on documents, else the counter registers nothing — fix it and re-run (a bug is not a finding).
- **Seed floor:** |ft_P_s42 − ft_P_s43| per set at the raised cap (at cap 32: documents 0.4, photos 0.5, text 0.2 pt,
  docs/stage2_rebuild.md:97-102). A gain inside the floor on that set is reported as inside the floor, never as a gain.
- **Gate 1 (plumbing, decides nothing):** `ft_qd.sbatch 42 20` — 20 steps = 1,280 rows: config check prints only the
  allowed differences, the log carries "You are using a query-dependent collator." (`pisco/collator.py`:787), no NaN,
  loss at or below the control smoke on the same seed (known_issues.md row on flat smoke losses), slots per page as G0
  measured them.
- **Gate 2 (the decision; n 1,500 paired questions per set, seeds 42 AND 43, both planned from the start — one seed is
  not a conclusion, rebuild's s42 pass did not replicate at s43):** QD-ft − ft_P at the same seed, at the raised cap.
  **PASS = documents ≥ +3 pt with the CI above 0 and above the seed floor at BOTH seeds**, and neither photos nor text
  loses ≥ 3 pt with the CI below 0. Known-positive control the gate must recover: the uncompressed decoder on the same
  questions beats the control by ≥ +10 pt on documents (recorded +16 pt at cap 32, .809 vs .649) — if it does not, the
  judge / pairing registers nothing and this gate decides nothing.
  - Arm Q's documents set is also read with `QD=0` at both seeds (≈ 1 GPU-h): a gain that holds without the question
    comes from the training, not from question-specific slots, and keeps the index; QD=1 ≈ QD=0 says the compressor did
    not learn to use the question. Both reads go beside the cost line (question review 2026-12-09).
  - Mixed guard (owner rule: text, image and mixed): `eval_data/slotcheck_docqa_imgtext_500` (the same 500 house
    questions, each page as its image then its transcription, 8 documents, `TOPK=8`), arm Q vs control at both seeds,
    read like the photo / text guards. `QD=1` refuses `CHUNK=1`, so every cell of this set (both sides) runs without
    CHUNK and with a `CML` above the longest transcription (measure it first; say so in the intent note). Its control
    cells are this campaign's own (`expQ/qcomp/ctl_P_s4{2,3}/model` symlinks): longread does not run this set (≈ 3 GPU-h).
  - The text guard is read TWICE for arm Q, `QD=1` and `QD=0`: the finetune set holds no text document rows
    (`scripts/rebuild/ft.sbatch`:29), so text with the prefix is out of the finetune's distribution.
  - Guard confound: print the slot inflation of G0 beside each guard. A guard GAIN on a set whose slot budget grew by
    more than 5% is never a result (more slots alone); a guard LOSS always counts against the arm. "Budget grew" =
    total `<MEM>`s of the QD eval file / total of its control twin − 1 on that set's own 1,500 rows (per-row slot
    counts of the two eval files), not G0's 20-row median (tightened 2026-12-10: G0 195754 gave photos median +5.3% /
    total +6.4% and text median +4.6% / mean +9.2% on 20 rows — the two readings straddle the 5% line).
  - Per-source rows (infovqa / mpdocvqa / slidevqa), the share of answers at the cap (bar 5%) and the compression-rate
    column go in the table with every read.
- **Promising, then ONE repeat (owner 12 Nov).** A documents gain with McNemar p < .05, positive at both seeds, no
  guard losing beyond its floor, but under the 3-pt bar is PROMISING, never a fail. No untouched document set exists
  here, so the repeat is ONE owner question with two options and their cost: (A) read arm Q on a long-document set
  campaign longread builds (read-only, never duplicating its cells), (B) stop at "consistent with". Never a second repeat.
- A NEW metric (one the wake designs itself) closes nothing until its row here states its n (cells or pairs) and
  a known-positive control it recovers. Next to any threshold count, report the paired per-item test —
  navmem's count showed nothing where a paired sign test found the one real effect (98 closer / 59 farther, p=0.002; control p=0.22).
- Headline claims in STATE.md and the ledger are prefixed `provisional:` until the next critic pass, or until the
  next wake re-derives them from `expmon grid`.
- **Health per arm** (a number that looks like a result can be a bug): finetune = 437 / 437 steps = 28,000 rows
  (1 epoch), no NaN, last-10 loss beside P-ft's .392 (s42) / .400 (s43); eval = 1,500 rows, a `judge` on every row,
  `judge_unparseable` 0, 0 `exceeds` in the eval LOG (never grep the result json, known_issues.md), the file's
  `query_dependent` flag as launched. A cell failing health is `closed "health"` and relaunched once.
- **Diagnose on the whole set before choosing a fix (owner 12 Nov).** A fix target is a CAUSE shared by many items,
  not one failing item and not one check. Before a fix arm opens: (1) the set is sound: its size is stated against
  the effect it must show, every setting varies, each check both passes and fails, a fresh set is held back; (2) the
  failing items are grouped by shared condition across checks, and causes are ranked by items repaired, each lead
  confirmed on the fresh set; (3) the fix is judged on the large set, paired, with the compared count stated: nothing
  else worse, no item lost. A check that fails on (almost) every item, or on the accepted references, is a fault of
  the check: source its limit before any fix.
- **On acceptance:** nothing is switched on by the wake. Default-on is refused because the judge is not proper here:
  frozen for the wake by prose only (`scripts/judge_mm_docqa.py`, `scripts/judge_prompts.py` in the "never" list, no
  tool enforces it) · controls partial (`scripts/judge_study.py` / `judge_agreement.py` exist; no tool refuses a no-op
  or accepts a planted gain) · no second program tests it on planted cases · paired on every item yes
  (`scripts/paired_judge.py`), but all three sets have been used by past campaigns — none is untouched · no automatic
  revert on a worse yardstick. So: **opt-in**, and the owner has already declined it (Mission, 2026-12-10 17:24): a
  passing arm is reported in `docs/query_compression.md` and the report as the gap question-free slots leave, with the
  cost line next to it; no hand-off, no owner question.

## Budget and caps
- GPU-hours, round 1 (committed): **45**. Built from measured costs: G0 0.6 · QD smoke 0.6 · two finetunes 22 (10:48 h
  and 10:59 h measured, jobs 194989 / 195192) · arm Q evals 4 per seed ≈ 6 (cap 32: documents 28 min, photos 19, text
  17 — ×2 at the raised cap, estimated) · control evals at the raised cap ≈ 5 (0 if longread ran them) · uncompressed
  decoder at the raised cap ≈ 3 (0 if longread ran it) · cost cell 0.5 · ≈ 7 slack. Arm Z is dropped (owner 2026-12-10).
  Cells ≤ 40, wakes ≈ 30 (`CAMP_MAX_CELLS` is 0 = not stated in campaign.conf). Over either: BLOCKED.md.
- **Owner checkpoint:** passed 2026-12-10 17:24 — arm Z dropped, the campaign closes after the gate-2 read (Mission).
- Set by the owner in campaign.conf before arming —
  `CAMP_PATCH_LINES=40` (at 0 the wake may not write the three launchers this law needs),
  `CAMP_MAX_SUBMIT_PER_WAKE=3` (evals come in threes), `CAMP_COMMIT_PATHS='scripts/qcomp docs/query_compression.md'`,
  `CAMP_MAX_CELLS=40`. The values are rebuild's (campaign_rebuild/campaign.conf:15-17, 24, 34).
- at most CAMP_MAX_TRAIN (2) trainings in flight; at most CAMP_MAX_SUBMIT_PER_WAKE new submissions per wake. Prefer
  `--dependency afterok:<jid>` chains and `wake-when job:<ids>` over timers (wakes are the scarce resource).
- Trainings: 1 A100, `-p gpu`, `--requeue`, after `gpucap land a100 1`; `--time` from the smoke's s/step × steps × 1.25.
  Inference and CPU cells: `-p gpu-be --exclude=homer-[005-009]`, `--time` = measured wall × 3, CPU `--gres=gpu:0`,
  `--mem` from the LARGEST measured MaxRSS × 1.5 (text evals 15G, known_issues.md).
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL.
- **Live sibling `longread`** (drafted the same day, same repo; `campaign_longread/CAMPAIGN.md` + `campaign.conf`):
  same A100 gres, same partitions `gpu gpu-be`, `CAMP_MAX_TRAIN=2`, same Claude login, and the SAME start checkpoint
  `expQ/rebuild/P/model` with the same controls `expQ/rebuild/ft_P_s4{2,3}`; it raises the answer cap to 512 (1,024 on
  a set still capping ≥ 5% of answers) and trains a long-input finetune. It writes `scripts/longread/**`,
  `expQ/longread/**`, `data/longread_*`, `docs/longread.md`, `campaign_longread/**` and runs `scripts/longdoc/**`
  read-only. **This campaign keeps off all of those**, never touches its jobs or outputs, never writes in
  `campaign_longread/`; it READS longread's arm-C control files (`expQ/longread/ctl_P_s4{2,3}/eval/`) and never
  launches a twin (rule under the arms table).
  Together both campaigns stay inside the owner's 8-GPU `gpu` cap: at most 2 trainings here. Campaigns `rebuild`,
  `slotcheck`, `freeze`, `probes`, `qafreeze`, `spread`, `longchunk`, `longdoc` are stood down or closed: read their
  files, write nothing there.

## Deliverable — how results reach the owner
`docs/query_compression.md` (to write), rewritten (never appended) whenever a gate decides: ONE table per gate, every
column naming its metric and direction — arm | model (job) | set | n pairs | QD judge accuracy ↑ | control judge
accuracy ↑ | difference (95% CI, McNemar QD-only / control-only, p) | seed floor | uncompressed judge accuracy ↑ on the
same questions | compression rate (8 tokens per slot; slots per page, QD vs control, inflation %) | compression time
per question ↑ (ms, from arm X) and index reusable (yes / no) | health | verdict — and under each table ONE line on what
it means for query-dependent compression. One `expmon note` with the headline number per decided gate; intermediate
checkpoints previewed when a finetune passes step 100. Default page `expmon display --exp qcomp`.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a campaign job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, a wall-time misestimate) | relaunch the same recipe, `--time` re-derived | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing jobs at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| collapse: grad→0 ∧ l0→0, or loss pinned at ln(#candidates) for 2 probes, or NaN | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a run older than 1 h | `expmon occupancy`; if the recipe is the cause: kill, `expmon optimize` (profile rung), relaunch the best-fit | 1 optimize sweep per arm |
| a grid cell of a listed arm is missing | `expmon sweep --exp qcomp --dry-run …`, then the real sweep | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h for Resources with an oversized request | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| a job PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| the expmon daemon is gone | `expmon daemon` | — |
| a probe/eval straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
| a gate needs a launcher, wrapper or readout script | write it under `scripts/qcomp/` (freely patchable); smoke it with a `--limit` / 20-step run before the full cell | never a shared file (hard rule 8) |
| the raised-cap control or uncompressed file this campaign needs is queued or running under campaign longread | do NOT launch a twin: `wake-when job:<its id>` and reuse the file | never touch that job |
| an inference cell PENDING > 6 h on `gpu-be` for Priority | `scontrol update JobId=… Partition=gpu,gpu-be` after `gpucap land a100 1` | trainings + this ≤ 8 GPUs on `gpu` |
Anything else: BLOCKED.md and stop.

## Patchable
CAMP_PATCH_LINES in campaign.conf is what is enforced and it wins over this section.
- **freely patchable:** `scripts/qcomp/**`, `expQ/qcomp/**`, `campaign_qcomp/**` (never campaign.conf),
  `docs/query_compression.md`, new sets `eval_data/qcomp_*` and `data/qcomp_*`.
- **patchable IF an invariant holds** (its output pasted in STATE.md that wake): `scripts/qcomp/ft_qd.sbatch` —
  header, paths, env plumbing, logging. Invariant: `bash -n` passes AND `scripts/rebuild/config_check.py` against
  `expQ/ft_mm_4b_184778/training_config.yaml` lists only the allow-list keys above. A launcher a running or finished
  cell used is frozen for THAT cell.
- **never:** `pisco/**`, `test_*.py`, `ft_mm_4b.sh`, `pt_mm_4b.sh`, `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`,
  `scripts/judge_*.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/bench_compress_cost.py`,
  `scripts/rebuild/**`, `scripts/longdoc/**`, `scripts/longread/**` (run them, never edit), existing `eval_data/` sets,
  `data/**` other than `data/qcomp_*`, recorded models and results (`expQ/**` other than `expQ/qcomp/`), everything of
  the live sibling, and `EXPERIMENTS.md` except through `expmon note`. A needed change in a "never" path is a hand-off
  to the pisco chats (`expmon handoff add --to pisco`), never an edit here.
The WRITE BOUNDARY is `CAMP_WRITE_ROOTS` in campaign.conf, enforced by the wake hook, which also refuses `~/.claude`,
campaign.conf, the tick's state dir and sibling campaign dirs whatever this section says.

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted.
**Prediction, written before any cell, kept and marked if wrong:** arm Q ties the control on documents within ±2 pt
(the only prior read was −2.0 pt, EXPERIMENTS.md:187-189; KVzip and CMC argue for generic slots,
docs/literature_scan_2026-11.md:33, 284-285), gains more on text than on documents, and G0 measures the slot inflation
near +2% documents / +4% photos / +16% text. **Marked 2026-12-10 (G0 195754, 20 rows per set, median per page):**
documents +1.7% (right), photos +5.3% (close), text +4.6% (WRONG: the text eval rows hold one passage of 4-110
slots, not short ones; total +3.7%).

## Hard rules
1. Submissions only via `expmon launch --exp qcomp` / `expmon sweep --exp qcomp`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND a replicate.
5. Report epochs / rows seen, never bare step counts (steps are incomparable across effective batch).
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Settled by campaign 'rebuild' (hold constant what won, do not retry what closed): P-ft s42, FINAL (owner checkpoint (4), option A, 2026-12-04 16:38): gate-2 pass at seed 42 (documents +3.3 pt [+1.2, +5.3] p .003, 194990); its seed-43 repeat 195192 under the bar (+2.1 pt [+0.1, +4.2] p .049, 195194); arm P = consistent with a gain of about 2-3 pt, not confirmed at the bar; candidate hand-off to the pisco chats — job 194989, best; arm P (fp32 trainable weights, stage 2), FINAL by owner checkpoint (4), REQUEST 2026-12-04 16:38 'yes' to option A: consistent with a gain of about 2-3 pt on documents and photos, not confirmed at the bar. Documents P-ft - K-ft +3.3 pt [+1.2, +5.3] p .003 at s42 (194990, pass) and +2.1 pt [+0.1, +4.2] p .049 at s43 (195194, under the +3 bar); photos +2.2 / +2.7 (but vs the recorded finetune R only +0.7 / -0.6: K-ft's own photo drop of -1.5 / -3.3 makes most of it); text -0.5 / +0.5; n 1,500 paired each; gate 1 held-out dense recall +8.6 pt [+4.9, +12.7] (n 100, 194826). Not adopted by the campaign; handed to the pisco chats as a candidate for the next stage-2 recipe, flagged under the bar at the repeat — job 194580, best; health OK: K-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 17:24 homer-010; .714 vs R s43 .724 (expQ/freeze/ref_s43): -1.0 pt [-2.7, +0.7] p .27 — job 195299, closed; health OK: K-ft s43 photos, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 19:09 homer-010; .652 vs R s43 .685: -3.3 pt [-5.1, -1.4] p .001 (s43 finetune floor 3.3 pt; s42 was -1.5) — job 195298, closed; health OK: P-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 16:35 homer-012; .719 vs K-ft s43 .714: +0.5 pt [-1.3, +2.2] p .65 (guard held) — job 195297, closed; health OK: P-ft s43 photos, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 18:48 homer-012; .679 vs K-ft s43 .652: +2.7 pt [+0.9, +4.4] p .003 (guard held) — job 195296, closed
8. No shared file is edited here (the "never" list): they are RUN; cells pair on their md5s.
9. The only trainings are arm Q's two finetunes under `expQ/qcomp/`. Any other training, or a second change inside an
   arm, is a proposal to the owner, never an arm here (one variable per round, owner 2026-10-30).
10. NO route-then-expand, no raw page or raw tile in the decoder prompt, no picked-page trick — as an arm or as a
    proposal (owner, 2026-11-18). Raw-page scores may be quoted as a ceiling only.
11. Never run python, pixi, a dataset load or a model load on the login node: every script goes through
    `expmon launch` (CPU cells on `gpu-be --gres=gpu:0`). Stdlib python on small JSON (`paired_judge.py`) is fine.
12. Dead ends — do not retry: the 2026-10-13 query-dependent reads themselves (job 171736 at lr 1e-4, job 172297 at
    teacher labels + lr 2e-5: judge .468 vs .488 on 500 questions, one seed, old judge, old stage 2, question at
    finetune only — EXPERIMENTS.md:187-189; this campaign re-asks the question on today's model, 1,500 questions × 3
    sets × 2 seeds, rubric judge, raised cap, which is why `docs/review_2026-11-18.md`:51 calls it "never validly
    tested"); compression rate 16 or 32, the `<MEM>` mixer, a linear or moving connector, a density-adaptive rate, a
    bidirectional compressor on Qwen3.5, PPE, per-head scales, archq3b slot order, untrained slot dropping
    (campaign_spread/CAMPAIGN.md:287-298); evidence-then-answer labels, gold-only pages as a fix, route-then-densify at
    rate 4, OCR words for photo text, passage order (campaign_probes/CAMPAIGN.md:39-45); a decoder-only QA finetune on
    a compressor that never saw QA (campaign_freeze); long-chunk stage 1 at 1,024 / 2,048 tokens (campaign_longdoc);
    more finetune data, ViT LoRA, KL at finetune, RAFT, a rate changed at inference only, 4× more slots (rate 2:
    .466 vs .488, EXPERIMENTS.md:190, 194); cleaned finetune labels (campaign_rebuild arm L). Never judge with EM / F1
    alone: the judge accuracy decides.
13. Never touch the live sibling `longread` (its jobs, dirs, outputs) and never the expmon daemon except through
    `expmon daemon`.

## Wake checklist (expmon grid tooling)
1. `expmon grid qcomp` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon sweep --exp qcomp --stage <S> --parent <jid> --dry-run <launcher> 'V=a,b'`, then for real.
4. `expmon probe <jid> --step <rows seen> <metric>=<val>` for in-flight arms.
5. Rewrite STATE.md and `docs/query_compression.md`; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails herve.dejean@naverlabs.com and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO qcomp: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
