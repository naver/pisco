# CAMPAIGN longread — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-09 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-03-09** (launches allowed through that day 23:59) · owner herve.dejean@naverlabs.com · wakes run `claude-opus-5-5`

## Mission
Successor of campaign 'longdoc' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_longdoc/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm.
**Question (owner 2026-12-09, QUESTION.md, "both as recommended"), two parts, in this order:**
(1) **Answer cap.** The shared eval cuts every answer at 32 tokens, which cuts the uncompressed decoder's sentences (LongDocURL judge .340 at cap 32 → .717 at cap 256, jobs 191634 → 191669). Re-measure the yardstick at cap 512 for the uncompressed decoder and for the models this campaign compares, on the house sets and on the long-document sets it gates on, before any training arm is judged. Old cap-32 numbers stay as recorded; nothing is overwritten.
(2) **Long-input finetune.** Compressed models lose 6.5 / 5.3 pt more at 40 pages than at 10 (`docs/longdoc_diagnosis.md:222`); today's finetune never shows the decoder more than 488 `<MEM>` slots (`:284`) while 40 pages need ~4,795 (`:294`). Teach the decoder to read long inputs: finetune with document rows of 10-40 pages (1,000-5,000 slots), one variable, everything else held.
**The number that decides it:** Δ_drop = (arm p40 − arm p10) − (control p40 − control p10), paired per question, n = 1,407 pairs per seed, computed by `scripts/longdoc/length_effect.py` (exists; run, never edit).
**Regime of every number:** judge accuracy in [0, 1], pt = .01, Qwen3-8B rubric judge (`scripts/judge_mm_docqa.py`), greedy, **answer cap 512** (`MNT=512`), paired per `query_id` by `scripts/paired_judge.py` (bootstrap 95% CI + exact McNemar/sign test). Compression everywhere: 8 tokens per slot, ≈ 120 slots per page. Long-document sets (built by longdoc, reused as they are, never rebuilt): `eval_data/longdoc_pages_1500_{p10,p40}`, 1,407 Q each; repeat set `eval_data/longdoc_mixed_1500_{m10,m40}`. House guards, 1,500 Q each: documents `eval_data/mm_docqa_1500_1m`, photos `eval_data/mm_naturalqa_1500`, text `eval_data/text_mrqa_ood_1500` (`CML=4096`), PX=1003520.
**Models.** Start checkpoint, held fixed: the fp32 stage 2 of campaign rebuild `expQ/rebuild/P/model` (hand-off 227024; consistent with +2-3 pt on documents, not confirmed). Control = its ordinary finetunes, which exist: `expQ/rebuild/ft_P_s42/model`, `expQ/rebuild/ft_P_s43/model` (launcher `scripts/rebuild/ft.sbatch`, 28,000 rows, bs 1 × accum 64, lr 2e-5). Uncompressed = `base` mode on the same rows.
**Headline score:** judge accuracy on 40 consecutive pages of one PDF, `eval_data/longdoc_pages_1500_p40`, n 1,407, cap 512 — now **.429 (seed 42) / .422 (seed 43)** for the reference finetunes R against **.659** uncompressed on the same questions (`docs/longdoc_diagnosis.md:222`); the control P-ft's own value is what arm C measures. Target (the owner's gate, QUESTION.md:19-21): the 40-page minus 10-page drop shrinks by **≥ 3 pt at both seeds** against its own control, with no loss ≥ 1 pt on the house documents set (P-ft .649 / .645 at cap 32, `campaign_rebuild/STATE.md:16,18`) and the photo / text guards held.
Owner rules that bind (QUESTION.md:28-31): one variable per round; judge-scored paired gates; every capability read on text, image and mixed documents; probe before training; **no route-then-expand / raw-page expansion proposals**; never compute on the login node. Query-dependent compression is **not in scope**.
If it replicates or extends a paper, `papers/<slug>.md` (`expmon paper`, skill `paper`) is the source of every number
quoted here — cite the card, not the PDF.

## Arms — what varies, what is held constant
| arm | recipe file (committed) | factors (what varies) | held constant | gate (metric ≥ X vs whom) | budget (GPU-h) |
|---|---|---|---|---|---|
| **C. yardstick at cap 512** (first; the owner ordered it before any training arm) | `scripts/longdoc/eval_seq.sbatch` → `eval_mnt.sbatch` → `eval_mm_4b.sh` with `MNT=512` (all exist; run, never edit) | the answer cap only, 32 → 512 | model, set, rows, PX, TOPK, CML, DML, judge — copied cell by cell with `expmon lineage <jid>`, never retyped | health only (below); decides no arm | 15 |
| **F. feasibility gate** (ALONE, before any training cell) | `scripts/longread/build_long_rows.py` + `scripts/longread/audit_long_rows.sbatch` (to write; CPU, `-p gpu-be --gres=gpu:0`), then `scripts/longread/ft_long.sbatch 42 20` (to write) | the long-row build; a 20-step smoke with the longest rows first | the finetune recipe | feasibility gate below; failing it STOPS the campaign | 2 |
| **T. long-input finetune**, seed 42 then 43 | `scripts/longread/ft_long.sbatch 42` / `… 43` (to write: `scripts/rebuild/ft.sbatch` with this data and its own allow-list) | document rows of 10-40 pages (1,000-5,000 slots) instead of 4 pages (≤ 488 slots). Exactly three resolved-config differences, allow-listed in `scripts/rebuild/config_check.py`: `data.training_dataset`, `collator_kwargs.topk_docs`, `collator_kwargs.decoder_max_length` (the collator truncates the decoder prompt at 1,024 and would drop `<MEM>`s, `pisco/mm_collator.py:662-678`) | start `expQ/rebuild/P/model`; 28,000 rows = 437 steps = 1 epoch, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, `connector_out_norm` .461, seed; the same questions, teacher labels and row order; the judge | Δ_drop ≥ +3 pt at both seeds vs `ft_P_s42` / `ft_P_s43`, guards held | 51 |
| (repeat, ONLY if PROMISING; owner question) | `eval_seq.sbatch` on `eval_data/longdoc_mixed_1500_{m10,m40}` | the set (mixed documents, nobody tuned on) | everything else | one read at the same bar, never a second repeat | 18 |
| (reported row, decides nothing) | `eval_mm_4b.sh` at `MNT=512` on a set the wake builds | arm T s42 and its control s42 on 300 held-out long rows built exactly like the training long rows (distractors from other documents, shuffled), from rows in NEITHER finetune; if no such rows exist, say so and skip | everything else | none: tells "did not learn long rows" from "learned them, did not carry over to same-PDF pages" when the gate misses (question review 2026-12-09) | from the slack |
| (reported rows, decide nothing) | `eval_seq.sbatch` at `MNT=512` | arm T s42 and its control s42 on the long text set `eval_data/longdoc_text_1500` (4k-32k tokens) after the gate is read; and on `longdoc_mixed_1500_{m10,m40}` when that set was not needed as the repeat (it stays unread until then, so the repeat stays fresh) | everything else | none: rows beside the gate, so long-input reading is shown on text, image and mixed (owner rule; question review 2026-12-09) | from the slack; if the slack is spent, one BLOCKED.md line instead |
The long rows are built from `data/mm_ft_docpages_20k_1m_teacher` itself — distractor pages drawn from OTHER rows of the same source are added to a subset of its rows, query / label / gold page unchanged, and the page order of every long row is then shuffled so the gold page sits at a uniform depth over the whole row (the 40-page test sets put the evidence at a random depth, `page_windows` in `scripts/longdoc/longdoc_build.py`; appending after the original 4 pages would let the decoder learn to ignore everything past ~480 slots — question review 2026-12-09); starting point 3,000 of the 20,000 document rows, 1,000 each at 10 / 20 / 40 pages, the other 25,000 rows untouched — and written cut to their first 4 documents, exactly as the control's finetune saw them (`topk_docs` 4), because raising `collator_kwargs.topk_docs` for the long rows would otherwise also un-cut the 4,745 document rows that hold 5 documents (1,910 of them get back a second answer page, `docs/slot_checks.md`): a second, unlisted change (question review 2026-12-09). The subset size is the ONE number arm F may change before the full run (to keep the projected wall ≤ 18 h); its value and the slot histogram go in this table before seed 42 launches. **Chosen (arm F, 2026-12-10): the starting 3,000 kept** (`data/longread_docpages_v1`, 15% of the 20,000 document rows, 10.7% of the 28,000 rows): `<MEM>` slots per long row p50 2,395, max 4,843; by size 1,198 / 2,396 / 4,791 at 10 / 20 / 40 pages; gold-page depth 9.6-10.8% per tenth (audit 195788); projected wall 15.8 h ≤ 18 h (130.5 s/step from step 10 to 20, smoke 195790).
No new evaluation set is built (longdoc RETRO.md:134: count usable questions from the source metadata first; MMLongBench-Doc already failed that count, 282 < 300).

Rules: every arm is a committed recipe file, never raw overrides on the launch line. Before launching two arms
that will be compared, diff their resolved configs and list EVERY difference in this table — a comparison with
an unlisted difference is not a result (splare lost both headline claims this way). A relaunch repeats the
original command exactly (a flag left at its default is not a factor, but a changed default is a confound).
- Outputs: `expQ/longread/<run>/`, eval cells on symlinked model dirs `expQ/longread/<cell>/model`. Never write into a recorded dir, `eval_data/longdoc_*` or another campaign's dir.
- The control's arm-C cells have FIXED names, because campaign qcomp reads their files and never runs them: `expQ/longread/ctl_P_s42/model` and `expQ/longread/ctl_P_s43/model` (symlinks to `expQ/rebuild/ft_P_s4{2,3}/model`), house sets at `MNT=512`, `PX=1003520`, `TOPK=4`, text `CML=4096`; the uncompressed decoder's files land where `base` mode puts them (`expQ/base_qwen35_4b/eval/`). Run the house cells of arm C before its long-document cells.
- Every intent note records the md5 of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py` and the git SHA. Two cells pair only on the same md5s; image answers move on homer-[005-009] (exclude them for evals).
- `eval_mm_4b.sh` took the cap as env `MNT` on 2026-12-09 (default 32 byte-identical). A recorded file is paired only after the re-run check in arm C's health passes; otherwise its uncompressed twin is re-run first.

## Decision gates
Noise band 1.2 pt on the fast metric: below it
nothing is a result; a tie triggers a seed replicate; above it once still needs a replicate to be "adopted".
Mid-run gate: compare each probe with the incumbent's curve at the same epoch — "on track to tie" is a reason to
redirect, not to finish.
- **Feasibility gate (first GPU job of the training half, ALONE; ≈ 2 GPU-h).** F1 (CPU, 0 GPU-h) on 200 built long rows through the real collator: `assert_consistent_n_mems` passes 200/200, `<MEM>` slots per row p50 ≥ 1,000 and max ≥ 4,000, no decoder prompt over `decoder_max_length` (200/200), on 200 untouched rows the `<MEM>` count equal to the control collator's (`topk_docs` 4) row for row (200/200), a histogram of the gold page's position (as a share of the row's pages, 10 bins) with every bin holding 5-15% of the 200 rows, and the build's measured bytes per row × planned rows still leaves CAMP_DISK_FLOOR_GB (200 GB) free. F2 (GPU, 20 steps, the 40-page rows first): no OOM on one 80 GB A100, loss finite, no NaN, and s/step measured from step 10 to step 20 projects a full 437-step run at **≤ 18 h** wall. FAIL at every mix down to 10-page rows → the campaign **STOPS**, finding: "a PISCO finetune cannot show the decoder 1,000+ slot rows inside one A100-day at 1,003,520 px"; BLOCKED.md with the numbers, NEXT `waiting-owner`. A bug in the new launcher is not a finding: fix it and re-run.
- **Arm C health (blocking, before any arm-T number is read).** Every cell: all rows judged, 0 unparseable, `<MEM>`s used = the audit's recorded prediction (p10 1,689,350 / p40 6,757,206, `docs/longdoc_diagnosis.md:233`), one attempt, md5s recorded, **and under 5% of answers at the cap** (longdoc's bar). A set whose uncompressed file still caps on ≥ 5% of answers at 512 moves to `MNT=1024` for every cell of that set before any training arm is judged (longdoc CAMPAIGN.md:94-95). Re-run check: `base` on `longdoc_pages_1500_p10` at `MNT=512` must reproduce the recorded file 192287 on ≥ 99.5% of answers (the 194768 check), else the uncompressed long-document cells are re-run (+4.4 GPU-h, inside the budget).
- **Gate for arm T (n = 1,407 pairs per seed, paired per question).** Δ_drop ≥ +3 pt with the 95% CI above 0 **at both seeds**, AND no guard set loses ≥ 1 pt — read as "no guard set loses ≥ 1 pt with its 95% CI wholly below 0", since 1 pt sits under the 1.2-pt noise band — on house documents, photos and text, all at cap 512 against the same control. Report beside it: each model's absolute p10 / p40 judge accuracy, the uncompressed decoder on the same questions, and the compression-rate column (8 tokens per slot, ~120 slots per page).
  - **Expected width, written before the cells (longdoc RETRO.md:131-133):** a difference of differences at n 1,407 had a CI half-width of ±2.5 pt in arm U (+2.8 [+0.4, +5.3]; +3.3 [+0.8, +6.0]). The 3-pt bar is therefore at the edge of what this design resolves: a miss by less than 1 pt is PROMISING, never a fail.
  - **Known-positive control for Δ_drop (a NEW metric):** the same script on arm U's four recorded files per seed must recover D = +2.8 (s42) / +3.3 (s43) within ±0.1 pt (`expQ/longdoc/length/U_D_pages_s4{2,3}_judge.json`), and give exactly 0 for a file paired with itself. CPU, run before the first arm-T read.
  - Seed 43 is launched only if seed 42's Δ_drop ≥ +1.2 pt (the noise band); at or below 0 at seed 42 the arm closes on one seed (the gate needs both), saving ~25 GPU-h.
- **Health per arm T cell:** 437 / 437 steps = 28,000 rows = 1 epoch, no NaN, last-10 loss beside the control's (P-ft .392 s42 / .400 s43, `campaign_rebuild/STATE.md:56-57`), config check 0 unexpected differences, and the trained slot histogram (share of document rows ≥ 1,000 slots, max slots). A cell failing health is `closed "health"` and relaunched once.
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
  never a second repeat. Here the repeat is mixed documents `longdoc_mixed_1500_{m10,m40}` (18 GPU-h, ONE owner question).
- **On acceptance:** nothing is switched on by the wake; this campaign delivers trained models and findings. Default-on is refused because the judge is not proper on two of the five parts: (1) frozen for the wake — yes (`scripts/judge_mm_docqa.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/longdoc/**` are "never" below, and CAMP_PATCH_LINES enforces it); (2) controls pass — yes (self-pair 0, and arm U's recorded D recovered within ±0.1 pt); (3) a second program on planted cases — **missing** for Δ_drop (the judge itself has one, `scripts/rebuild/l_labels.sbatch`, planted 50 right / 50 swapped wrong, job 194777); (4) paired on data nobody tuned on — yes for the long-document and mixed sets, no for the house sets; (5) a worse yardstick reverts by tool — **missing** (no tool un-adopts a trained recipe). So: **opt-in**, and the winner reaches the pisco chats as a candidate finetune recipe (as arm P did, hand-off 227024) and the owner as ONE question.

## Dead ends — do not retry (each with its source)
- Positions past the trained range are not the cause: −0.6 / −0.1 pt (campaign_longdoc/RETRO.md:116). No arm on positions or `mem_position_stride`.
- Long-chunk stage 1 (1,024-token chunks): closed, page slots hold 8.0 pt fewer words (RETRO.md:117).
- Route-then-expand / raw-page or raw-tile expansion: owner rule, no proposals (QUESTION.md:30).
- MMLongBench-Doc as a repeat set: 282 usable questions < the 300 floor, build stopped by design (REPORT.md:8, job 194603).
- Stage-2 changes larger transcription share (S), random-window targets (W), cleaned finetune labels (L): all closed with no pass (campaign_rebuild/RETRO.md:95-99). This campaign changes the finetune, not stage 2.
- Any deciding comparison against the uncompressed decoder at the 32-token cap (`docs/longdoc_diagnosis.md:26`).

## Budget and caps
- GPU-hours for the whole campaign: **90** — arm C 15 (house cells 3 × 1.1 h from jobs 194990 / 194991 / 195047 = 28:37 / 19:14 / 17:18; long cells 4 × 4.4 h from p10 1:11 + p40 3:13, jobs 193607 / 193608; re-run check 1.2) · arm F 2 · arm T 2 finetunes ≤ 20 each (control 437 steps at 113.9 s/step ≈ 13.8 h; long rows ≤ 18 h by the gate) + 11 of evals = 51 · slack 22. The mixed repeat (18) is OUTSIDE the 90 and is ONE owner question. Cells: ≤ 30. Over either: BLOCKED.md.
- **Owner checkpoint:** before the first full long-input finetune (arm T ≈ 40 of the 90 GPU-h, and the one step that cannot be undone cheaply) — the wake writes BLOCKED.md with arm C's yardstick table and arm F's numbers (s/step, slots per row, the chosen long-row mix), NEXT `waiting-owner`, and continues only on a REQUEST. Once seed 42 is released, **seed 43 and every arm-T eval are pre-authorised inside the 90** (campaign_rebuild/RETRO.md:112-113: checkpoints cost that campaign 57% of its window).
- **Stop rule:** the campaign closes when the feasibility gate fails, or when arm T's gate is read at both seeds (or at seed 42 by the noise-band rule) and the owner has answered the end checkpoint. Expect close by 2027-01-15; the window to 2027-03-09 is the outer bound, not the plan.
- Set by the owner in campaign.conf before arming (the wake may not edit it, hard rule 3): `CAMP_PATCH_LINES=40` (at 0 the wake cannot write the three `scripts/longread/` files this campaign needs), `CAMP_COMMIT_PATHS='scripts/longread docs/longread.md'`, `CAMP_MAX_SUBMIT_PER_WAKE=3`, `CAMP_MAX_CELLS=30`. `CAMP_MAX_TRAIN=2` is right as it is.
- Trainings: 1 A100, `-p gpu` (the owner's shared 8-GPU cap), `--requeue`, after `gpucap land a100 1`; `--time` = the smoke's s/step × 437 × 1.25; `--mem` from the smoke's MaxRSS × 1.5 (the whole arrow loads into RAM). Evals and CPU cells: `-p gpu-be --exclude=homer-[005-009]`, `--time` = measured cell wall × 3, CPU jobs `--gres=gpu:0`.
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL.
- **Live sibling `qcomp`** (drafted the same day, same repo; `campaign_qcomp/CAMPAIGN.md`): query-dependent compression, same start checkpoint `expQ/rebuild/P/model`, same controls, same A100 gres and partitions `gpu gpu-be`, at most 2 trainings, same Claude login. It writes only `scripts/qcomp/**`, `expQ/qcomp/**`, `data/qcomp_*`, `eval_data/qcomp_*`, `docs/query_compression.md`, `campaign_qcomp/**`; this campaign never touches its jobs, outputs or dir. It reads the arm-C control files named above and never launches them, so arm C's house cells are this campaign's to run once. Together both stay inside the owner's 8-GPU `gpu` cap (≤ 2 trainings each). `longdoc`, `rebuild`, `slotcheck`, `freeze`, `qafreeze`, `probes`, `spread`, `longchunk` are stood down or closed (each has a STAND-DOWN file): read their files and reuse their launchers, write nothing in their dirs. This campaign uses `-p gpu` (≤ 2 A100 at once) and `-p gpu-be` for inference, the engine tree `/beegfs/scratch/user/hdejean/pisco` on branch `arc`, no worktree, and writes only `scripts/longread/**`, `expQ/longread/**`, `data/longread_*`, `docs/longread.md`, `campaign_longread/**`.

## Deliverable — how results reach the owner
`docs/longread.md` (to write), rewritten (never appended) whenever a gate decides. Two tables, every column naming its
metric and direction: (1) **the yardstick at cap 512** — model | set | n | judge accuracy ↑ | same number at cap 32 ↑ |
share of answers at the cap ↓ | uncompressed on the same questions ↑ | compression rate (8 tokens per slot, slots per
page); (2) **the long-input gate** — arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI,
sign test p) | house documents / photos / text vs control (95% CI) | uncompressed ↑ | health | verdict. One line under
each on what it means. Every decided gate also gets one `expmon note` with its headline number. The default page is
`expmon display --exp longread`; nothing beyond it is required.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a campaign job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, a wall-time misestimate) | relaunch the same recipe, `--time` re-derived; a training resumes from its checkpoint | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing jobs at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| collapse: grad→0 ∧ l0→0, or loss pinned at ln(#candidates) for 2 probes, or NaN | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a run older than 1 h | `expmon occupancy`; if the recipe is the cause: kill, `expmon optimize` (profile rung), relaunch the best-fit | 1 optimize sweep per arm |
| a grid cell of a listed arm is missing | `expmon sweep --exp longread --dry-run …`, then the real sweep | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h for Resources with an oversized request | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| a job PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| an inference cell PENDING > 6 h on `gpu-be` for Priority | `scontrol update JobId=… Partition=gpu,gpu-be` after `gpucap land a100 1` | trainings + this ≤ 8 GPUs on `gpu` |
| a gate needs the long-row builder, audit or finetune launcher | write it under `scripts/longread/` (freely patchable), smoke it with `--limit` / 20 steps, then the full cell | never a shared file; within CAMP_PATCH_LINES |
| the expmon daemon is gone | `expmon daemon` | — |
| a probe/eval straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
Anything else: BLOCKED.md and stop.

## Patchable
CAMP_PATCH_LINES in campaign.conf is what is enforced and it wins over this section (at 0 nothing here is writable).
- **freely patchable:** `scripts/longread/**`, `expQ/longread/**`, `campaign_longread/**` (never campaign.conf), `docs/longread.md`, new data `data/longread_*`.
- **patchable IF a named invariant passes** (its output pasted in STATE.md that wake): `scripts/longread/ft_long.sbatch` — header, paths, env plumbing, logging. Invariant: `bash -n` passes AND `scripts/rebuild/config_check.py` against the control's recorded `expQ/rebuild/ft_P_s42/training_config.yaml` lists ONLY `data.training_dataset`, `collator_kwargs.topk_docs`, `collator_kwargs.decoder_max_length`, the seed and (in a smoke) `max_steps`. A launcher a running or finished cell used is frozen for THAT cell. Deleting or weakening the config check, the `<MEM>` consistency assertion or a health bar to make a cell pass is the failure mode this names out loud: it is never a fix.
- **never:** `pisco/**`, `test_*.py`, `ft_mm_4b.sh`, `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/longdoc/**`, `scripts/rebuild/**` (run them, never edit), existing `eval_data/**`, `data/**` other than `data/longread_*`, recorded models and result files (`expQ/**` other than `expQ/longread/**`), sibling campaign dirs.
The WRITE BOUNDARY is not prose: `CAMP_WRITE_ROOTS` in campaign.conf (default: this repo) is enforced by the wake hook,
which also refuses `~/.claude`, campaign.conf, the tick's state dir and sibling campaign dirs whatever this section says.

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted. A campaign seeded
deliberately unfinished names the properties the wake may not weaken while fixing (GUIDE.md).

## Hard rules
1. Submissions only via `expmon launch --exp longread` / `expmon sweep --exp longread`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND a replicate.
5. Report epochs / rows seen, never bare step counts (steps are incomparable across effective batch).
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Settled by campaign 'longdoc' (hold constant what won, do not retry what closed): no repeat by the size rule: build FAILED 2:0 at 3:22 (homer-018) by design, MMLongBench-Doc keeps 282 usable questions on 52 docs < 300 floor (drops: pdf under 40 pages 491, unanswerable 242, evidence span > 8 53, no evidence 9, outside pdf 5; 1,091 Q / 135 docs, mi_phone.pdf skipped HTTP 416). Not a download artefact: mi_phone holds 9 Q, at most 7 usable (HF datasets-server rows) -> at most 289 < 300. No set written — job 194603, closed; build failed (FAILED 1:0, 0:40 on homer-020): huggingface_hub consistency check, documents/mi_phone.pdf served at 31,841,340 bytes vs hub record 24,877,442 (curl HEAD reproduces it: deterministic, not transient). Fix in build_mmlb.py 54c3aef6: per-file download, a mismatching PDF is skipped and its questions dropped — job 194566, closed; launch fault: afterok on failed build 194566, DependencyNeverSatisfied; cancelled by the wake (expmon kill), never ran — jobs 194567-194569 (3 cells), closed; health OK: arm J project-prompt re-judge of the 6 U/P files, 6 x 1407 rows, unparseable 0 in each, rubric column kept as judge_rubric (= original judge), COMPLETED 0:0 5:16 homer-014. D project: s42 +1.8 [-0.9,+4.5] 157/136 p .24, s43 +3.8 [+0.9,+6.6] 200/152 p .012; P project: s42 -0.4 [-1.4,+0.6], s43 -0.1 [-0.8,+0.6] — job 193645, closed; health OK: arm U R s43 pages p40 eighth; 1407/1407 judged, unparseable 0, at cap 28 (1.99%), mems ratio 815,874/6,757,206 = .121 (eighth by design, = s42 twin); homer-014, COMPLETED 0:0 3:13, model.py 2a1cc007. eighth - plain p40 +3.8 [+1.9,+5.9] McNemar 136/82 (.461 vs 192364 .422). D s43 = +3.3 [+0.8,+6.0] sign 173/135 p .035 — job 193608, closed; health OK: arm U R s43 pages p10 eighth; 1407/1407 judged, unparseable 0, at cap 0.78%, mems ratio .121 (eighth by design); homer-014, COMPLETED 0:0 1:11, model.py 2a1cc007. eighth - plain p10 +0.5 [-1.4,+2.3] 91/84; D s43 waits for 193608 (p40) — job 193607, closed

## Wake checklist (expmon grid tooling)
1. `expmon grid longread` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon sweep --exp longread --stage <S> --parent <jid> --dry-run <launcher> 'V=a,b'`, then for real.
4. `expmon probe <jid> --step <epoch> <metric>=<val>` for in-flight arms.
5. Rewrite STATE.md; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails herve.dejean@naverlabs.com and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO longread: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
