# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 — 2026-12-17 06:40, woken because the **step-200 checkpoint of the arm-T finetune appeared**
(the condition this campaign asked for). **Two bookkeeping acts, no science decided:** the step-100
model files were copied out before the Trainer deletes them, and the mid-run loss curve was read and
found healthy. Nothing was launched (0 of 3 submissions used, 0 GPU-h spent by the wake), nothing needs
the owner, and no result changed. Everything below is re-derivable from `expmon grid firstshot`, the
jobs named and the files named.

## What this wake did
1. **Saved the step-100 checkpoint of T-full seed 42 before it is rotated away** (`save_total_limit: 2`;
   writing checkpoint-300 at ≈ 08:55 deletes checkpoint-100). Copied to
   `expQ/firstshot/ft_Tfull_s42_step100/checkpoint-100/` without the optimizer / scheduler / training
   args: `config.json`, `connector.pt`, `decoder_state.pt` (1.58 GB), `compressor/` (with
   `compressor_state.pt` and `preprocessor_config.json`), both tokenizers, `trainer_state.json` — 3.1 GB
   on a disk with 3.8 T free. The owner can still ask for a step-100 read; the campaign does not need one
   (see the note at the end of "What the next wake must do").
2. **Mid-run gate on the running finetune (job 200476) — PASS, it keeps running.** At 06:30 it had seen
   **12,800 of 31,936 rows (step 200 of 499 = 0.40 epoch)**. Training loss **.5857 → .3913**; mean of the
   last 10 logged points **.3911** against arm A seed 42's **.4095** over the same rows seen. That is
   health, not a comparison: arm T reads a different row stream (4,000 interleaved text rows) and a
   different learning-rate schedule (499 steps against arm A's 437). **0 NaN** in 20 loss points, gradient
   norm .20 with two ordinary spikes (1.64 at 4,480 rows, 1.09 at 12,160); held-out eval ran at steps 100
   and 200 (loss .5464 / .5473, Rouge-L .7276 / .7168); **0** out-of-memory and **0** traceback in the log.
   The law's collapse rule (NaN, or a loss pinned flat for two probes) is not met. Probe recorded at
   `@12800`.
3. **Confirmed the run fits its wall.** 85.9 s/it measured over 209 steps → 499 steps ends **≈ 13:35**,
   4 h inside the 16:00:00 limit. Its two text reads (job 200477) are still queued `afterok`.

## TL;DR — where the campaign stands (readable as an email)

**Settled**
- **Part 1 of the owner's question is answered "no" — GATE 2 FAILED at both seeds** (jobs 199747,
  199748, both `closed`). Arm A (the finetune from the new stage 2) minus its control, paired per
  question, judge accuracy on house documents (`mm_docqa_1500_1m`, n 1,500 per seed): **−0.9 pt
  [−2.9, +1.0] p .391** at seed 42 (.6407 vs .6500) and **0.0 pt [−1.9, +2.0] p 1.000** at seed 43
  (.6460 vs .6460, 115 won / 115 lost). Bar: ≥ +3 pt with the CI above 0 at BOTH seeds. The law's
  fallback PARTIAL is unavailable (held-out charts clear +3 pt only at seed 42: +3.2 [+0.6, +5.8] vs
  +1.4 [−1.4, +4.2]).
- **The two named guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). **One set loses:** HotpotQA at
  10 paragraphs, **−2.5 [−4.3, −0.7] p .013** and **−2.4 [−4.2, −0.6] p .011** — recorded as a loss
  beside the gate, since the law names MRQA as the text guard.
- **Reported beside the gate:** held-out documents (n 365) **−3.0 [−7.4, +1.6]** / **−0.3 [−4.7, +3.8]**;
  held-out charts (n 500) **+3.2** / **+1.4**.
- **The blocking known positive is recovered, so the gate decides:** on the same 1,500 document
  questions the uncompressed decoder beats the control by **+17.4 pt [+15.1, +19.7]**, McNemar p 0.000,
  309 uncompressed-only vs 48 control-only (bar ≥ +10 pt).
- **Health PASS on every gate-2 file:** both jobs COMPLETED 0:0 (1 h 46 m, 1 h 47 m, homer-018), every
  row judged on every set (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500), `judge_unparseable` **0** on all
  twelve, **0** `exceeds` in either log, at most 2 of 1,500 answers over 1,200 characters (≤ 0.13 %
  against a 5 % bar).
- **The law's dedup second cut changes nothing** (`expQ/firstshot/gate2_tools/cut_overlap.txt`): setting
  aside the 5 house-document and 4 held-out-document questions whose gold page has a pixel match among
  the finetune's training pages moves every difference by ≤ 0.3 pt.
- **THE HEADLINE — better page rebuilding did not become better answers.** Gate 1 measured the new slots
  rebuilding **+5.2 pt** more of the very 360 gold pages these questions ask about; gate 2 measures no
  answer gain on them. Split by the sign of the per-page recall change
  (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`): on the **202 pages rebuilt BETTER** the answer
  difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and **+3.0 pt [−2.0, +7.9] p .345** (s43) —
  straddling 0 at both seeds. Known positives on exactly these 360 questions: (1) the uncompressed
  decoder scores **+15.6 pt [+10.8, +20.3]** higher; (2) inside the control model alone the 180
  best-rebuilt pages are answered **+11.7 pt** better than the 180 worst-rebuilt, **[+2.2, +21.7]**
  (two-sample bootstrap, 2,000 draws), **permutation p .027**; (3) the same control without any
  hand-chosen split: **r = +0.145, permutation p .0025** (point-biserial, page word recall vs the answer
  being right, n 360). At n 202 the interval is ≈ ±5 pt, so a 2–3 pt gain could hide; what is excluded is
  a gain of the size the recall gain would suggest. (Wake-designed metric: stays `provisional:`.)
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed
  only** (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt [+2.8, +7.6]**,
  202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out dense PDF pages
  **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported only, n 267: pooled
  **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Arm D and arm A are healthy; the failure is the data's, not the run's.** D (196755, `best`):
  2,489/2,489 steps = 159,296 rows = 1 epoch, 0 NaN in 278 loss points, last-10 loss .856 vs the
  control's .840, task mix within 1.7 pt of plan. Arm A (199247 / 199248, both `best`): 437/437 steps =
  28,000 rows = 1 epoch each, 0 NaN, last-10 loss .3848 / .3892 vs the controls' .392 / .400, config
  check `3 difference(s), 0 unexpected`, 10:55:48 and 10:52:31 wall = **89.9 s/step**.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder), arm A seed 42/43
  gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA **23.4 / 22.7**,
  charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set at or near
  the bar. `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and were
  never re-read under this campaign's code; **they cannot be upgraded by this campaign** — CAMPAIGN.md:32
  forbids launching an uncompressed twin on the three house sets. The document ceiling (.8240) was
  checked verdict-for-verdict on 100 of 1,500 rows (196772).
- **Arm T step 1 is plumbed and clean** (plumbing only — it decides nothing): smoke 200475 PASS
  (20 steps = 1,280 rows, 7 config differences / 0 unexpected, loss .5418 → .5233, 0 NaN, no OOM at
  1,024-token text chunks, 0.57 GPU-h).

**Open and running now — arm T, gate 3, step 1 (one chain, no wake needed between its links)**
- **200476 — T-full seed 42**, training since 01:40 on homer-005, **40 % of its one epoch done**
  (12,800 of 31,936 rows at 06:30): from `expQ/firstshot/D/model`, text chunks up to 1,024 tokens.
  Mid-run health PASS (above); 85.9 s/it → ends ≈ 13:35, 4 h inside the wall.
- **200477 — its two text reads**, `afterok:200476`: MRQA (4 passages, CML 4096) then HotpotQA
  (10 passages), 1,500 questions each, 512-token answer cap. Ends ≈ 16:00 if the finetune exits 0.
- **What those reads decide.** Arm A seed 42's baselines are already on disk under today's code: MRQA
  **.7120**, HotpotQA **.5780** (job 199747). Step 2 — the frozen twin and both arms at seed 43, ≈ 41
  GPU-h — runs **only if** T-full − arm A is above 0 with its CI above 0 on MRQA **or** HotpotQA.
  Otherwise gate 3 closes as *no training effect to transfer* and those 41 GPU-h are saved.

## What the next wake must do, in order (it is woken when job 200477 leaves the queue, ≈ 16:00)
1. **Health-check the finetune first** (`expmon logs 200476`): 499/499 steps = 31,936 rows = 1 epoch,
   0 NaN, last-10 loss beside the control's .392, config check 0 unexpected. A finetune that failed
   health is `closed "health"` and relaunched once (pre-authorised).
2. **Read gate 3's precondition, paired** (`scripts/paired_judge.py`, same code md5s both sides):
   T-full seed 42 − arm A seed 42 on MRQA (.7120) and on HotpotQA (.5780), n 1,500 each.
   - **Above 0 with the CI above 0 on either set → step 2 is authorised.** Launch order, respecting
     CAMP_MAX_TRAIN 2 trainings in flight and CAMP_MAX_SUBMIT_PER_WAKE 3: the two seed-42 / seed-43 cells
     that fit, each chained `afterok` to its own read, the rest next wake. Launchers exist and need no
     writing: `scripts/firstshot/ft_T.sbatch frozen|full <seed>`, and both hybrid inits are already built
     (`expQ/firstshot/init_T_s42`, `init_T_s43`, jobs 200373 / 200382). `--time` from the measured
     85.9 s/it × 499 × 1.25 = 18 h for a T-full, scaled for T-frozen.
     Budget check before launching: arm T has 55 GPU-h, ≈ 12.6 spent or committed by step 1, and the
     three remaining finetunes + reads cost ≈ 38 — inside it.
   - **Otherwise gate 3 closes as "no training effect to transfer, frozen-vs-trained not decidable"**,
     ≈ 41 GPU-h saved, reported to the owner; the campaign's stop rule is then met (gate 2 read at both
     seeds, gate 3 read) and close-out begins.
3. Either way: `expmon verdict` for 200476 / 200477, one `expmon handoff tell` with the number, rewrite
   `docs/firstshot_results.md` gate-3 table, refresh `expmon display --exp firstshot`.
- **No judge-scored preview read at step 100, and why** (recorded so a later pass stops re-opening it):
  the baseline it would pair against does not exist at that step — arm A kept only `checkpoint-400` and
  `checkpoint-437` (`save_total_limit: 2`), so a step-100 arm-T score could only be set beside a fully
  trained arm-A score, the stage confound `known_issues.md` already names. The model files are now kept
  (`expQ/firstshot/ft_Tfull_s42_step100/`) so the owner can still ask for the read; the matched mid-run
  check is the loss curve, done this wake.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| **200476** | **T — T-full seed 42, 499 steps = 31,936 rows = 1 epoch** | **RUNNING** since 01:40, step 209 at 06:41 | 85.9 s/it, ends ≈ 13:35; loss .5857 → .3913 at 12,800 rows, 0 NaN, mid-run PASS |
| **200477** | **T — MRQA + HotpotQA read of T-full s42** | PENDING `afterok:200476` | command verified: MRQA TOPK 4, HotpotQA TOPK 10, CML 4096, MNT 512 |
| 200475 | T_smoke — 20 steps of T-full s42 | COMPLETED 0:0 `closed` | PASS: 7 config differences 0 unexpected, loss .5418 → .5233, 0 NaN, no OOM at 1,024-token chunks, 0.57 GPU-h |
| 199747 | gate 2 — arm A seed 42, six sets | COMPLETED 0:0 `closed` | documents **−0.9 pt** [−2.9, +1.0] — MISS; health PASS |
| 199748 | gate 2 — arm A seed 43, six sets | COMPLETED 0:0 `closed` | documents **0.0 pt** [−1.9, +2.0] — **gate 2 FAILS** |
| 199247 | A — first-shot finetune, seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3848 vs .392, 10:55:48 |
| 199248 | A — first-shot finetune, seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3892 vs .400, 10:52:31 |
| 198524 | gate 1, bar set, n 360 | COMPLETED 0:0 `best` | **+5.2 pt [+2.8, +7.6]** — PASS |
| 198525 | gate 1, guard, n 100 | COMPLETED 0:0 `closed` | **−7.8 pt [−11.9, −3.6]** — guard BROKEN |
| 198526 | gate 1, new page types, n 267 | COMPLETED 0:0 `closed` | pooled +3.7 [−0.4, +7.7], not above 0 |
| 198529 / 198530 | ctl `ft_P_s42` / `ft_P_s43`, HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6027** / **.6087**, n 1,500, 0 unparseable |
| 198531 | uncompressed decoder, HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120**; gate 3's known positive under today's code |
| 196755 | D — the new stage 2 | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | 100/100 verdicts identical, .7900 = .7900 |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts | closed | ctl .6301/.6055 and .3340/.3460; ceilings .7918 / .5420 |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 22 of CAMP_MAX_CELLS 35** (unchanged — this wake launched nothing). The
brief's "64 runs under `--exp firstshot`" counts the pisco chat's 42 adopted data-build cells as well.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running, plus the
  four arm-T config cells **200368-200371**, the two hybrid-init builds **200373 / 200382** and the prompt
  audit **200381** (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: `qv` 199964, another chat's 198427 / `pisco_yesno` / `mm_bench`
  cells, daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none |
| **gate 2 — the decision for part 1** | **READ at both seeds: FAIL** | none. Part 1 is answered "no"; the new stage 2 is **not** a candidate recipe for the pisco chats |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); photos .7073 / text .8067 stay `provisional:` by law (no twin allowed) | none — not upgradable here |
| **T-full seed 42 (gate 3 step 1)** | smoke PASS and closed (200475); finetune **RUNNING, 40 % of its epoch, mid-run PASS** (200476); reads queued (200477) | the paired MRQA + HotpotQA read vs arm A seed 42 (.7120 / .5780), ≈ 16:00 |
| T-frozen / seed 43 (gate 3 step 2) | **not authorised to launch yet** — behind step 1's precondition; launchers and both inits ready | read T-full − arm A on text first |

## Health evidence this wake (numbers, not adjectives)
- **0 of 3 submissions used; 0 jobs killed; 0 GPU-h spent by the wake.** Trainings in flight **1** of
  CAMP_MAX_TRAIN 2. Disk **3.8 T** free (floor 200 G) after the 3.1 GB checkpoint copy. Free GPUs at wake
  time: 13 in `gpu`/`gpu-be`.
- **Budget:** round 1 ≈ 69 of 85 GPU-h spent; arm T has spent **0.57** (the smoke) + ≈ 12 committed by the
  running finetune, of its authorised 55. Nothing is over its estimate.
- **No guard refusal this wake.** No code under `scripts/`, `pisco/`, a sibling campaign's dir or
  `~/.claude` was written. Written: `campaign_firstshot/STATE.md`, `campaign_firstshot/NEXT`, and the
  checkpoint copy under `expQ/firstshot/**` (all inside "## Patchable").
- **No CODEREVIEW.md this wake** (no code was changed this wake or the previous one).
- **ALERT read:** the verifier of wake 2026-12-17_0209 did not run (its own turn cap), so the previous
  STATE.md was left UNCHECKED by it; the findings quoted below are from the pass before it, and the check
  retries after this wake. Nothing in them was contradicted by anything measured since.

## Verifier (VERIFY.md 2026-12-17_0209: 13 of 16 supported, 3 provisional) — unchanged, and why
1. **The recall-versus-answer headline** — every figure reproduces in
   `expQ/firstshot/gate2_tools/recall_vs_answer.txt` with its n, and the +11.7 pt split carries an
   interval and a permutation test. It stays `provisional:` because it is a wake-designed metric; the law
   does not let this campaign upgrade it.
2. **The one-seed −10.7 pt** — stays `provisional:`; only a second seed could upgrade it and seed 43
   already contradicts it.
3. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` **permanently for
   this campaign**: re-reading them is forbidden by CAMPAIGN.md:32 (never a twin of the uncompressed
   house reads). The document ceiling .8240 is verified in
   `expQ/base_qwen35_4b/eval/…mm_docqa_1500_1m.json`.

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`); the next checkpoint in the law is a
  re-run of a finished cell or a spend past the budget, and neither is due.
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's
  usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`),
  and gripes `a95163a1` (display still renders "0 results + 64 runs"), `dfeb99ba`, `2608fddf`,
  `ce8db7f9`, `4043073a`, `2a79f514`, `9a16487b` (a queued cell's positional arguments are invisible in
  `expmon runs` / `grid`).
