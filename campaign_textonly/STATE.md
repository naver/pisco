# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 · 2026-12-25 02:34 · model claude-opus-5 · reason: the wait `job:204966,204967` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0(a), the stopper, PASSES.** Paired per question at n 1,500 each, 0 GPU-h, on files already on disk: the
  extra-text-rows finetune minus the default finetune on HotpotQA re-derives **+9.7 pt** (seed 42) and **+9.1 pt**
  (seed 43) against the recorded +9.7 / +9.1 (difference 0.0, tolerance ±0.1); a file paired with itself gives
  **+0.000** with 0 discordant questions; the uncompressed decoder minus the default finetune recovers **+9.5 pt**
  on MRQA (bar ≥ +5) and **+23.4 pt** on HotpotQA (bar ≥ +10). `expQ/textonly/gate0/instrument.txt`, git b793a96,
  CPU, no job.
- **Gate 0(b) PASSES — job 204838 (adopted, verdict recorded this wake).** The published finetune set
  `maxoul/pisco_finetuning_data` holds **453,023 rows / 432,516 distinct questions**; the share of a deciding
  set's 1,500 questions it also contains is MRQA **0.13 %** (2 questions) at 28,000 / 100,000 / the whole set,
  HotpotQA **0.00 %**, long-text repeat set **0.00 %**. Bar 1 % to record as a limit, 10 % to stop: both clear,
  training runs on the set as published. `expQ/textonly/cpu_204838.out`, RESULT worst_deciding_share=0.0013.
- **Gate 0(c), build half, PASSES — job 204967 (best).** `ft_to.sbatch F 42 20`, a NEW model built from the
  config with no start checkpoint: **20 / 20 steps = 2,560 rows seen** at effective batch 128, mean training loss
  **1.446** finite, 0 NaN, 0 OOM, 0 traceback, config check **14 differences / 0 unexpected**, model saved, and
  the identity check passes on **all 11** architecture keys against `expQ/archq3/pt_text_5M_spread/model/config.json`
  (compr_rate 8, spread layout, position stride 8, connector MLP 4096, LoRA r 64 both sides, both backbones
  Qwen/Qwen3.5-4B). COMPLETED 0:0 in 17:40 on homer-019 = **0.29 GPU-h**.
- **Measured cost of a full rung: 40.1 s per optimiser step** at effective batch 128 (steps 2–20 of job 204967;
  step 1 is 193 s of startup), against the law's 41.5 s/step projection. So one 100,000-row cell = 781 steps =
  **8.7 GPU-h**, and its `--time` = 40.1 × 781 × 1.25 = 10:52 → **11:00:00**.
- **Gate 0(d) REGISTERS — job 204966 (best).** The read that decides the MRQA column (256-token chunks,
  `CML=256 CHUNK=1`, MNT=512, PX=1003520) sees a known training difference: extra-text-rows finetune **.7273**
  against the default finetune **.7013** already on disk (job 204868), paired n 1,500 = **+2.7 pt [+0.9, +4.5]**,
  McNemar p .005, 116 won / 76 lost. The interval is wholly above 0, so **gates 1 and 2 read MRQA as the law
  writes** and no owner question is needed. Read healthy: COMPLETED 0:0 22:34 homer-019 = 0.38 GPU-h,
  1,500 / 1,500 judged, judge_unparseable 0, 0 `exceeds` in the log. `expQ/textonly/gate0/gate0d_chunked_mrqa.txt`.
- **The read path still matches the reference job 204778** for the six md5s an eval job prints (eval_seq
  `a0a2a212`, eval_mnt `900ddc3e`, eval_mm_4b `b46cb720`, eval_mm_docqa `ef3c2b35`, judge_mm_docqa `02bc8748`,
  model.py `2a1cc007`), reprinted unchanged by jobs 204966 and 204868. `scripts/paired_judge.py` is a CPU tool no
  eval job runs: its md5 `b1b5135d` is carried in the header of each pairing file instead. The law said "seven
  md5s from job 204778's log"; the verifier downgraded that claim and CAMPAIGN.md:35 now says it correctly.
- **The repeat set is 2,246 rows, not 1,500.** `eval_data/longdoc_text_1500` holds **2,246 rows = 650 distinct
  long-text questions** over 4 length buckets (4k / 8k / 16k / 32k tokens), `stats.json`. The law said "1,500
  questions"; CAMPAIGN.md:77 is corrected and marked. A PROMISING repeat states n = 2,246 pairs.

**Open, and running** (both submitted this wake, both PENDING at 02:40 — 2 free GPUs cluster-wide)
- **Gate 0(c), answer half — job 205058.** The 50-row `LIMIT` read of the arm-F 20-step smoke model on MRQA
  (MNT=512, PX=1003520, `-p gpu-be --requeue`, ≈ 0.1 GPU-h — the same read on the 10-step twin took 5:43).
  Bar: **≥ 90 % non-empty answers**. Its judge score is never quoted (50 BioASQ rows, half answerable from the
  decoder's own memory). This is the LAST piece of gate 0; passing it opens round 1, failing it drops arm F only.
- **Arm S1's 20-step build smoke — job 205059.** The law runs a 20-step smoke for every arm and re-projects its
  `--time` from it (CAMPAIGN.md:48). S1's start `expQ/archq3/pt_text_5M_spread/model` is the one path this
  launcher has never loaded. `-p gpu-be --requeue -t 0:45:00`, ≈ 0.3 GPU-h. Bars: finite loss, 0 NaN, model saved,
  config check 0 unexpected.

**Not started:** every training cell. Round 1 (arms F, S1, S2 at 18 + 2 GPU-h each) begins next wake — the law
runs gate 0 ALONE, before any training cell, and gate 0 is complete only when job 205058 returns.

## Owned jobs (jobid | arm | state | elapsed | step/total | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205058 | G0(c) 50-row `LIMIT` read of the arm-F smoke model | PENDING (Resources) at 02:40 | 0:00 | 0 / 50 rows | `--env MNT=512 --env PX=1003520 -p gpu-be -t 0:40:00 --requeue`; the 10-step twin's read took 5:43 |
| 205059 | G0 arm S1, 20-step build smoke, seed 42 | PENDING (Priority) at 02:40 | 0:00 | 0 / 20 steps | `-p gpu-be -t 0:45:00 --requeue`; arm F's twin took 17:40 |

No node exclusion on either: `gpucap free` put the only free GPUs cluster-wide on homer-008, inside the
`homer-[005-009]` range known_issues row 101 excludes. Both cells are plumbing and decide nothing, so the
exclusion was dropped and `--requeue` kept; it stays in force for every read whose number enters a gate
(new known_issues row).

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** — the overlap count of gate 0(b). Verdict `best` recorded this wake (the verifier's open gap).
- **204840 / 204844** — the pisco chat's 10-step build smokes of arms F and S2, both exit 0, config check 0
  unexpected, model saved. Evidence, not a substitute for the law's 20-step smoke.
- **204855** — the 50-row `LIMIT` read of the 10-step arm-F smoke: 50 / 50 judged, 0 unparseable.
- **204778 / 204871 / 204868 / 204696 / 204874 / 204875** — the reference reads and the floors the law adopts.
  Recorded, never re-run.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) PASS, (b) PASS, (c) build PASS + answer read running, (d) REGISTERS | read job 205058; ≥ 90 % non-empty closes gate 0 |
| F no pretraining, seeds 42/43 | not started, gated by 205058 | launch seed 42 at `-t 11:00:00` once 205058 passes |
| S1 text pretraining + finetune | smoke running (205059) | launch seed 42 when its smoke is healthy; `--time` re-projected from it |
| S2 page pretraining + finetune | not started; needs its own 20-step smoke | after F and S1 are in flight (CAMP_MAX_TRAIN=2) |
| Z28 finetune at 28,000 rows | not started (round 2) | after round 1 |
| L learning rate 2e-5 | not started (round 2) | after round 1 |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign** (36 acknowledged jobs OK; the ✗ line in the brief belongs to
  another campaign).
- Spend: **0.67 of 185 GPU-h** used (204966 0.38 + 204967 0.29), ≈ 0.4 more in flight. Cells used: **4 of 30**.
- Submissions this wake: **2 of 2** allowed.
- Capacity: 4 free GPUs cluster-wide (2 on homer-008, 2 on the debug L4 node); `gpucap land a100 1` now shows
  **gpu = 7 of 8 used, 1 QOS slot free** — kept for the first full finetune, not spent on plumbing.
- Disk 1.25 T free (floor 200 G).
- Deliverable `docs/textonly_reference.md` written this wake with gate 0's table filled, the adopted reads as
  table 2 and the reference row still empty; `expmon display --exp textonly` refreshed (4 runs).

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. Read job 205058: count non-empty answers in
   `expQ/textonly/ft_F_s42_smoke20/eval/mm_docqa_pisco_px1003520_cml4096_mnt512_text_mrqa_ood_1500_lim50.json`.
   ≥ 90 % closes gate 0 and arm F runs; below it, arm F is dropped and the owner gets ONE question with the
   traceback while S1, S2 and gate 2 continue.
2. Read job 205059: finite loss, 0 NaN, model saved, config check 0 unexpected; re-project S1's `--time` from its
   measured seconds per step (arm F gives 40.1 s/step → 11:00:00 for 781 steps).
3. Launch round 1 within the 2-submission cap, 2 trainings in flight: arm F seed 42 and arm S1 seed 42, `-p gpu`
   when `gpucap land a100 1` shows a free QOS slot, else `-p gpu-be --requeue`. S2 (and its smoke) follows as a
   training slot frees.
