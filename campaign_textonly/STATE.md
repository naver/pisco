# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 · 2026-12-25 12:34 · model claude-opus-5 · reason: the wait `job:205119` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**The first rung of the ladder is trained and healthy. No score of this campaign exists yet — its first judge
read started this wake. Nothing needs the owner.**

**Settled**
- **Arm F seed 42 (no pretraining) is trained and healthy — job 205119, verdict `best`, NEW this wake.**
  `ft_to.sbatch F 42`, COMPLETED 0:0 in **8:38:06** on homer-009 = **8.64 GPU-h** (projected 8.7).
  **781 / 781 optimiser steps = 99,936 rows seen = 1 epoch** at effective batch 128, lr 1e-4, CML 256 / DML 512,
  start = a NEW model built from the config (random connector). Health: 0 NaN, 0 OOM, 0 traceback,
  config check **13 differences / 0 unexpected** (`expQ/textonly/ft_to_205119.out:30`), model saved under
  `expQ/textonly/ft_F_s42/model`, MaxRSS 6.4 GiB of the 80 G asked. The training loss falls **1.418 → 1.207**
  over its 15 logged points (final mean 1.27), i.e. **below the run's own first point**, so the law's
  `closed "collapse"` case does not apply. A loss decides nothing here; no number of arm F is quoted before its
  judge read (205741, running).
- **The measured cost holds on a full cell:** 781 steps in 8:38:06 = **39.7 s/step**, against the 40.1 s/step
  measured on the smokes (jobs 204967 / 205059). The law's `--time 11:00:00` and 8.7 GPU-h per 100,000-row cell
  stand; arm S2 was launched on exactly that line.
- Gate 0 remains closed in full (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt and gives 0.000 on a
  self-pair, 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 % of HotpotQA's
  (job 204838), 0(c) build + answers pass (jobs 204967 / 205058), 0(d) the deciding chunked MRQA read registers
  **+2.7 pt [+0.9, +4.5]** (job 204966).

**Open, and running** (3 cells; 2 of 2 submissions used this wake)
- **Arm S1 seed 42 — job 205120, RUNNING on homer-013 since 05:46**, at **624 of 781 steps = 79,872 of 99,936
  rows**. Last logged training loss **0.61** at epoch 0.512 (step 400), against arm F's 1.29 at the same point —
  a loss gap, reported as health only, which decides nothing until both models are judged. Ends about 14:30.
- **Arm S2 seed 42 — job 205740, RUNNING on homer-007 since 12:46**, launched this wake. Page pretraining
  (`expQ/firstshot/D/model`) + the same finetune; the ONLY difference to F and S1 is the start weights.
  781 steps, `-p gpu --time 11:00:00`, projected 8.7 GPU-h, ends about 21:30.
- **The two-set read of arm F seed 42 — job 205741, RUNNING on `gpu-be` since 12:47**, launched this wake. All
  three parts in ONE job (one cell): `CML=4096` MRQA, then `CML=256 CHUNK=1` MRQA (the deciding read), then
  `CHUNK=0 CML=4096 TOPK=10` HotpotQA, `MNT=512 PX=1003520`, `-x homer-[005-009] --requeue`, `--time 5:00:00`.
  Projected ≈ 3 GPU-h. **This is the first use of the law's one-line three-part form** — the parts write three
  distinct files (the name carries `_cml<N>` and `_chunk`), so none overwrites another; the next wake checks
  that all three landed.

**Not started:** the reads of S1 and S2, the seed-43 halves of F / S1 / S2, round 2 (Z28, L) and round 3
(Z500, behind the owner checkpoint).

**Why no 20-step smoke was spent on arm S2** (a decision, not an omission): the S2 start path already has two
passing checks with **0 unexpected** config differences — the adopted 10-step build smoke **204844** (model
saved, exit 0) and the CPU config resolution **204832** (3 differences, 0 unexpected) — and the committed
launcher `b3aefe9b` this cell runs has just carried two full cells (205119, 205120) to 781 steps. The launcher
is clean against its commit (`git diff 6996ecf` empty), so the only untested piece was the 3-line S2 branch,
whose failure mode (a start model that will not load) appears within minutes, not after hours. It saved one of
the 30 cells, which are the binding budget (see "Headroom" below).

## Owned jobs (jobid | arm | state | elapsed | step/total | note)
| job | arm / cell | state | elapsed at 12:50 | progress | note |
|---|---|---|---|---|---|
| 205119 | **R1 arm F seed 42**, full cell | **ended COMPLETED 0:0**, verdict `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h; model in `expQ/textonly/ft_F_s42/model` |
| 205120 | **R1 arm S1 seed 42**, full cell | RUNNING homer-013 | 6:58 | 624 / 781 steps | same line as F; ends ≈ 14:30 |
| 205740 | **R1 arm S2 seed 42**, full cell | RUNNING homer-007 | 0:03 | 0 / 781 steps | launched this wake, `-p gpu --time 11:00:00` |
| 205741 | **R1 read of arm F seed 42** (3 parts) | RUNNING `gpu-be` | 0:02 | 0 / 3 parts | launched this wake, `--time 5:00:00` |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** — the overlap count of gate 0(b), verdict `best`.
- **204840 / 204844** — the pisco chat's 10-step build smokes of arms F and S2 (exit 0, config check
  0 unexpected, model saved). They ran the pre-commit launcher draft `a63f0629`, not today's `b3aefe9b`.
- **204832–204837** — the pisco chat's CPU config resolutions of arms S2 / Z28 / L / Z500 / F-s43, all
  `0 unexpected`.
- **204855** — the 50-row `LIMIT` read of the 10-step arm-F smoke.
- **204778 / 204871 / 204868 / 204696 / 204874 / 204875** — the reference reads and the floors the law adopts.
  Recorded, never re-run.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **(a) (b) (c) (d) all PASS — closed** | nothing |
| F no pretraining, seed 42 | **trained, healthy; read running (205741)** | when 205741 ends: 3 result files, 1,500 rows judged each, `judge_unparseable` 0 — then its three scores enter table 2 |
| S1 text pretraining, seed 42 | **training (205120), 624 / 781** | at the end: the same health list, then its two-set read |
| S2 page pretraining, seed 42 | **training (205740), 0 / 781** | same |
| F / S1 / S2 seed 43 | not started | seed 42 first (law); a seed-43 twin is skipped only if seed 42's difference has its CI wholly below 0 on both sets |
| Z28 28,000 rows · L lr 2e-5 | not started (round 2) | after round 1's reads |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**; the other ✗ lines in the brief belong to siblings.
- Spend: **9.70 of 185 GPU-h** on finished cells (204966 0.38 + 204967 0.29 + 205059 0.30 + 205058 0.09 +
  205119 8.64); about **20.4 more in flight** (8.7 + 8.7 + 3.0). **Cells 8 of 30.**
- Submissions this wake: **2 of 2** allowed. Trainings in flight **2 of CAMP_MAX_TRAIN=2** (205120, 205740).
- Capacity at launch: `gpucap land a100 1` printed `gpu=8 (you use 6, 8-6=2 free)` and 3 free nodes, so the
  full S2 cell started on homer-007 within a minute; the read went to `gpu-be`, where 8 GPUs were free.
- Disk 1.1 T free (floor 200 G).
- Deliverable `docs/textonly_reference.md` rewritten: wake-4 status, arm F's health paragraph, the three
  round-1 rows of table 2. `expmon display --exp textonly` refreshed (8 runs).

**Headroom to watch — cells, not GPU-hours, are the binding budget.** The remaining plan needs 5 trainings
(S2 s43, F/S1 s43, Z28, L × 2 seeds) + 11 reads + Z500 × 2 + its 2 reads ≈ 21 more cells against **22 left of
30**. A single extra smoke or relaunch eats the margin, so each one must be argued. If round 2 needs more, the
law must be tightened (fewer rungs) or the owner asked to raise `CAMP_MAX_CELLS` — not a wake's edit.

**Recorded honestly: one wrong probe row.** This wake typed `probe 205120 --step 78720 loss=1.213` from memory
before reading the log. The true last logged point is **0.61 at step 400 = 51,200 rows**, now recorded as a
second probe; the wrong row cannot be deleted (`expmon probe` has no `--void`, gripe e8ad0412 +1). `expmon grid`
shows the latest, so the grid is right. New known_issues row + a gripe explain why `probe --from-log` could not
read the HF Trainer dict line.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. **Read job 205741 (arm F's three-part read).** Check the three result files exist under
   `expQ/textonly/ft_F_s42/eval/` (one per part, names carrying `_cml4096`, `_chunk_cml256`, `_k10`), each with
   1,500 rows judged, `judge_unparseable` 0, 0 `exceeds`, and the six eval-code md5s equal to job 204778's. Then
   pair with `scripts/paired_judge.py` against the adopted reads and put the three numbers in table 2. **No
   gate-1 claim yet** — S1 − F needs S1's read.
2. **Read job 205120 (arm S1 seed 42)** on the same health list as arm F (781 steps = 1 epoch, 0 NaN, config
   check 0 unexpected, last-10 loss below the run's first point), then launch its two-set read — the same
   three-part line, `-p gpu-be -x homer-[005-009] --requeue --time 5:00:00`.
3. **Keep 2 trainings in flight.** When 205120 ends, the free training slot goes to **arm F seed 43** (its
   seed-42 twin is healthy and the law allows the seed-43 half then), `-p gpu --time 11:00:00`, after
   `gpucap land a100 1` shows a free QOS slot. Arm S2 seed 43 waits until 205740 is healthy.
4. Two submissions per wake: prefer **one read + one training**, so a rung's score and the next rung's training
   advance together.
