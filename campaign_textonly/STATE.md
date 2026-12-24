# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 · 2026-12-25 03:34 · model claude-opus-5 · reason: the wait `job:205058,205059` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**GATE 0 PASSES IN FULL. Round 1 has started: the first two rungs of the ladder are training.**

**Settled**
- **Gate 0(a), the stopper, PASSES** (CPU, 0 GPU-h, no job, git b793a96). Paired per question at n 1,500 each, on
  files already on disk: extra-text-rows finetune − default finetune on HotpotQA re-derives **+9.7 pt** (seed 42)
  and **+9.1 pt** (seed 43) against the recorded +9.7 / +9.1 (difference 0.0, tolerance ±0.1); a file paired with
  itself gives **+0.000** with 0 discordant questions; uncompressed decoder − default finetune recovers **+9.5 pt**
  on MRQA (bar ≥ +5) and **+23.4 pt** on HotpotQA (bar ≥ +10). `expQ/textonly/gate0/instrument.txt`.
- **Gate 0(b) PASSES — job 204838 (adopted, `best`).** The published finetune set `maxoul/pisco_finetuning_data`
  holds **453,023 rows / 432,516 distinct questions**; the share of a deciding set's 1,500 questions it also
  contains is MRQA **0.13 %** (2 questions) at 28,000 / 100,000 / the whole set, HotpotQA **0.00 %**, long-text
  repeat set **0.00 %**. Bar 1 % to record as a limit, 10 % to stop: both clear, so training runs on the set as
  published and the overlap is a stated limit. `expQ/textonly/cpu_204838.out`, RESULT worst_deciding_share=0.0013.
- **Gate 0(c) PASSES, both halves — the no-pretraining path is alive.**
  *Build* (job 204967, `best`): `ft_to.sbatch F 42 20` builds a NEW model from the config with no start
  checkpoint, **20 / 20 steps = 2,560 rows seen** at effective batch 128, mean training loss **1.446** finite,
  0 NaN, 0 OOM, 0 traceback, config check **14 differences / 0 unexpected**, model saved, identity check passes on
  **all 11** architecture keys against `expQ/archq3/pt_text_5M_spread/model/config.json`. 0.29 GPU-h.
  *Answers* (job 205058, `best`, NEW this wake): the 50-row `LIMIT` read of that smoke model on MRQA returns
  **50 / 50 = 100.0 % non-empty answers** against the bar of **≥ 90 %**; 50 / 50 judged, judge_unparseable 0,
  0 `exceeds` in the log, answers 39–558 characters (mean 202.6), 0 near the 512-token cap, 30.4 slots per
  question, longest decoder prompt 107 tokens. COMPLETED 0:0 in 5:35 on homer-010 = **0.09 GPU-h**. Its judge
  score is not quoted (50 BioASQ rows, law CAMPAIGN.md:48). Counts saved to
  `expQ/textonly/gate0/gate0c_answer_half.txt`.
- **Gate 0(d) REGISTERS — job 204966 (`best`).** The read that decides the MRQA column (256-token chunks,
  `CML=256 CHUNK=1`, MNT=512, PX=1003520) sees a known training difference: extra-text-rows finetune **.7273**
  against the default finetune **.7013** already on disk (job 204868), paired n 1,500 = **+2.7 pt [+0.9, +4.5]**,
  McNemar p .005, 116 won / 76 lost. The interval is wholly above 0, so **gates 1 and 2 read MRQA as the law
  writes** and no owner question is needed. `expQ/textonly/gate0/gate0d_chunked_mrqa.txt`.
- **Arm S1's 20-step build smoke PASSES — job 205059 (`best`, NEW this wake).** `ft_to.sbatch S1 42 20` from
  `expQ/archq3/pt_text_5M_spread/model`, the one start path this launcher had never loaded: **20 / 20 steps =
  2,560 rows seen**, mean training loss **1.364** finite, 0 NaN, 0 OOM, 0 traceback, config check **2 differences
  / 0 unexpected** (`hf_training.max_steps` and `model_name_or_path`, both on the allow-list), model saved.
  COMPLETED 0:0 in 17:44 on homer-010 = **0.30 GPU-h**, MaxRSS 6.6 GiB.
- **Measured cost of a full rung: 40.1 s per optimiser step** at effective batch 128 (job 204967 steps 2–20;
  job 205059's steady-state rate 39.8 s/step agrees), against the law's 41.5 s/step projection. So one
  100,000-row cell = 781 steps = **8.7 GPU-h** and its `--time` = 40.1 × 781 × 1.25 = 10:52 → **11:00:00**.
  CAMPAIGN.md:38 now carries this measured number in place of the projection.
- **The read path still matches the reference job 204778.** Job 205058 reprinted `eval_mm_4b b46cb720`,
  `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` unchanged; the two launcher md5s are
  `eval_seq a0a2a212` / `eval_mnt 900ddc3e` on disk, and `scripts/paired_judge.py b1b5135d` is carried in each
  pairing file's header (it is a CPU tool no eval job runs).
- **The repeat set is 2,246 rows, not 1,500.** `eval_data/longdoc_text_1500` holds **2,246 rows = 650 distinct
  long-text questions** over 4 length buckets (4k / 8k / 16k / 32k tokens), `stats.json`. CAMPAIGN.md:77 is
  corrected and marked; a PROMISING repeat states n = 2,246 pairs.

**Open, and running** (round 1, launched this wake, 2 of 2 submissions used)
- **Arm F seed 42 — job 205119, RUNNING on homer-009 since 03:38.** The paper's finetune with NO pretraining:
  a new model built from the config, 100,000 rows = **781 steps = 1 epoch** at effective batch 128, lr 1e-4,
  CML 256 / DML 512. `-p gpu --time 11:00:00`, projected 8.7 GPU-h, expected to end about **12:30 today**.
- **Arm S1 seed 42 — job 205120, PENDING on `gpu` for `QOSMaxJobsPerUserLimit`.** Text pretraining + the same
  finetune; the ONLY difference to arm F is the start weights (`expQ/archq3/pt_text_5M_spread/model`). Same
  781 steps, same `--time 11:00:00`. It starts when one of this account's 8 `gpu` GPU slots frees — normal, not
  a jam, and it costs nothing while queued.

**Not started:** arm S2 (and its own 20-step smoke), the seed-43 halves of F / S1 / S2, every read of a trained
cell, round 2 (Z28, L) and round 3 (Z500, behind the owner checkpoint).

## Owned jobs (jobid | arm | state | elapsed | step/total | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205119 | **R1 arm F seed 42**, full cell | RUNNING homer-009 | 0:01 at 03:39 | 0 / 781 steps | `-p gpu --time 11:00:00 --mem 80G`; no mid-run checkpoint exists (see risk below) |
| 205120 | **R1 arm S1 seed 42**, full cell | PENDING (QOSMaxJobsPerUserLimit) | 0:00 | 0 / 781 steps | same line; waits for a free `gpu` QOS slot of the 8 this account may run |

**Risk recorded this wake (new known_issues row).** These 781-step cells write **no intermediate
`checkpoint-N`**: the pinned July recipe saves every 1,000 steps, so the first save is the final model. A
preemption or a wall-time miss loses the whole 8.7 GPU-h cell and the pre-authorised "relaunch, it resumes"
action has nothing to resume from. Hence `-p gpu` (not preemptible `gpu-be`) for every full F / S1 / S2 / Z28 / L
cell, with 25 % wall-time headroom. Only Z500 (3,539 steps, save_steps 500) can resume. CAMPAIGN.md:38 tightened.

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** — the overlap count of gate 0(b), verdict `best`.
- **204840 / 204844** — the pisco chat's 10-step build smokes of arms F and S2, both exit 0, config check
  0 unexpected, model saved. Evidence, not a substitute for the law's 20-step smoke.
- **204855** — the 50-row `LIMIT` read of the 10-step arm-F smoke: 50 / 50 judged, 0 unparseable.
- **204778 / 204871 / 204868 / 204696 / 204874 / 204875** — the reference reads and the floors the law adopts.
  Recorded, never re-run.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **(a) (b) (c) (d) all PASS — gate 0 closed** | nothing; it is done |
| F no pretraining, seed 42 | **training (205119)** | at the end: health (781 steps, 0 NaN, loss below its own first logged point, config check 0 unexpected), then its two-set read |
| S1 text pretraining, seed 42 | **queued (205120)** | same |
| S2 page pretraining | not started | needs its own 20-step smoke first; launch when a training slot frees |
| F / S1 / S2 seed 43 | not started | after each seed-42 twin is healthy (law: seed 42 first) |
| Z28 28,000 rows · L lr 2e-5 | not started (round 2) | after round 1 |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign** (the ✗ line in the brief belongs to another campaign).
- Spend: **1.06 of 185 GPU-h** used (204966 0.38 + 204967 0.29 + 205059 0.30 + 205058 0.09); **17.4 more in
  flight** (two 8.7 GPU-h cells). Cells used: **6 of 30**.
- Submissions this wake: **2 of 2** allowed, both full trainings; trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` showed `gpu = 8 (you use 7, 1 free)` and 1 free A100 on homer-008,
  so one cell started at once and the second queued as designed.
- Disk 1.22 T free (floor 200 G).
- Deliverable `docs/textonly_reference.md` rewritten: gate 0's table complete with its PASS row and the answer
  count, arms F and S1 shown training. `expmon display --exp textonly` refreshed (6 runs).

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. Read job 205119 (arm F seed 42) and 205120 (arm S1 seed 42) when they end: **781 / 781 steps = 99,936 rows =
   1 epoch**, 0 NaN in the 15 logged loss points, 0 OOM, 0 traceback, config check 0 unexpected, and the last-10
   training loss below the run's own first logged point (arm F starts from a random connector — a run whose loss
   never falls below its first point is `closed "collapse"`).
2. Launch within the 2-submission cap, keeping 2 trainings in flight: arm S2's 20-step smoke plus the next full
   cell (arm S2 seed 42, or the seed-43 twin of whichever rung finished healthy first). A full cell goes to
   `-p gpu` only, after `gpucap land a100 1` shows a free QOS slot.
3. Reads come after a rung's seed-42 cell is healthy: one `scripts/longdoc/eval_seq.sbatch` job per model
   carrying all three parts (`CML=4096` MRQA, `CML=256 CHUNK=1` MRQA, `TOPK=10` HotpotQA),
   `-p gpu-be --exclude='homer-[005-009]'`, `--env MNT=512 --env PX=1003520`, ≈ 1.05 GPU-h, and it adds no cell.
