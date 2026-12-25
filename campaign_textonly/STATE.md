# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 5 · 2026-12-25 16:45 · model claude-opus-5 · reason: the wait `job:205120,205741` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**The campaign has its first scores. The rung with NO pretraining — the paper's finetune alone, one full epoch
over 99,936 question rows — answers 37.8 % of MRQA questions and 29.3 % of HotpotQA questions, against 80.7 %
and 81.2 % for the same decoder reading the text uncompressed. It sits only 12.1 pt / 5.3 pt above the recorded
floor (what a compressed model scores when its slots hold the WRONG documents). This is ONE arm at ONE seed and
closes no gate: the deciding comparison, text pretraining minus no pretraining, needs arm S1's read (launched
this wake) and both seeds. Nothing needs the owner.**

**Settled**
- **Arm F seed 42 (no pretraining) is READ — the campaign's first scores. Job 205741, verdict `best`, NEW this
  wake.** COMPLETED 0:0 in **3:27:15** on homer-019 = **3.45 GPU-h**. Judge accuracy (Qwen3-8B rubric, cap 512,
  n 1,500 per part): **MRQA in 256-token chunks (the deciding read) .3780**, **MRQA as one chunk .3767**,
  **HotpotQA at 10 paragraphs .2927**. Read health: 1,500 / 1,500 rows judged on each of the three parts,
  `judge_unparseable` **0** on each, **0** `exceeds` in the log, mean answer length 202 / 205 / 188 characters,
  **0 of 4,500** answers above 1,200 characters.
- **The law's one-line three-part read form works** — first use. All three parts of 205741 wrote distinct files
  under `expQ/textonly/ft_F_s42/eval/` (`_cml4096`, `_chunk_cml256`, `_k10`); none overwrote another. It costs
  ONE cell for both sets and both MRQA regimes, at 3.45 GPU-h.
- **The six eval-code md5s of job 205741 are identical to the reference read 204778's** (eval_seq a0a2a212,
  eval_mnt 900ddc3e, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, model.py 2a1cc007),
  and the pairing file carries paired_judge b1b5135d. Arm F's files pair with every adopted read.
- **Arm F's reported pairings** (`expQ/textonly/gate1/armF_s42_pairings.txt`, n 1,500 each, these decide no
  gate): vs `ft_D_s42` on chunked MRQA **−32.3 pt** [−35.0, −29.6] p .000 (61 won / 545 lost); vs the July
  text-only model on one-chunk MRQA **−20.0 pt** [−22.7, −17.1]; vs it on HotpotQA **−35.2 pt** [−38.2, −32.3]
  (bridge −42.9, comparison −4.6 not significant).
- **NEW MEASUREMENT — the chunk-length mismatch is not what holds arm F down.** Arm F reads the SAME both ways:
  .3767 as one chunk vs .3780 in 256-token chunks (**+0.1 pt**). The July text-only model loses 8.8 pt on the
  one-chunk read (.577 vs .665) and today's default page finetune is flat too (.712 / .701). So arm F's score is
  not a read artefact, and the law's "Read condition" costs arm F nothing.
- **Arm S1 seed 42 (text pretraining) is trained and healthy — job 205120, verdict `best`, NEW this wake.**
  COMPLETED 0:0 in **8:40:21** on homer-013 = **8.67 GPU-h** (projection 8.7). **781 / 781 steps = 99,936 rows
  seen = 1 epoch** at effective batch 128, lr 1e-4, CML 256 / DML 512, start `expQ/archq3/pt_text_5M_spread/model`.
  Health: 0 NaN, 0 OOM, 0 traceback, config check **1 difference / 0 unexpected** (`expQ/textonly/ft_to_205120.out:18`),
  model saved under `expQ/textonly/ft_S1_s42/model`, MaxRSS 6.5 GiB of the 80 G asked. Training loss falls
  **0.774 → 0.577** over its 15 logged points (final mean 0.625, grad-norm 0.036–0.054), i.e. below its own first
  point, so the law's `closed "collapse"` case does not apply. In-training 64-row eval (health only, decides
  nothing): loss 0.579, Rouge-L 0.789. **No score of arm S1 exists until its read lands.**
- **The measured cost holds across cells:** 39.7 s/step (arm F) and 40.0 s/step (arm S1) against the 40.1 s/step
  of the smokes. `--time 11:00:00` and 8.6–8.7 GPU-h per 100,000-row cell stand. A three-part read is 3.45 GPU-h,
  so `--time 5:00:00` stands for reads.
- Gate 0 remains closed in full (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt and gives 0.000 on a
  self-pair, 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 % of HotpotQA's
  (job 204838), 0(c) build + answers pass (jobs 204967 / 205058), 0(d) the deciding chunked MRQA read registers
  **+2.7 pt [+0.9, +4.5]** (job 204966).

**provisional: where arm F fails** (chunked MRQA by source, 250 questions each, one seed, no replicate yet):
DuoRC **.096** and RACE **.160** — the two sources that need the passage — against TextbookQA **.712** and
BioASQ **.660**, where the decoder can answer from its own knowledge. Read with the floor (a compressed model on
WRONG documents scores .257 MRQA / .240 HotpotQA, job 204875, measured on `ft_D_s42` not on arm F), this is
consistent with "after one epoch with no pretraining the slots carry little of the passage". It is **not**
settled: arm F has no floor read of its own (the law funds one only for gate 3's reference cell) and the claim
needs seed 43.

**Open, and running** (4 cells; 2 of 2 submissions used this wake)
- **Arm S2 seed 42 — job 205740, RUNNING on homer-007 since 12:46**, 4 h into ≈ 8.7. Page pretraining
  (`expQ/firstshot/D/model`) + the same finetune; the ONLY difference to F and S1 is the start weights. Ends ≈ 21:30.
- **The three-part read of arm S1 seed 42 — job 205955, launched this wake**, `-p gpu-be -x homer-[005-009]
  --requeue --time 5:00:00`, `MNT=512 PX=1003520`. Identical to 205741 in every setting but the model path.
  Expect ≈ 3.5 GPU-h. **This read gives gate 1 its first deciding difference, S1 − F at seed 42.**
- **Arm F seed 43 — job 205956, launched this wake**, `ft_to.sbatch F 43`, `-p gpu --time 11:00:00`, 781 steps.
  The replicate of the no-pretraining rung; the law makes no claim on one seed.
- Trainings in flight **2 of CAMP_MAX_TRAIN=2** (205740, 205956).

**Not started:** the read of S2 s42, arms S1 / S2 at seed 43 and their reads, round 2 (Z28, L × 2 seeds),
round 3 (Z500, behind the owner checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 16:45 | progress | note |
|---|---|---|---|---|---|
| 205119 | R1 arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h; `expQ/textonly/ft_F_s42/model` |
| 205741 | **R1 read of arm F seed 42** (3 parts) | **ended COMPLETED 0:0, `best`** | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | **R1 arm S1 seed 42**, full cell | **ended COMPLETED 0:0, `best`** | 8:40:21 | 781 / 781 steps | 8.67 GPU-h; `expQ/textonly/ft_S1_s42/model` |
| 205740 | R1 arm S2 seed 42, full cell | RUNNING homer-007 | 3:58 | ≈ 355 / 781 steps | `-p gpu --time 11:00:00`, ends ≈ 21:30 |
| 205955 | **R1 read of arm S1 seed 42** (3 parts) | launched this wake | 0:00 | 0 / 3 parts | `-p gpu-be --time 5:00:00` |
| 205956 | **R1 arm F seed 43**, full cell | launched this wake | 0:00 | 0 / 781 steps | `-p gpu --time 11:00:00` |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** — the overlap count of gate 0(b), verdict `best`.
- **204840 / 204844** — the pisco chat's 10-step build smokes of arms F and S2 (exit 0, config check
  0 unexpected, model saved). They ran the pre-commit launcher draft `a63f0629`, not today's `b3aefe9b`.
- **204832–204837** — the pisco chat's CPU config resolutions of arms S2 / Z28 / L / Z500 / F-s43, all `0 unexpected`.
- **204855** — the 50-row `LIMIT` read of the 10-step arm-F smoke.
- **204778 / 204871 / 204868 / 204696 / 204874 / 204875** — the reference reads and the floors the law adopts.
  Recorded, never re-run.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 | **trained and READ: .3780 / .3767 / .2927** | nothing more at this seed |
| F no pretraining, s43 | **training (205956)** | health list, then its three-part read |
| S1 text pretraining, s42 | **trained, read running (205955)** | when it ends: health list on the 3 files, then pair S1 − F = **gate 1's first deciding difference at seed 42** |
| S1 text pretraining, s43 | not started | next free training slot after 205740 or 205956 ends |
| S2 page pretraining, s42 | training (205740), ≈ 355 / 781 | health list at the end, then its read |
| S2 page pretraining, s43 | not started | after S2 s42 is healthy |
| Z28 28,000 rows · L lr 2e-5 | not started (round 2) | after round 1's reads |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h |

## The law's written prediction — on track to be WRONG, not yet marked
`CAMPAIGN.md` "The wake owns the science" predicted *"at 100,000 rows arm F (no pretraining, random connector)
lands 3 to 8 pt under S1 on MRQA"*. Arm F is at **.378** chunked MRQA, below the no-finetune text-pretrained
model's **.674** and the July text-only model's **.665**, so a 3-to-8 pt gap is already implausible. The
prediction is **kept and will be marked wrong in the law by the wake that reads job 205955**, not before — S1's
own number is what decides it, and no claim is made on one seed.

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**; the other ✗ lines in the brief belong to siblings.
- Spend: **21.8 of 185 GPU-h** on finished cells (204966 0.38 + 204967 0.29 + 205059 0.30 + 205058 0.09 +
  205119 8.64 + 205120 8.67 + 205741 3.45); about **20.9 more in flight** (205740 ≈ 8.7, 205955 ≈ 3.5,
  205956 ≈ 8.7). **Cells 10 of 30.**
- Submissions this wake: **2 of 2** allowed. Trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 3 free node(s)`, gpu QOS 5 of 8 used; the
  training went to `gpu`, the read to `gpu-be`.
- Disk 988 G free (floor 200 G).
- Deliverable `docs/textonly_reference.md` rewritten whole: arm F's three scores, its pairing table, its
  per-source breakdown, the floor rows, the gap-to-uncompressed columns for both sets, the two trained rungs'
  health. `expmon display --exp textonly` refreshed (10 runs).

**Headroom — cells, not GPU-hours, are the binding budget.** 20 cells left of 30. The remaining plan needs
5 trainings (S1 s43, S2 s43, Z28 × 2, L × 2 = 6) + 9 reads + Z500 × 2 with 2 reads = **19 cells**. It fits with
ONE cell of margin, so a single relaunch or extra smoke breaks it. If round 2 needs more, the law must be
tightened (fewer rungs) or the owner asked to raise `CAMP_MAX_CELLS` — not a wake's edit.

**Known expmon limit hit this wake:** `expmon results textonly` prints only `env: 'pixi': No such file or
directory` under cron, so `expmon display` renders an empty results table (the Runs table still carries the
grid). Already open as gripe `a95163a1`; this wake added the cause and two fixes as a +1 (`d5cf9e93`).

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. **Read job 205955 (arm S1 seed 42's three-part read).** Health list first: three files under
   `expQ/textonly/ft_S1_s42/eval/` (`_cml4096`, `_chunk_cml256`, `_k10`), 1,500 rows judged each,
   `judge_unparseable` 0, 0 `exceeds` in the log, six md5s equal to 204778's. Then **pair S1 − F with
   `scripts/paired_judge.py` on all three parts** — gate 1's first deciding difference at seed 42 — and mark the
   law's written prediction right or wrong.
2. **Read job 205740 (arm S2 seed 42)** on the training health list (781 steps = 1 epoch, 0 NaN, config check
   0 unexpected, last-10 loss below the run's first point), and **205956 (arm F seed 43)** when it ends.
3. **Keep 2 trainings in flight.** The free slot goes to **arm S1 seed 43** (its seed-42 twin is healthy), then
   arm S2 seed 43, `-p gpu --time 11:00:00`, after `gpucap land a100 1`.
4. Two submissions per wake: prefer **one read + one training**, so a rung's score and the next rung's training
   advance together.
