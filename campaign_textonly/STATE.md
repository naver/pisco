# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 · 2026-12-25 21:45 · model claude-opus-5 · reason: the wait `job:205955,205740` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**The first deciding comparison is measured, at one seed, and it is enormous. Putting text pretraining in front
of the paper's question finetune is worth +33.5 points of answered MRQA questions and +41.5 points of answered
HotpotQA questions against the IDENTICAL finetune with no pretraining (1,500 paired questions each, p .000).
The no-pretraining rung answers 37.8 % / 29.3 %; with 5M chunks of text pretraining first, the same recipe
answers 71.3 % / 70.8 %. On plain text the question finetune alone does not build a working compressor. That
rung is also the best HotpotQA reading this project has on record (70.8 % against 67.5 %), and still sits
8.9 pt (MRQA) and 10.4 pt (HotpotQA) under the same decoder reading the text uncompressed, so nobody is near
the owner's 2-pt bar. The law makes no claim on one seed: the seed-43 twin is training. Nothing needs the
owner.**

**Settled**
- **GATE 1's FIRST DECIDING DIFFERENCE, seed 42 — S1 (text pretraining) − F (no pretraining), n 1,500 paired
  per set.** Chunked MRQA (the deciding read) **+33.5 pt** [+30.7, +36.4] McNemar p .000, 577 questions won /
  74 lost; HotpotQA at 10 paragraphs **+41.5 pt** [+38.7, +44.4] p .000, 687 / 64. The law's bar is +2 pt with
  the CI above 0 at BOTH seeds — cleared sixteen-fold at seed 42, seed 43 still owed. Backed by jobs 205741
  (arm F's read) and 205955 (arm S1's read); file `expQ/textonly/gate1/gate1_s42_S1_pairings.txt`.
- **Arm S1 seed 42 is READ. Job 205955, verdict `best`, NEW this wake.** COMPLETED 0:0 in **3:26:16** on
  homer-019 = **3.44 GPU-h**. Judge accuracy (Qwen3-8B rubric, cap 512, n 1,500 per part): **MRQA in 256-token
  chunks .7133**, **MRQA as one chunk .7180**, **HotpotQA at 10 paragraphs .7080**. Read health: 1,500 / 1,500
  rows judged on each part, `judge_unparseable` **0** on each, **0** `exceeds` in the log, mean answer length
  182 / 181 / 171 characters, **0 of 4,500** answers above 1,200 characters, slots per question 54.6 / 53.3 /
  177.3. The six eval-code md5s equal reference read 204778's, so the files pair with every adopted read.
- **Arm S1 seed 42 is the best HotpotQA text reading on record for this project** (reported, decides no gate):
  S1 − `ft_Tfull_s42` HotpotQA **+3.3 pt** [+0.9, +5.8] p .011 (211 won / 161 lost), bridge questions +4.9,
  comparison −3.0 (ns). On MRQA it is level with the page-trained models: vs `ft_Tfull_s42` −1.4 pt [−3.7,
  +1.0] p .270, vs `ft_D_s42` +1.3 pt [−1.3, +3.8] p .356. Against the July text-only waypoint: MRQA one chunk
  **+14.1 pt**, HotpotQA **+6.3 pt**, both p .000. Same file as above.
- **The read regime is NOT a confound — tested per question with a control, NEW this wake**
  (`expQ/textonly/gate1/chunk_regime_paired.txt`, answering the verifier's ask). Chunked minus one-chunk MRQA on
  the SAME model: arm F **+0.1 pt** [−0.9, +1.2] p .902 (34 won / 32 lost), arm S1 **−0.5 pt** [−1.9, +1.1]
  p .621 (70 / 77). The control the test must register, the July text-only model, gives **+8.8 pt** [+6.7,
  +10.9] p .000 (198 / 66) — the effect the law recorded. So the test can see an effect of that size and finds
  none on either rung.
- **Arm S2 seed 42 is trained and healthy — job 205740, verdict `best`, NEW this wake.** COMPLETED 0:0 in
  **8:45:32** on homer-007 = **8.76 GPU-h**. **781 / 781 steps = 99,936 rows seen = 1 epoch** at effective batch
  128, 40.24 s/it. Health: 0 NaN, 0 OOM, 0 traceback, config check **3 differences / 0 unexpected**, training
  loss falls 0.7603 → 0.5710 over its 15 logged points (train_loss 0.6166, grad-norm 0.031–0.043), model saved
  under `expQ/textonly/ft_S2_s42/model`. In-training 64-row eval (health only): loss 0.5834, Rouge-L 0.7861.
  **No score of arm S2 exists until its read lands** (job 206055, launched this wake).
  Correcting wake 5's wording: the three ladder rungs differ in the start weights **plus** the two dtype
  overrides the law's allow-list requires of any arm starting from `expQ/firstshot/D/model`
  (`model_config_overrides.torch_dtype=bfloat16`, `frozen_base_dtype=null`); all three config-check differences
  are on that allow-list (`expQ/textonly/ft_to_205740.out:17-21`).
- **Arm F seed 42 (no pretraining) is trained and READ** (wake 4/5, jobs 205119 / 205741, both `best`):
  MRQA chunked .3780, MRQA one chunk .3767, HotpotQA .2927; 8.64 + 3.45 GPU-h. It sits only 12.1 pt / 5.3 pt
  above the recorded floor (a compressed model on WRONG documents, .257 / .240, job 204875).
- **The law's one-line three-part read form works and costs ONE cell** for both sets and both MRQA regimes, at
  3.44–3.45 GPU-h (jobs 205741, 205955): three distinct files, none overwriting another.
- **The measured cost holds across three cells:** 39.7 (arm F) / 40.0 (arm S1) / 40.2 (arm S2) s/step against
  the smokes' 40.1. `--time 11:00:00` and 8.6–8.8 GPU-h per 100,000-row cell stand; `--time 5:00:00` stands for
  a three-part read.
- Gate 0 remains closed in full (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt and gives 0.000 on a
  self-pair, 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 % of HotpotQA's
  (job 204838), 0(c) build + answers pass (jobs 204967 / 205058), 0(d) the deciding chunked MRQA read registers
  **+2.7 pt [+0.9, +4.5]** (job 204966).
- **The law's written prediction is MARKED WRONG in CAMPAIGN.md this wake** (seed 42): it predicted arm F lands
  "3 to 8 pt under S1 on MRQA"; measured **33.5 pt** under on the deciding read and 41.5 pt under on HotpotQA,
  four to eight times the predicted gap. Kept in the law with the measurement, as the law requires.

**provisional: where arm F fails** (chunked MRQA by source, 250 questions each, one seed, no replicate yet):
DuoRC **.096** and RACE **.160** — the two sources that need the passage — against TextbookQA **.712** and
BioASQ **.660**, where the decoder can answer from its own knowledge. Arm S1 repairs exactly those sources
(DuoRC .552, RACE .528, RelationExtraction .864), and the S1 − F gain is largest there (+45.6, +36.8, +48.4 pt)
and smallest on TextbookQA (+8.8). Consistent with "with no pretraining the slots carry little of the passage",
but arm F has no floor read of its own (the law funds one only for gate 3's reference cell) and the claim needs
seed 43.

**Open, and running** (3 cells; 2 of 2 submissions used this wake)
- **Arm F seed 43 — job 205956, RUNNING on homer-019 since 16:49**, 5 h into ≈ 8.7. The replicate of the
  no-pretraining rung. Ends ≈ 01:35.
- **The three-part read of arm S2 seed 42 — job 206055, launched this wake**, `-p gpu-be -x homer-[005-009]
  --requeue --time 5:00:00`, `MNT=512 PX=1003520`. Identical to 205741 / 205955 in every setting but the model
  path. **It carries gate 1's SECOND deciding difference, S2 − S1 at seed 42.** Expect ≈ 3.5 GPU-h.
- **Arm S1 seed 43 — job 206056, launched this wake**, `ft_to.sbatch S1 43`, `-p gpu --time 11:00:00`,
  781 steps. With arm F seed 43 it completes gate 1's first difference at both seeds.
- Trainings in flight **2 of CAMP_MAX_TRAIN=2** (205956, 206056).

**Not started:** the reads of F s43 and S1 s43, arm S2 at seed 43 and its read, round 2 (Z28, L × 2 seeds),
round 3 (Z500, behind the owner checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 21:45 | progress | note |
|---|---|---|---|---|---|
| 205119 | R1 arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h; `expQ/textonly/ft_F_s42/model` |
| 205741 | R1 read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | R1 arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h; `expQ/textonly/ft_S1_s42/model` |
| 205740 | **R1 arm S2 seed 42**, full cell | **ended COMPLETED 0:0, `best`** | 8:45:32 | 781 / 781 steps | 8.76 GPU-h; `expQ/textonly/ft_S2_s42/model` |
| 205955 | **R1 read of arm S1 seed 42** (3 parts) | **ended COMPLETED 0:0, `best`** | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; **.7133 / .7180 / .7080** |
| 205956 | R1 arm F seed 43, full cell | RUNNING homer-019 | 5:00 | ≈ 448 / 781 steps | `-p gpu --time 11:00:00`, ends ≈ 01:35 |
| 206055 | **R1 read of arm S2 seed 42** (3 parts) | **launched this wake**, RUNNING | 0:04 | 0 / 3 parts | `-p gpu-be --time 5:00:00` |
| 206056 | **R1 arm S1 seed 43**, full cell | **launched this wake**, RUNNING | 0:04 | 0 / 781 steps | `-p gpu --time 11:00:00` |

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
| F no pretraining, s42 | trained and READ: .3780 / .3767 / .2927 | nothing more at this seed |
| F no pretraining, s43 | **training (205956), ≈ 448 / 781** | health list, then its three-part read |
| S1 text pretraining, s42 | **trained and READ: .7133 / .7180 / .7080** | nothing more at this seed |
| S1 text pretraining, s43 | **training (206056), launched this wake** | health list, then its read; with F s43 it closes gate 1's first difference at both seeds |
| S2 page pretraining, s42 | trained and healthy, **read running (206055)** | when it ends: health list on the 3 files, then pair **S2 − S1** = gate 1's second deciding difference at seed 42 |
| S2 page pretraining, s43 | not started | next free training slot after 205956 or 206056 ends |
| Z28 28,000 rows · L lr 2e-5 | not started (round 2) | after round 1's reads |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h. The law says recommend option (i), 500,000 rows from `expQ/firstshot/D/model`, only if gate 1 put arm F inside ±2 pt of S1 — it did not (33.5 pt apart at seed 42), so the recommendation will be option (ii), the paper's recipe at the paper's size, unless seed 43 overturns it |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**; the other ✗ lines in the brief belong to siblings.
- Spend: **34.0 of 185 GPU-h** on finished cells (204966 0.38 + 204967 0.29 + 205059 0.30 + 205058 0.09 +
  205119 8.64 + 205120 8.67 + 205741 3.45 + 205740 8.76 + 205955 3.44); about **20.9 more in flight**
  (205956 ≈ 8.7, 206055 ≈ 3.5, 206056 ≈ 8.7). **Cells 12 of 30.**
- Submissions this wake: **2 of 2** allowed. Trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 10 free node(s)`, gpu QOS 6 of 8 used; the
  training went to `gpu`, the read to `gpu-be`, as the law requires.
- Disk 937 G free (floor 200 G).
- Deliverable `docs/textonly_reference.md` rewritten whole: gate 1's first deciding table, the per-source
  breakdown, the read-regime test with its control, arm S1's six reported pairings, the gap-to-uncompressed
  columns, the three rungs' training health. `expmon display --exp textonly` refreshed (12 runs).

**Headroom — cells, not GPU-hours, are the binding budget.** 18 cells left of 30. Corrected count (wake 5's
arithmetic contradicted itself): what remains is **5 trainings** (S2 s43, Z28 × 2 seeds, L × 2 seeds)
+ **7 reads** (F s43, S1 s43, S2 s43, Z28 × 2, L × 2) = 12 cells for rounds 1–2, plus **4** for round 3
(Z500 × 2 trainings + 2 reads) = **16 cells**, landing at 28 of 30 with two cells of margin. One relaunch is
affordable, two are not. If round 2 needs more, the law must be tightened (fewer rungs) or the owner asked to
raise `CAMP_MAX_CELLS` — not a wake's edit.

**Known expmon limits hit this wake:** (1) `expmon results textonly` still prints only `env: 'pixi': No such
file or directory` under cron, so `expmon display` renders an empty results table (the Runs table carries the
grid) — gripe `a95163a1`, already +1'd. (2) `expmon launch --note "<intent>"` prints the usage block and
submits nothing, with no line naming the flag — logged as a +1 of gripe `170bc90d` and added to
known_issues.md; the intent note needs the jobid, so it can only be written after the launch.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. **Read job 206055 (arm S2 seed 42's three-part read).** Health list first: three files under
   `expQ/textonly/ft_S2_s42/eval/` (`_cml4096`, `_chunk_cml256`, `_k10`), 1,500 rows judged each,
   `judge_unparseable` 0, 0 `exceeds` in the log, six md5s equal to 204778's. Then **pair S2 − S1** on all three
   parts — gate 1's second deciding difference at seed 42 — and S2 − F as a reported row.
2. **Health-list job 205956 (arm F seed 43)** when it ends (781 steps = 1 epoch, 0 NaN, config check
   0 unexpected, last-10 loss below the run's own first point), then launch its three-part read.
3. **Keep 2 trainings in flight.** The slot freed by 205956 goes to **arm S2 seed 43**, `-p gpu
   --time 11:00:00`, after `gpucap land a100 1`.
4. Two submissions per wake: prefer **one read + one training**, so a rung's score and the next rung's training
   advance together. Reads go on `gpu-be`, full cells never do.
