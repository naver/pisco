# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 · 2026-12-26 02:20 · model claude-opus-5 · reason: the wait `job:205956,206055` ended · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**Both of gate 1's deciding comparisons are now measured at seed 42, and they say opposite things. Putting any
pretraining in front of the paper's question finetune is worth +33.5 points of answered MRQA questions and
+41.5 points of answered HotpotQA questions (1,500 paired questions each, p .000): with no pretraining the same
recipe answers 37.8 % / 29.3 %, with pretraining 71.3 % / 70.8 %. But swapping the text pretraining for the
page-image pretraining the project already uses is worth +0.4 and +0.5 points — nothing the instrument can
resolve. So on plain text, pretraining is the step that makes compression work at all, and which pretraining it
was stops mattering once the question finetune has run. The law predicted exactly this second result, and it is
the first of the campaign's two written predictions to come out right. Separately, the gap to the uncompressed
decoder is now measured question by question instead of as a difference of averages (the verifier's ask):
7.7 to 10.4 points, every confidence interval above zero, so the owner's 2-pt good-enough bar is met by no rung.
Everything is one seed; three seed-43 cells are in flight. Nothing needs the owner.**

**Settled**
- **GATE 1's SECOND DECIDING DIFFERENCE, seed 42 — S2 (page pretraining) − S1 (text pretraining), n 1,500
  paired per set, NEW this wake.** Chunked MRQA (the deciding read) **+0.4 pt** [−1.3, +2.1] McNemar p .705,
  90 questions won / 84 lost; HotpotQA at 10 paragraphs **+0.5 pt** [−1.3, +2.2] p .646, 89 / 82. Both inside
  the law's ±2 pt band → **"no difference registered at n 1,500"** at this seed (never "equal": ±2 pt is inside
  HotpotQA's own half-width). No question source moves beyond ±1.6 pt. Backed by jobs 205740 + 206055 against
  205120 + 205955; file `expQ/textonly/gate1/gate1_s42_S2_pairings.txt`.
- **Arm S2 seed 42 is READ. Job 206055, verdict `best`, NEW this wake.** COMPLETED 0:0 in **3:13:12** on
  homer-010 = **3.22 GPU-h**. Judge accuracy (Qwen3-8B rubric, cap 512, n 1,500 per part): **MRQA in 256-token
  chunks .7173**, **MRQA as one chunk .7300**, **HotpotQA at 10 paragraphs .7127**. Read health: 1,500 / 1,500
  rows judged on each part, `judge_unparseable` **0** on each, **0** `exceeds` in the log, mean answer length
  178 / 179 / 171 characters, **0 of 4,500** answers above 1,200 (max 704 / 758 / 633), slots per question
  53.3 / 54.6 / 177.3. The five eval-code md5s it printed equal reference read 204778's, so the files pair with
  every adopted read.
- **Arm F seed 43 is trained and healthy — job 205956, verdict `best`, NEW this wake.** COMPLETED 0:0 in
  **8:54:19** on homer-019 = **8.91 GPU-h**. **781 / 781 steps = 99,936 rows seen = 1 epoch** at effective batch
  128, 40.76 s/it. Health: 0 NaN, 0 OOM, 0 traceback, config check **14 differences / 0 unexpected** (all on the
  law's allow-list, `model.init_args` included as arm F requires), training loss falls 1.408 → 1.185 over its
  15 logged points (train_loss 1.266, grad-norm 0.016–0.027), model saved under `expQ/textonly/ft_F_s43/model`.
  It reproduces the seed-42 twin's training signature to within 0.004 of final loss (1.266 vs 1.270).
  **No score of arm F seed 43 exists until its read lands** (job 206225, launched this wake).
- **The gap to the uncompressed decoder is PAIRED, not a difference of averages — NEW this wake, answering the
  verifier's downgrade** (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`, n 1,500 paired per row, all
  McNemar p .000). Uncompressed − S1 seed 42: chunked MRQA **+9.3 pt** [+7.1, +11.7] (225 won / 85 lost), one
  chunk **+8.9** [+6.7, +11.2], HotpotQA **+10.4** [+8.1, +12.7]. Uncompressed − S2 seed 42: chunked MRQA
  **+8.9 pt** [+6.7, +11.2], one chunk **+7.7** [+5.6, +9.9], HotpotQA **+9.9** [+7.5, +12.3]. No interval
  touches zero, so the owner's 2-pt bar is missed by every rung at this seed.
- **GATE 1's FIRST DECIDING DIFFERENCE, seed 42 — S1 − F** (wake 6, unchanged): chunked MRQA **+33.5 pt**
  [+30.7, +36.4] p .000, 577 / 74; HotpotQA **+41.5 pt** [+38.7, +44.4] p .000, 687 / 64. Jobs 205741 + 205955,
  file `expQ/textonly/gate1/gate1_s42_S1_pairings.txt`. The same comparison with arm S2 in place of S1 gives
  **+33.9 pt** [+31.1, +36.7] and **+42.0 pt** [+39.1, +44.9] — within 0.5 pt, as expected if the two
  pretrainings are interchangeable here.
- **Both 100,000-row rungs beat the project's previous best text model on HotpotQA** (reported, decides no
  gate): S2 − `ft_Tfull_s42` **+3.8 pt** [+1.3, +6.4] p .004 (222 / 165) and S1 − `ft_Tfull_s42` **+3.3 pt**
  [+0.9, +5.8] p .011 (211 / 161). On chunked MRQA both are level with the page-trained models: S2 −
  `ft_Tfull_s42` −1.0 pt p .450, S2 − `ft_D_s42` +1.7 pt p .221, S1 likewise (−1.4 / +1.3, both ns).
- **The read regime is NOT a confound** (wake 6, with its control): chunked minus one-chunk MRQA on the same
  model is +0.1 pt (arm F, p .902) and −0.5 pt (arm S1, p .621), while the control the test must register — the
  July text-only model — gives +8.8 pt [+6.7, +10.9] p .000. File `expQ/textonly/gate1/chunk_regime_paired.txt`.
- **The measured cost holds across four cells:** 39.7 (F s42) / 40.0 (S1 s42) / 40.2 (S2 s42) / 40.8 (F s43)
  s/step against the smokes' 40.1. `--time 11:00:00` and 8.6–8.9 GPU-h per 100,000-row cell stand; a three-part
  read measured 3.22–3.45 GPU-h, so `--time 5:00:00` stands.
- Gate 0 remains closed in full (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt and gives 0.000 on a
  self-pair, 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 % of HotpotQA's
  (job 204838), 0(c) build + answers pass (jobs 204967 / 205058), 0(d) the deciding chunked MRQA read registers
  **+2.7 pt [+0.9, +4.5]** (job 204966).
- **The law's second written prediction is MARKED CONFIRMED in CAMPAIGN.md this wake** (seed 42): it predicted
  "S2 − S1 is inside ±2 pt on both sets at both seeds"; measured +0.4 and +0.5 pt. Its first prediction stays
  marked WRONG (it predicted arm F would land 3 to 8 pt under S1; measured 33.5 pt under).

**provisional: where arm F fails** (chunked MRQA by source, 250 questions each, one seed, no replicate read
yet): DuoRC **.096** and RACE **.160** — the two sources that need the passage — against TextbookQA **.712** and
BioASQ **.660**, where the decoder can answer from its own knowledge. Arms S1 and S2 repair exactly those
sources (DuoRC .552 / .568, RACE .528 / .532, RelationExtraction .864 / .868). Consistent with "with no
pretraining the slots carry little of the passage", but arm F has no floor read of its own (the law funds one
only for gate 3's reference cell) and the claim needs arm F seed 43's read, which is running.

**Open, and running** (3 cells; 2 of 2 submissions used this wake)
- **The three-part read of arm F seed 43 — job 206225, launched this wake**, RUNNING on homer-010,
  `-p gpu-be -x homer-[005-009] --requeue --time 5:00:00`, `MNT=512 PX=1003520`. Identical to reads 205741 /
  205955 / 206055 in every setting but the model path. **With the owed S1 s43 read it closes gate 1's FIRST
  deciding difference at both seeds.** Expect ≈ 3.3 GPU-h.
- **Arm S1 seed 43 — job 206056, RUNNING on homer-006 since 21:42**, 4.5 h into ≈ 8.7, ends ≈ 06:25.
- **Arm S2 seed 43 — job 206228, launched this wake**, RUNNING on homer-006, `ft_to.sbatch S2 43`, `-p gpu
  --time 11:00:00`, 781 steps. With S1 s43 it closes gate 1's SECOND deciding difference at both seeds.
- Trainings in flight **2 of CAMP_MAX_TRAIN=2** (206056, 206228).

**Not started:** the reads of S1 s43 and S2 s43, round 2 (Z28, L × 2 seeds), round 3 (Z500, behind the owner
checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 02:20 | progress | note |
|---|---|---|---|---|---|
| 205119 | R1 arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h; `expQ/textonly/ft_F_s42/model` |
| 205741 | R1 read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | R1 arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h; `expQ/textonly/ft_S1_s42/model` |
| 205955 | R1 read of arm S1 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; .7133 / .7180 / .7080 |
| 205740 | R1 arm S2 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:45:32 | 781 / 781 steps | 8.76 GPU-h; `expQ/textonly/ft_S2_s42/model` |
| 206055 | **R1 read of arm S2 seed 42** (3 parts) | **ended COMPLETED 0:0, `best`** | 3:13:12 | 3 / 3 parts | 3.22 GPU-h; **.7173 / .7300 / .7127** |
| 205956 | **R1 arm F seed 43**, full cell | **ended COMPLETED 0:0, `best`** | 8:54:19 | 781 / 781 steps | 8.91 GPU-h; `expQ/textonly/ft_F_s43/model` |
| 206225 | **R1 read of arm F seed 43** (3 parts) | **launched this wake**, RUNNING homer-010 | 0:03 | 0 / 3 parts | `-p gpu-be --time 5:00:00` |
| 206056 | R1 arm S1 seed 43, full cell | RUNNING homer-006 | 4:31 | ≈ 405 / 781 steps | `-p gpu --time 11:00:00`, ends ≈ 06:25 |
| 206228 | **R1 arm S2 seed 43**, full cell | **launched this wake**, RUNNING homer-006 | 0:03 | 0 / 781 steps | `-p gpu --time 11:00:00` |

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
| F no pretraining, s43 | **trained and healthy (205956), read RUNNING (206225)** | when the read ends: health list on the 3 files, then pair **S1 − F at seed 43** once S1 s43 is read = gate 1's first difference at both seeds |
| S1 text pretraining, s42 | trained and READ: .7133 / .7180 / .7080 | nothing more at this seed |
| S1 text pretraining, s43 | **training (206056), ≈ 405 / 781** | health list, then its three-part read; it is the hinge of BOTH of gate 1's differences at seed 43 |
| S2 page pretraining, s42 | **trained and READ: .7173 / .7300 / .7127** | nothing more at this seed |
| S2 page pretraining, s43 | **training (206228), launched this wake** | health list, then its read; with S1 s43 it closes gate 1's second difference at both seeds |
| Z28 28,000 rows · L lr 2e-5 | not started (round 2) | after round 1's reads |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h. The law says recommend option (i), 500,000 rows from `expQ/firstshot/D/model`, only if gate 1 put arm F inside ±2 pt of S1 — it did not (33.5 pt apart at seed 42), so the recommendation will be option (ii), the paper's recipe at the paper's size, unless seed 43 overturns it |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**; the other ✗ lines in the brief belong to siblings.
- Spend: **46.2 of 185 GPU-h** on finished cells (204966 0.38 + 204967 0.29 + 205059 0.30 + 205058 0.09 +
  205119 8.64 + 205120 8.67 + 205741 3.45 + 205740 8.76 + 205955 3.44 + 205956 8.91 + 206055 3.22); about
  **20.8 more in flight** (206056 ≈ 8.7, 206225 ≈ 3.3, 206228 ≈ 8.8). **Cells 14 of 30.**
- Submissions this wake: **2 of 2** allowed. Trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 10 free node(s)`, gpu QOS 5 of 8 used; the
  training went to `gpu`, the read to `gpu-be`, as the law requires.
- Disk 880 G free (floor 200 G).
- Deliverable `docs/textonly_reference.md` rewritten whole: gate 1's second deciding table, the paired
  gap-to-uncompressed table replacing the old difference-of-averages wording, arm S2's reported pairings, the
  four rungs' training health, the three reads' health. `expmon display --exp textonly` refreshed (14 runs).

**Verifier findings from wake 6, and what this wake did about them.** All four were `provisional` on grounds of
being one seed or unpaired, none was wrong:
1. *"best HotpotQA reading on record" is one seed* — still one seed; kept, and the claim now names arm S2
   beside S1 (+3.8 and +3.3 pt over `ft_Tfull_s42`), both from the same single seed. Seed 43's reads will settle
   it.
2. *arm F's floor comparison belongs to another model* — accepted and re-worded: the .257 / .240 floor is a read
   of `expQ/firstshot/ft_D_s42` (jobs 204874 / 204875), not of arm F, and the law funds a floor read only for
   gate 3's reference cell. The state no longer says arm F "sits above its floor".
3. *the per-source arm F breakdown stays provisional* — unchanged, still marked `provisional:`.
4. *the 8.9 / 10.4 pt gaps to uncompressed were differences of point estimates with no paired test* — **FIXED
   this wake**: all six gaps are now paired per question with CIs and McNemar p, in
   `expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt` and in the deliverable's own table.

**Headroom — cells, not GPU-hours, are the binding budget.** 16 cells left of 30. What remains is **4 trainings**
(Z28 × 2 seeds, L × 2 seeds) + **4 reads** (S1 s43, S2 s43, Z28 × 2, L × 2 — six reads, of which two are already
counted below) for rounds 1–2, precisely: 2 reads owed in round 1 (S1 s43, S2 s43), then round 2 = 4 trainings
+ 4 reads = 8 cells, then round 3 = 4 cells (Z500 × 2 trainings + 2 reads). 14 + 2 + 8 + 4 = **28 of 30**, two
cells of margin. One relaunch is affordable, two are not. If round 2 needs more, the law must be tightened
(fewer rungs) or the owner asked to raise `CAMP_MAX_CELLS` — not a wake's edit.

**Known expmon limits hit this wake:** `expmon results textonly` still prints only `env: 'pixi': No such file or
directory` under cron, so `expmon display` renders an empty results table and the Runs table carries the grid —
gripe `a95163a1`, already +1'd twice, not re-filed.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. **Read job 206225 (arm F seed 43's three-part read).** Health list first: three files under
   `expQ/textonly/ft_F_s43/eval/` (`_cml4096`, `_chunk_cml256`, `_k10`), 1,500 rows judged each,
   `judge_unparseable` 0, 0 `exceeds` in the log, md5s equal to 204778's. Record the scores; **it cannot close a
   gate alone** — gate 1's first difference needs S1 seed 43's read as well.
2. **Health-list job 206056 (arm S1 seed 43)** when it ends ≈ 06:25 (781 steps = 1 epoch, 0 NaN, config check
   0 unexpected, last-10 loss below the run's own first point), then **launch its three-part read** — it is the
   hinge of both of gate 1's seed-43 differences.
3. **Keep 2 trainings in flight.** When 206056 ends, the freed slot is round 2's first cell, **Z28 seed 42**
   (`ft_to.sbatch Z28 42`, 218 steps, `-p gpu --time 3:00:00` from the measured 40.1 s/step × 218 × 1.25), after
   `gpucap land a100 1`. Round 2 needs no owner checkpoint (the law funds Z28 and L outright).
4. Two submissions per wake: prefer **one read + one training**, so a rung's score and the next rung's training
   advance together. Reads go on `gpu-be`, full cells never do.
