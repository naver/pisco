# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 9 · 2026-12-26 07:05 · model claude-opus-5 · reason: the wait `wake-when job:206056,206225` was met · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**Two cells finished and both are healthy. (1) The model trained with NO pretraining — the paper's recipe,
question finetune only — scores 39.1 % on the harder reading test and 31.3 % on the two-paragraph one at the
second training seed, against 37.8 % and 29.3 % at the first: its collapse is the same at both seeds, so it is
a property of the recipe and not of one run. (2) The model trained with text pretraining before the same
finetune finished its second seed and trained to the same place as its first (final loss 0.571 against 0.577).
The paired, question-by-question comparison of those two at the second seed — the number that closes the
campaign's first gate — needs the second seed's reading run, which started by itself at 06:25 and lands about
09:50. Two cells were launched this wake, both chained so they need no further wake: the reading of the
page-pretrained model at the second seed (it is the last read gate 1 needs) and the first cell of the
learning-rate arm (2e-5 instead of 1e-4). Spend 57.3 of 185 GPU-hours finished, about 27 more booked; 18 of 30
cells. One question still waits on the owner — the SHAPE of the pass bar (per seed or pooled), 0 GPU-hours —
and it holds up nothing that is running.**

**Settled**
- **ARM F (no pretraining) IS READ AT BOTH SEEDS AND ITS COLLAPSE REPLICATES** — job 206225, COMPLETED 0:0
  02:23:54 homer-010 = 2.40 GPU-h. Judge accuracy, Qwen3-8B rubric, cap 512, n 1,500 per set, seed 43:
  **chunked MRQA .3907** (the deciding read), one-chunk MRQA **.4000**, **HotpotQA .3127**; seed 42 gave
  .3780 / .3767 / .2927, so every part lands within 1.3 pt of the other seed. Files under
  `expQ/textonly/ft_F_s43/eval/`.
- **That read is healthy on every bar of `CAMPAIGN.md:58`**: 1,500 / 1,500 rows judged on all three parts,
  `judge_unparseable` 0 on all three, 0 `exceeds` in the log, 0 of 4,500 answers above 1,200 characters, mean
  answer 207 / 212 / 190 characters. The six eval-code md5s equal reference read 204778's (`eval_seq`
  a0a2a212, `eval_mnt` 900ddc3e, `eval_mm_4b` b46cb720, `eval_mm_docqa` ef3c2b35, `judge_mm_docqa` 02bc8748,
  `pisco/model.py` 2a1cc007), so the files pair with every adopted read.
- **ARM S1 SEED 43 (text pretraining + the same finetune) IS TRAINED AND HEALTHY** — job 206056, COMPLETED
  0:0 08:43:45 homer-006 = 8.73 GPU-h, **781 / 781 steps = 99,936 rows = 1 epoch** at 40.12 s/step; 0 NaN,
  0 OOM, 0 traceback, config check 2 difference(s) / 0 unexpected, last logged loss .5711 below the run's own
  first point .7795, model saved. Its seed-42 twin (205120) ended at .5774 / train .6245 against .5711 / .6249
  here — the two seeds train to the same place. Held-out eval loss .5835 Rouge-L .7826 (health only).
- **Where arm F fails replicates too** (chunked MRQA by source, 250 questions each, seeds 42 / 43): DuoRC
  **.096 / .108** and RACE **.160 / .140** — the sources that need the passage — against TextbookQA
  **.712 / .708** and BioASQ **.660 / .692**, where the decoder can answer from its own knowledge (the measured
  wrong-document floor of a compressed model is BioASQ .456, TextbookQA .592, job 204875). No source moves more
  than 3.2 pt between seeds.
- **A requeued three-part read keeps its finished parts** (job 206225, preempted 03:40): `eval_mm_4b.sh` marks
  each finished part under `<model>/eval/.done/` and the restart printed `generation already done by job
  206225, reusing …` / `judge already done … kept`. Only parts 2 and 3 re-ran; ≈ 1.5 h lost, not 3.4 h. This
  corrects `known_issues.md` row 26 ("every attempt regenerates from scratch"); a new row records it.
- `provisional:` **GATE 1's FIRST DECIDING DIFFERENCE, seed 42 only — S1 − F** (one seed where the law demands
  both): chunked MRQA **+33.5 pt** [+30.7, +36.4] p .000, 577 won / 74 lost; HotpotQA **+41.5 pt** [+38.7,
  +44.4] p .000, 687 / 64; n 1,500 paired per set. Jobs 205741 + 205955, file
  `expQ/textonly/gate1/gate1_s42_S1_pairings.txt`. With arm S2 in place of S1: +33.9 and +42.0 pt. **What is NOT
  provisional any more is arm F's own side of it at both seeds** (the bullet above); the pairing at seed 43
  waits on read 206339.
- `provisional:` **GATE 1's SECOND DECIDING DIFFERENCE, seed 42 only — S2 − S1** (same downgrade): chunked MRQA
  **+0.4 pt** [−1.3, +2.1] p .705 (90 / 84); HotpotQA **+0.5 pt** [−1.3, +2.2] p .646 (89 / 82); no question
  source beyond ±1.6 pt. Inside the law's ±2 pt band → "no difference registered at n 1,500" at this seed.
  Jobs 205740 + 206055 against 205120 + 205955, file `gate1_s42_S2_pairings.txt`.
- `provisional:` **both 100,000-row rungs beat the project's previous best text model on HotpotQA** (one seed,
  and `ft_Tfull_s42` differs from these rungs in start weights, training set and stage set at once): S2 −
  `ft_Tfull_s42` **+3.8 pt** [+1.3, +6.4] p .004, S1 − `ft_Tfull_s42` **+3.3 pt** [+0.9, +5.8] p .011. On
  chunked MRQA both are level with the page-trained models (−1.0 / +1.7 and −1.4 / +1.3, all ns).
- `provisional:` **the law's second written prediction reads CONFIRMED at seed 42** (`CAMPAIGN.md:164`
  predicted "S2 − S1 inside ±2 pt at both seeds"; measured +0.4 / +0.5 pt at seed 42 — the wording asks for
  both seeds, so the marking is not final). Its first prediction stays marked **WRONG** (predicted arm F 3 to
  8 pt under S1; measured 33.5 pt under at seed 42, and arm F's own seed-43 read is 1.3 pt from its seed-42
  one, so nothing suggests the replicate will rescue it).
- **The gap to the uncompressed decoder is paired per question, n 1,500 each, all p .000**: uncompressed − S1
  seed 42 chunked MRQA **+9.3 pt** [+7.1, +11.7], one chunk +8.9, HotpotQA **+10.4** [+8.1, +12.7]; uncompressed
  − S2 seed 42 chunked MRQA **+8.9** [+6.7, +11.2], one chunk +7.7, HotpotQA **+9.9** [+7.5, +12.3]. The owner's
  2-pt good-enough bar is met by no rung (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`).
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F s42,
  p .902) and −0.5 pt (arm S1 s42, p .621), and −0.9 pt on means at arm F seed 43 (.3907 chunked against .4000 one chunk, not yet paired), while the July text-only model the
  test must register gives +8.8 pt [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full** (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a
  self-pair and recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13%** of MRQA's questions
  and 0.00% of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked
  MRQA read registers **+2.7 pt** [+0.9, +4.5] (job 204966).
- **The owner's REQUEST of 2026-12-26 03:09 (check the pass bars against the literature) was executed at wake 8
  and deleted**; its answer is the one open question below. No bar was changed, no gate re-judged.

**Open, and running** (5 cells; 2 of 2 submissions used this wake)
- **Arm S1 seed 43's three-part read — job 206339**, RUNNING on homer-010 since 06:25, ≈ 3.4 h → lands ≈ 09:50.
  It is the hinge of BOTH of gate 1's seed-43 differences.
- **Arm S2 seed 43 — job 206228**, RUNNING on homer-006, **411 / 781 steps** (52,608 rows seen of 99,936 =
  0.53 epoch) at 39.86 s/it, 0 NaN / 0 OOM / 0 traceback, config check 0 unexpected, ends ≈ 11:20 inside its
  `--time 11:00:00`.
- **Its read — job 206615, launched this wake**, PENDING on `--dependency afterok:206228`: the LAST read gate 1
  needs. Same nine settings as reads 205741 / 205955 / 206055 / 206225 / 206339, only the model path differs;
  `-p gpu-be -x homer-[005-009] --requeue --time 5:00:00`.
- **Arm Z28 seed 42 (28,000 rows) — job 206340**, RUNNING on homer-006 since 06:25, **26 / 219 steps** at
  38.0 s/it, config check 0 unexpected, ends ≈ 09:10 inside its `--time 3:10:00`.
- **Arm L seed 42 (lr 2e-5) — job 206616, launched this wake**, PENDING on `--dependency afterany:206340`, so it
  starts when Z28 ends (≈ 08:35) and trainings in flight never exceed CAMP_MAX_TRAIN=2 at any instant (206228
  runs to ≈ 11:20). `-p gpu --time 11:00:00` = 781 × 40.1 s/step measured × 1.25. Only
  `hf_training.learning_rate` differs from arm S2 (`ft_to.sbatch` case `L`), an allow-list key.
- Trainings in flight **2 of 2** (206228, 206340; 206616 waits behind 206340).

**Not started:** Z28 seed 43 and its read, arm L seed 43 and both L reads, Z500 (round 3, behind the owner
checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 07:05 | progress | note |
|---|---|---|---|---|---|
| 205119 | arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h |
| 205741 | read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h |
| 205955 | read of arm S1 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; .7133 / .7180 / .7080 |
| 205740 | arm S2 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:45:32 | 781 / 781 steps | 8.76 GPU-h |
| 206055 | read of arm S2 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:13:12 | 3 / 3 parts | 3.22 GPU-h; .7173 / .7300 / .7127 |
| 205956 | arm F seed 43, full cell | ended COMPLETED 0:0, `best` | 8:54:19 | 781 / 781 steps | 8.91 GPU-h |
| 206225 | read of arm F seed 43 (3 parts) | **ended COMPLETED 0:0, `best`** | 2:23:54 | **3 / 3 parts** | 2.40 GPU-h (+1.5 lost to one preemption); **.3907 / .4000 / .3127** |
| 206056 | arm S1 seed 43, full cell | **ended COMPLETED 0:0, `best`** | 8:43:45 | 781 / 781 steps | 8.73 GPU-h; last loss .5711 |
| 206339 | read of arm S1 seed 43 (3 parts) | RUNNING homer-010 | 0:40 | 0 / 3 parts done | lands ≈ 09:50 |
| 206228 | arm S2 seed 43, full cell | RUNNING homer-006 | 4:40 | 411 / 781 steps | ends ≈ 11:20 |
| 206340 | arm Z28 seed 42, full cell (28,000 rows) | RUNNING homer-006 | 0:50 | 26 / 219 steps | ends ≈ 08:35 |
| 206615 | **read of arm S2 seed 43** (3 parts) | **launched this wake**, PENDING (Dependency) | — | 0 / 3 parts | `afterok:206228`, `-p gpu-be --time 5:00:00` |
| 206616 | **arm L seed 42**, full cell (lr 2e-5) | **launched this wake**, PENDING (Dependency) | — | 0 / 781 steps | `afterany:206340`, `-p gpu --time 11:00:00` |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 | trained and READ: .3780 / .3767 / .2927 | nothing at this seed |
| F no pretraining, s43 | **trained and READ: .3907 / .4000 / .3127**, healthy | pair S1 − F at seed 43 once 206339 lands (≈ 09:50) — that closes gate 1's first difference at both seeds |
| S1 text pretraining, s42 | trained and READ: .7133 / .7180 / .7080 | nothing at this seed |
| S1 text pretraining, s43 | **trained and healthy**; read 206339 running | health-list the read, then pair S1 − F (gate 1, difference 1) |
| S2 page pretraining, s42 | trained and READ: .7173 / .7300 / .7127 | nothing at this seed |
| S2 page pretraining, s43 | training (206228), 401 / 781; read 206615 chained | health list ≈ 11:20; the read then runs by itself and closes gate 1's second difference at both seeds |
| Z28 28,000 rows, s42 | training (206340), 16 / 219 | health list ≈ 09:10, then launch its read; gate 2's first difference is S2(100k) − Z28 |
| Z28 s43 | not started | launch chained behind 206228 at the next wake (keeps CAMP_MAX_TRAIN=2) |
| L lr 2e-5, s42 | **launched (206616)**, starts ≈ 08:35 | health list ≈ 17:30, then its read |
| L s43 | not started | after L s42 starts and a training slot frees |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h; the law's recommendation will be option (ii) unless seed 43 overturns gate 1's first difference |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign** (the brief's other ✗ lines belong to siblings).
- Spend: **57.3 of 185 GPU-h** on finished cells (46.2 at wake 8 + 206225's 2.40 + 206056's 8.73); about **27
  more booked in flight** (206228 ≈ 9.2 of which 4.5 spent, 206339 ≈ 3.4, 206340 ≈ 2.4, 206615 ≈ 3.4,
  206616 ≈ 8.7). **Cells 18 of 30** (16 before this wake + 206615 + 206616).
- **Forward-looking budget note, not a blocker today:** round 2's remainder (Z28 s43 + read, L s43 + read, the
  two Z28/L reads not yet launched) is ≈ 24 GPU-h, which puts the campaign at ≈ 110 of 185 before round 3.
  Z500 at two seeds is ≈ 97 GPU-h, i.e. ≈ 207 total — past the budget. The owner checkpoint before Z500
  (`CAMPAIGN.md:78`) must therefore carry the budget as well as the choice of start; the law's "Over 185:
  BLOCKED.md" line applies there, not before.
- Submissions this wake **2 of 2**; trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 11 free node(s)`, gpu QOS **4 of 8** used;
  the training went to `gpu`, the read to `gpu-be -x homer-[005-009]`, as the law requires. Disk 769 G free
  (floor 200 G).
- Both new jobs are chained, so neither can start before its parent ends, and **no code was written this wake**,
  so neither needed `--after-commit`.
- Deliverable `docs/textonly_reference.md` updated in place (arm F seed 43's row and its per-source table now
  carry both seeds; the trained-rung and read health paragraphs now cover five trainings and four reads; the
  spend and cell counts refreshed). `expmon display --exp textonly` refreshed — it still prints "0 results"
  because this project's results command emits no row for these reads; filed as a +1 of gripe `a95163a1`.

**Verifier findings of wake 8 (5 provisional, 0 unsupported) and what this wake did.** All five downgrades were
"one seed where the law demands both" or "an outside model differing in more than one factor". None could be
upgraded by a pairing this wake (the seed-43 pairings need read 206339), but **arm F's own side of the first one
is now measured at both seeds** and is written above without the prefix, with its job and file. The other four
keep the `provisional:` prefix verbatim.

## Blockers / needs the owner
**ONE question, in BLOCKED.md (written wake 8, unanswered): should the +2-point pass bar of gates 1 and 2 be
read on the two seeds pooled (3,000 questions) instead of at each seed separately?** The owner's REQUEST asked
for the bar check and forbids the wake to change a bar itself. Cost of the recommended option: **0 GPU-hours**;
it weakens no judge, no guard and no hard rule, and restores two lines of `CAMPAIGN.md` if undone. It does
**not** hold up gate 1 (both measured differences read the same way under either form: +33.5 / +41.5 pt is 16×
the bar, +0.4 / +0.5 pt is far inside it) — it matters for gate 2, whose first two cells are now running. The
law stands as written until the owner answers; any gate closing meanwhile is reported under both readings.

## What the next wake does
1. **Health-list arm S1 seed 43's read (job 206339)** when it lands ≈ 09:50: three files under
   `expQ/textonly/ft_S1_s43/eval/`, 1,500 rows judged each, `judge_unparseable` 0, 0 `exceeds` in the log, the
   six eval-code md5s equal to 204778's.
2. **Pair gate 1's FIRST deciding difference at seed 43 — S1 − F** (CPU, 0 GPU-h, `scripts/paired_judge.py`,
   files already on disk), on the deciding chunked MRQA read and on HotpotQA, and write
   `expQ/textonly/gate1/gate1_s43_S1_pairings.txt`. With seed 42's +33.5 / +41.5 pt that **closes gate 1's first
   difference at both seeds** — report it under both bar readings while the owner's question is open.
3. **Health-list arm Z28 seed 42 (job 206340)** when it ends ≈ 08:35: 219 steps = 28,032 rows = 1 epoch and the
   usual bars; confirm arm L seed 42 (206616) left PENDING and started.
4. **Launch, within CAMP_MAX_SUBMIT_PER_WAKE=2:** Z28 seed 42's three-part read (the same nine settings) and
   arm Z28 seed 43 chained `afterany:206228` so trainings never exceed 2.
5. **Do not pair gate 1's second difference (S2 − S1) at seed 43 until read 206615 lands** (≈ 14:45).
6. If the owner has answered the bar question, apply his words exactly and re-read the closed gates under the
   chosen form; if not, keep both readings in every table.
