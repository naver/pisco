# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 · 2026-12-26 10:05 · model claude-opus-5 · reason: the wait `wake-when job:206339,206340` was met · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**The campaign's first gate is half closed, at both training seeds, and the answer is large. A compressed
model given only the question finetune — the published recipe, no pretraining at all — answers 37.8 % and
29.3 % of the two question sets at the first seed and 39.1 % and 31.3 % at the second. Put text pretraining
in front of the identical finetune and the same model answers 71.3 % / 70.8 % and 70.7 % / 71.9 %. Question
by question that is +33.5 and +41.5 points at the first seed and +31.7 and +40.7 points at the second,
sixteen to twenty times the 2-point bar, every confidence interval far above zero. So pretraining is not a
polish step on plain text: it is the step that makes compression work at all. Gate 1's other half — whether
the page-image pretraining the project already uses can replace that text pretraining — reads "no difference
registered" at the first seed (+0.4 and +0.5 points) and needs one reading run that starts by itself when its
finetune ends about 11:25. Two cells were launched this wake, both needing no further wake: the reading of the
28,000-row rung (gate 2's smaller size) and that rung's second seed. Spend 63.0 of 185 GPU-hours finished, about
26 more booked; 20 of 30 cells. Still no rung is within 10 points of the uncompressed decoder, so the owner's
"good enough" bar is met by nobody. One question waits on the owner — the SHAPE of the pass bar, 0 GPU-hours —
and it changes nothing that has been decided so far.**

**Settled**
- **GATE 1's FIRST DECIDING DIFFERENCE IS CLOSED AT BOTH SEEDS — text pretraining EARNS its cost.** S1 minus
  F, paired per question, Qwen3-8B rubric judge, cap 512, n 1,500 per set per seed. Deciding chunked MRQA:
  **+33.5 pt** [+30.7, +36.4] p .000, 577 won / 74 lost (seed 42) and **+31.7 pt** [+28.9, +34.3] p .000,
  542 / 67 (seed 43). HotpotQA at 10 paragraphs: **+41.5 pt** [+38.7, +44.4] p .000, 687 / 64 and **+40.7 pt**
  [+37.7, +43.8] p .000, 680 / 70. Bar = ≥ +2 pt with the CI above 0 on MRQA or HotpotQA at BOTH seeds →
  **PASS on both sets at both seeds**, and the verdict is the same whether the bar is read per seed or pooled.
  Files `expQ/textonly/gate1/gate1_s42_S1_pairings.txt` and `gate1_s43_S1_pairings.txt`; jobs 205119 + 205741
  and 205120 + 205955 (seed 42), 205956 + 206225 and 206056 + 206339 (seed 43).
- **Where the gain sits replicates across seeds** (chunked MRQA, 250 questions per source, s42 / s43):
  RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP **+40.8 / +38.0**, RACE
  **+36.8 / +37.2** — the sources that need the passage — against TextbookQA **+8.8 / +6.8** and BioASQ
  **+20.8 / +18.4**, where the decoder answers from its own knowledge. HotpotQA bridge **+50.2 / +49.2**,
  comparison **+7.3 / +6.9**.
- **The law's first written prediction is WRONG at BOTH seeds and the marking in `CAMPAIGN.md:164` now says
  so** (it predicted arm F 3 to 8 pt under S1; measured 33.5 pt under at seed 42 and 31.7 pt at seed 43).
- **ARM S1 SEED 43 IS READ AND THE READ IS HEALTHY** — job 206339, COMPLETED 0:0 03:18:29 homer-010 =
  3.31 GPU-h, 3 / 3 parts: chunked MRQA **.7073** (deciding), one-chunk MRQA **.7293**, HotpotQA **.7193**;
  seed 42 gave .7133 / .7180 / .7080, every part within 1.1 pt. 1,500 / 1,500 rows judged per part,
  `judge_unparseable` 0 on all three (`expQ/longdoc/eval_seq_206339.out:1737,3475,5194`), 0 `exceeds` in the
  log, 0 of 4,500 answers above 1,200 characters, mean answer 183.5 / 184.6 / 171.9 characters. Six eval-code
  md5s equal reference read 204778's (log lines 1-7).
- **ARM Z28 SEED 42 (28,000 rows) IS TRAINED AND HEALTHY** — job 206340, COMPLETED 0:0 02:23:43 homer-006 =
  2.40 GPU-h, **219 / 219 steps = 28,032 rows = 1 epoch** at 39.4 s/step; 0 NaN, 0 OOM, 0 traceback, config
  check **4 difference(s) / 0 unexpected** (all allow-listed: `data.samples` 100000 → 28000,
  `model_name_or_path` → `expQ/firstshot/D/model`, the two dtype overrides), last logged loss **.6718** below
  the run's own first point **.807**, model saved (`expQ/textonly/ft_to_206340.out:16-21`).
- **ARM F (no pretraining) IS READ AT BOTH SEEDS AND ITS COLLAPSE REPLICATES** — job 206225, COMPLETED 0:0
  02:23:54 = 2.40 GPU-h: chunked MRQA **.3907**, one-chunk **.4000**, HotpotQA **.3127** at seed 43 against
  .3780 / .3767 / .2927 at seed 42, every part within 1.3 pt.
- **ARM S1 SEED 43 IS TRAINED AND HEALTHY** — job 206056, COMPLETED 0:0 08:43:45 = 8.73 GPU-h, 781 / 781 steps
  = 99,936 rows = 1 epoch at 40.12 s/step, 0 NaN / 0 OOM / 0 traceback, config check 2 differences /
  0 unexpected, last loss .5711 below its own first point .7795 (seed-42 twin 205120: .5774).
- **The text-pretrained 100,000-row rung beats this project's previous best text model on HotpotQA at BOTH
  seeds**: S1 − `ft_Tfull` **+3.3 pt** [+0.9, +5.8] p .011 (seed 42) and **+4.3 pt** [+1.9, +6.9] p .001
  (seed 43). On MRQA the two are level (−1.4 pt p .270 chunked at seed 42, +0.5 pt p .750 one chunk at
  seed 43). Limit kept: `ft_Tfull` differs from these rungs in start weights, training set and stage set at
  once, so this is a waypoint comparison, not a controlled one.
- **The gap to the uncompressed decoder is paired per question at both seeds, n 1,500 each, all p .000**:
  uncompressed − S1 chunked MRQA **+9.3 pt** [+7.1, +11.7] (s42) and **+9.9 pt** [+7.7, +12.3] (s43); one
  chunk +8.9 and +7.7; HotpotQA **+10.4** [+8.1, +12.7] and **+9.3** [+6.9, +11.7]. Uncompressed − S2 at
  seed 42: +8.9 / +7.7 / +9.9. The owner's 2-pt good-enough bar is met by **no rung at either seed**
  (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`, `gate1_s43_gap_to_uncompressed.txt`).
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F
  s42, p .902) and −0.5 pt (arm S1 s42, p .621), while the July text-only model the test must register gives
  **+8.8 pt** [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full** (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a
  self-pair and recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13 %** of MRQA's questions
  and 0.00 % of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked
  MRQA read registers **+2.7 pt** [+0.9, +4.5] (job 204966).
- `provisional:` **GATE 1's SECOND DECIDING DIFFERENCE, seed 42 only — S2 − S1** (the law demands both seeds):
  chunked MRQA **+0.4 pt** [−1.3, +2.1] p .705 (90 / 84); HotpotQA **+0.5 pt** [−1.3, +2.2] p .646 (89 / 82);
  no question source beyond ±1.6 pt. Inside the law's ±2 pt band → "no difference registered at n 1,500" at
  this seed. Jobs 205740 + 206055 against 205120 + 205955, file `gate1_s42_S2_pairings.txt`.
- `provisional:` **the law's second written prediction reads CONFIRMED at seed 42** (`CAMPAIGN.md:164`
  predicted "S2 − S1 inside ±2 pt at both seeds"); the seed-43 pairing waits on read 206615.

**Open, and running** (5 cells; 2 of 2 submissions used this wake)
- **Arm S2 seed 43 — job 206228**, RUNNING on homer-006, **722 / 781 steps** (92,416 rows seen of 99,936 =
  0.93 epoch) at 39.25 s/it, 0 NaN / 0 OOM / 0 traceback, config check 4 differences / 0 unexpected, ends
  ≈ 11:00 inside its `--time 11:00:00`.
- **Its read — job 206615**, PENDING on `--dependency afterok:206228`: the LAST read gate 1 needs. Same nine
  settings as every read of this line; `-p gpu-be -x homer-[005-009] --requeue --time 5:00:00`. Lands ≈ 14:30.
- **Arm L seed 42 (lr 2e-5) — job 206616**, RUNNING on homer-006, **116 / 781 steps** (14,848 rows of 99,936 =
  0.15 epoch) at 40.23 s/it, 0 NaN / 0 OOM / 0 traceback, config check 4 differences / 0 unexpected with
  `hf_training.learning_rate` the varying key; ends ≈ 18:00 inside its `--time 11:00:00`.
- **Arm Z28 seed 42's three-part read — job 206768, launched this wake**, RUNNING on homer-012 since 10:04.
  `-p gpu-be -x homer-[005-009] --requeue --time 4:20:00` (MEASURED: the slowest read of this line, 205741,
  took 3:27:15 × 1.25 = 4:19:04). It gives gate 2's first deciding difference, S2(100k) − Z28(28k), at seed 42.
- **Arm Z28 seed 43 — job 206769, launched this wake**, PENDING on `--dependency afterany:206228`, so it starts
  when arm S2 seed 43 ends (≈ 11:00) and trainings in flight never exceed CAMP_MAX_TRAIN=2 at any instant
  (206616 runs to ≈ 18:00). `-p gpu --time 3:10:00` (MEASURED: its seed-42 twin 206340 ran 2:23:43 × 1.25 =
  2:59:39, rounded to the 3:10:00 that cell itself asked). Same committed line, only the seed argument differs.
- Trainings in flight **2 of 2** (206228, 206616; 206769 waits behind 206228).

**Not started:** arm Z28 seed 43's read, arm L seed 43 and both L reads, Z500 (round 3, behind the owner
checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 10:05 | progress | note |
|---|---|---|---|---|---|
| 205119 | arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h |
| 205741 | read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h |
| 205955 | read of arm S1 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; .7133 / .7180 / .7080 |
| 205740 | arm S2 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:45:32 | 781 / 781 steps | 8.76 GPU-h |
| 206055 | read of arm S2 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:13:12 | 3 / 3 parts | 3.22 GPU-h; .7173 / .7300 / .7127 |
| 205956 | arm F seed 43, full cell | ended COMPLETED 0:0, `best` | 8:54:19 | 781 / 781 steps | 8.91 GPU-h |
| 206225 | read of arm F seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 2:23:54 | 3 / 3 parts | 2.40 GPU-h (+1.5 lost to one preemption); .3907 / .4000 / .3127 |
| 206056 | arm S1 seed 43, full cell | ended COMPLETED 0:0, `best` | 8:43:45 | 781 / 781 steps | 8.73 GPU-h; last loss .5711 |
| 206339 | read of arm S1 seed 43 (3 parts) | **ended COMPLETED 0:0, `best`** | 3:18:29 | **3 / 3 parts** | 3.31 GPU-h; **.7073 / .7293 / .7193** |
| 206340 | arm Z28 seed 42, full cell (28,000 rows) | **ended COMPLETED 0:0, `best`** | 2:23:43 | **219 / 219 steps** | 2.40 GPU-h; last loss .6718 |
| 206228 | arm S2 seed 43, full cell | RUNNING homer-006 | 8:05 | 722 / 781 steps | ends ≈ 11:00 |
| 206615 | read of arm S2 seed 43 (3 parts) | PENDING (Dependency) | — | 0 / 3 parts | `afterok:206228`, `-p gpu-be --time 5:00:00` |
| 206616 | arm L seed 42, full cell (lr 2e-5) | RUNNING homer-006 | 1:26 | 116 / 781 steps | ends ≈ 18:00 |
| 206768 | **read of arm Z28 seed 42** (3 parts) | **launched this wake**, RUNNING homer-012 | 0:15 | 0 / 3 parts | `-p gpu-be --time 4:20:00` |
| 206769 | **arm Z28 seed 43**, full cell (28,000 rows) | **launched this wake**, PENDING (Dependency) | — | 0 / 219 steps | `afterany:206228`, `-p gpu --time 3:10:00` |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds: .3780 / .3767 / .2927 and .3907 / .4000 / .3127 | nothing — it is the floor of gate 1's first difference, now closed |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds: .7133 / .7180 / .7080 and .7073 / .7293 / .7193 | nothing for gate 1; it is a candidate for gate 3's reference |
| S2 page pretraining, s42 | trained and READ: .7173 / .7300 / .7127 | nothing at this seed |
| S2 page pretraining, s43 | training (206228), 722 / 781; read 206615 chained | health list ≈ 11:00; the read then runs by itself and closes gate 1's second difference at both seeds |
| Z28 28,000 rows, s42 | **trained and healthy**; read 206768 running | pair S2(100k) − Z28(28k) at seed 42 when it lands ≈ 14:00 — gate 2's first difference |
| Z28 s43 | **launched (206769)**, starts ≈ 11:00 | health list ≈ 14:15, then launch its read |
| L lr 2e-5, s42 | training (206616), 116 / 781 | health list ≈ 18:00, then its read |
| L s43 | not started | launch when a training slot frees (after 206769 ends ≈ 14:15, keeping CAMP_MAX_TRAIN=2) |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h; with gate 1's first difference now closed at both seeds (arm F is 32-42 pt below S1, nowhere near ±2 pt), the law's rule at `CAMPAIGN.md:78` selects **option (ii)**, the paper's recipe at the paper's size, and the checkpoint must also carry the budget |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign** (the brief's other lines belong to siblings).
- Spend: **63.0 of 185 GPU-h** on finished cells (57.3 at wake 9 + 206339's 3.31 + 206340's 2.40); about
  **26 more booked in flight** (206228 ≈ 8.5 of which 8.1 spent, 206615 ≈ 3.4, 206616 ≈ 8.7 of which 1.4 spent,
  206768 ≈ 3.2, 206769 ≈ 2.4). **Cells 20 of 30** (18 before this wake + 206768 + 206769).
- **Forward-looking budget note, not a blocker today:** what round 2 still owes (Z28 s43's read, arm L seed 43
  and the two L reads) is ≈ 18.5 GPU-h over 4 more cells, which puts the campaign at ≈ 107 of 185 and 24 of 30
  cells before round 3. Z500 at two seeds is ≈ 97 GPU-h, i.e. ≈ 205 total — past the budget. The owner
  checkpoint before Z500 (`CAMPAIGN.md:78`) must therefore carry the budget as well as the choice of start.
- Submissions this wake **2 of 2**; trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 2 free node(s)`, gpu QOS **5 of 8** used;
  the training went to `gpu`, the read to `gpu-be -x homer-[005-009]`, as the law requires. Disk **718 G** free
  (floor 200 G).
- Both new jobs run only committed, unedited launchers (`scripts/longdoc/eval_seq.sbatch`,
  `scripts/textonly/ft_to.sbatch`), and **no code was written this wake**, so neither needed `--after-commit`.
  `paired_judge.py` md5 **b1b5135d** = the law's value, carried in both new pairing files' headers.
- Law amended (tightening only, no rule relaxed): `CAMPAIGN.md:164`'s first prediction marking now records the
  seed-43 replicate that settles it as WRONG at both seeds.
- Deliverable `docs/textonly_reference.md` rewritten in place: gate 1's first difference is now a both-seeds
  table with a per-seed and a pooled reading, the gap-to-uncompressed table carries seed 43, the record
  comparisons carry seed 43, Table 2 carries Z28 seed 42's health and every live cell, Table 3's leader note is
  restated. `expmon display --exp textonly` refreshed — it still prints "0 results" because this project's
  results command emits no row for these reads; already filed as a +1 of gripe `a95163a1`, nothing new.

**Verifier findings of wake 9 (6 provisional, 0 unsupported) and what this wake did.** Four of the six were
"one seed where the law demands both": **three are now settled at both seeds and are written above without the
prefix** — gate 1's first deciding difference, the law's first prediction, and the gap to the uncompressed
decoder (S1 at both seeds; S2's seed-43 gap follows read 206615). The two that remain provisional are gate 1's
SECOND difference (S2 − S1) and the law's second prediction, both waiting on the same read 206615; they keep
the `provisional:` prefix verbatim. The "beats the previous best text model" claim is now two-seed for arm S1
and is written with its standing limit (that model differs in more than one factor).

## Blockers / needs the owner
**ONE question, in BLOCKED.md (written wake 8, unanswered): should the +2-point pass bar of gates 1 and 2 be
read on the two seeds pooled (3,000 questions) instead of at each seed separately?** Cost of the recommended
option: **0 GPU-hours**; it weakens no judge, no guard and no hard rule, and restores two lines of
`CAMPAIGN.md` if undone. It did **not** change gate 1's first difference, which passes identically under both
readings (+33.5 / +31.7 pt against a +2 pt bar). It still matters for gate 2, whose cells are running now. The
law stands as written until the owner answers; any gate closing meanwhile is reported under both readings.

## What the next wake does
1. **Health-list arm S2 seed 43 (job 206228)** when it ends ≈ 11:00: 781 / 781 steps = 99,936 rows = 1 epoch,
   0 NaN / 0 OOM / 0 traceback, config check 0 unexpected, last loss below its own first point; and confirm
   arm Z28 seed 43 (206769) left PENDING and started.
2. **Pair gate 1's SECOND deciding difference at seed 43 — S2 − S1** (CPU, 0 GPU-h, `scripts/paired_judge.py`)
   as soon as read 206615 lands ≈ 14:30, on the deciding chunked MRQA read and on HotpotQA, into
   `expQ/textonly/gate1/gate1_s43_S2_pairings.txt`. With seed 42's +0.4 / +0.5 pt that **closes gate 1 in
   full**; report it under both bar readings while the owner's question is open. Add S2's seed-43 gap to the
   uncompressed decoder in the same pass.
3. **Pair gate 2's FIRST deciding difference at seed 42 — S2(100,000 rows) − Z28(28,000 rows)** (CPU, 0 GPU-h)
   as soon as read 206768 lands ≈ 14:00, into `expQ/textonly/gate2/gate2_s42_Z28_pairings.txt`.
4. **Health-list arm Z28 seed 43 (206769)** when it ends ≈ 14:15 (219 / 219 steps = 28,032 rows = 1 epoch).
5. **Launch, within CAMP_MAX_SUBMIT_PER_WAKE=2:** arm Z28 seed 43's three-part read (same nine settings) and
   arm L seed 43 chained `afterany:` on whichever training frees the slot, so trainings never exceed 2.
6. If the owner has answered the bar question, apply his words exactly and re-read the closed gates under the
   chosen form; if not, keep both readings in every table.
