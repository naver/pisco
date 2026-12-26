# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 · 2026-12-26 14:50 · model claude-opus-5 · reason: the wait `job:206615,206768,206769` ended ·
window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**This wake closed GATE 1 in full at both seeds**, read gate 2's first deciding difference at seed 42,
health-listed four finished jobs, and launched the two cells round 2 still owed (2 of 2 submissions used).

## TL;DR — where this leaves the question (readable as an email)

**Gate 1 is answered, at both training seeds, and the answer is in two halves. (1) One pretraining stage
before the question finetune is what makes compression work on plain text at all: the same finetune with no
pretraining answers 37.8 % and 29.3 % of the two question sets at the first seed and 39.1 % and 31.3 % at the
second, while text pretraining in front of the identical finetune gives 71.3 % / 70.8 % and 70.7 % / 71.9 % —
question by question +33.5 and +41.5 points at the first seed, +31.7 and +40.7 at the second, sixteen to
twenty times the 2-point bar. (2) WHICH corpus that pretraining used does not matter here: swapping the text
pretraining for the project's page-image pretraining moves +0.4 and +0.5 points at the first seed and +0.9 and
−1.0 at the second, all four inside the ±2-point band, so "no difference registered at n 1,500" at both
seeds. Gate 2 (how large the finetune must be) has its first difference at one seed: 100,000 rows beat 28,000
by +0.9 points out-of-domain (inside the band) and +2.3 points on multi-hop text (interval above zero, so it
clears the bar on that set); the second seed is being read now. Every rung that has a pretraining stage is
7.7 to 12.2 points below the uncompressed decoder — fourteen paired readings, every interval above zero, four
to six times the owner's 2-point "good enough" bar — and the rung with no pretraining is 41.6 to 51.9 points
below it. Spend 80.6 of 185 GPU-hours finished, 20.7 more booked; 22 of 30 cells. One question waits on the
owner (the SHAPE of the pass bar, 0 GPU-hours); it changes no verdict taken so far.**

**Settled**
- **GATE 1 IS CLOSED IN FULL, BOTH SEEDS.** First deciding difference, **S1 − F** (text pretraining), paired
  per question, Qwen3-8B rubric judge, cap 512, n 1,500 per set per seed: deciding chunked MRQA **+33.5 pt**
  [+30.7, +36.4] p .000, 577 won / 74 lost (seed 42) and **+31.7 pt** [+28.9, +34.3] p .000, 542 / 67
  (seed 43); HotpotQA at 10 paragraphs **+41.5 pt** [+38.7, +44.4], 687 / 64 and **+40.7 pt** [+37.7, +43.8],
  680 / 70. Bar ≥ +2 pt with the CI above 0 at both seeds → **PASS on both sets at both seeds**, same verdict
  per seed or pooled. Files `expQ/textonly/gate1/gate1_s4{2,3}_S1_pairings.txt`; jobs 205119 + 205741,
  205120 + 205955, 205956 + 206225, 206056 + 206339.
- **GATE 1's SECOND DECIDING DIFFERENCE, S2 − S1 (page pretraining in place of text pretraining), CLOSED AT
  BOTH SEEDS: NO DIFFERENCE REGISTERED at n 1,500.** Chunked MRQA **+0.4 pt** [−1.3, +2.1] p .705 (90 / 84) at
  seed 42 and **+0.9 pt** [−0.7, +2.7] p .322 (93 / 79) at seed 43; HotpotQA **+0.5 pt** [−1.3, +2.2] p .646
  (89 / 82) and **−1.0 pt** [−2.7, +0.7] p .293 (81 / 96). All four inside the law's ±2 pt band → the reading
  is "no difference registered", never "equal" (±2 pt is inside HotpotQA's own half-width). The verdict is the
  same read per seed or pooled: a pooled estimate lies between two per-seed estimates already inside the band.
  Files `gate1_s42_S2_pairings.txt` and `gate1_s43_S2_pairings.txt` (this wake); jobs 205740 + 206055 and
  206228 + 206615 against 205120 + 205955 and 206056 + 206339.
- **Reported with it, not hidden:** one subset has an interval off zero at one seed only — HotpotQA **bridge**
  questions (n 1,197) give +0.4 pt at seed 42 and **−2.2 pt** [−4.2, −0.3] p .032 at seed 43, while
  **comparison** questions (n 303) give +0.7 and +3.6 pt. The two seeds disagree in sign on both subsets.
- **The law's SECOND written prediction is CONFIRMED at both seeds** and `CAMPAIGN.md:164` now says so (it
  predicted "S2 − S1 inside ±2 pt on both sets at both seeds").
- **ARM S2 SEED 43 IS TRAINED AND HEALTHY** — job 206228, COMPLETED 0:0 08:39:33 homer-006 = 8.66 GPU-h,
  781 / 781 steps = 99,936 rows = 1 epoch at 39.77 s/it; 0 NaN / 0 OOM / 0 traceback, config check
  **4 difference(s), 0 unexpected** (seed 43, the two dtype overrides, the start dir — all allow-listed), last
  logged loss **.5654** below its own first point **.7626**, model saved (`ft_to_206228.out:4473`).
- **ITS READ IS COMPLETE AND HEALTHY** — job 206615, COMPLETED 0:0 03:15:52 homer-016 = 3.26 GPU-h, 3 / 3
  parts rc=0: chunked MRQA **.7167** (deciding), one-chunk MRQA **.7167**, HotpotQA **.7093**; the seed-42
  twin gave .7173 / .7300 / .7127, each part within 1.3 pt. 1,500 / 1,500 rows judged per part,
  `judge_unparseable` 0 on all three (`eval_seq_206615.out:1737,3477,5197`), 0 `exceeds` in the log, 1 of
  4,500 answers above 1,200 characters, mean answer 182.6 / 183.3 / 171.5 characters. Six eval-code md5s equal
  reference read 204778's.
- **ARM Z28 SEED 43 (28,000 rows) IS TRAINED AND HEALTHY** — job 206769, COMPLETED 0:0 02:22:16 = 2.37 GPU-h,
  219 / 219 steps = 28,032 rows = 1 epoch at 38.49 s/it, config check **5 difference(s), 0 unexpected**, last
  loss **.6771** below its own first point **.8048** (seed-42 twin .6718), model saved.
- **ARM Z28 SEED 42's READ IS COMPLETE AND HEALTHY** — job 206768, COMPLETED 0:0 03:18:20 homer-012 =
  3.31 GPU-h, 3 / 3 parts rc=0: chunked MRQA **.7087**, one-chunk **.7107**, HotpotQA **.6900**; 1,500 / 1,500
  judged per part, `judge_unparseable` 0, 0 `exceeds`, 0 of 4,500 answers above 1,200 characters, mean answer
  182.6 / 184.2 / 168.3 characters, six md5s equal 204778's.
- `provisional:` **GATE 2's FIRST DECIDING DIFFERENCE, SEED 42 ONLY — S2 (100,000 rows) − Z28 (28,000 rows)**,
  same start `expQ/firstshot/D/model`, same recipe, same seed, n 1,500 paired per set: deciding chunked MRQA
  **+0.9 pt** [−1.1, +2.9] p .434 (124 / 111) — inside the band; HotpotQA **+2.3 pt** [+0.2, +4.4] p .042
  (149 / 115) — **clears the law's bar on that set at this seed**; one-chunk MRQA +1.9 pt [+0.1, +3.8]. The
  HotpotQA gain is all in bridge questions **+3.3 pt** [+0.8, +5.6] p .009; comparison −1.7 pt. On MRQA only
  BioASQ moves (+4.0 pt) and TextbookQA moves the other way (−4.8 pt). File
  `expQ/textonly/gate2/gate2_s42_Z28_pairings.txt`; jobs 206055 and 206768. **The law needs both seeds**: the
  seed-43 read is job 206850, launched this wake.
- **The law's THIRD prediction is already WRONG on MRQA at seed 42** and `CAMPAIGN.md:164` now says so (it
  predicted 100,000 rows beat 28,000 "by more than +2 to +5 pt on MRQA"; measured +0.9 pt, inside the band).
- **THE GAP TO THE UNCOMPRESSED DECODER, paired per question, n 1,500 per reading, all p .000** — fourteen
  readings of the rungs that HAVE a pretraining stage, **every one between +7.7 and +12.2 pt, every interval
  above zero** (`gate1_s42_gap_to_uncompressed.txt`, `gate1_s43_gap_to_uncompressed.txt:33-46`,
  `gate2_s42_Z28_pairings.txt`). The arm with NO pretraining is a different order of magnitude and is stated
  separately: 41.6 to 51.9 pt behind. (This replaces the wake-11 sentence the verifier marked unsupported,
  which said "every rung" and so silently included arm F.)

  | reading (uncompressed − rung) | chunked MRQA (pt) | MRQA one chunk (pt) | HotpotQA k=10 (pt) |
  |---|---|---|---|
  | S1, seed 42 | **+9.3** [+7.1, +11.7] | +8.9 [+6.7, +11.2] | **+10.4** [+8.1, +12.7] |
  | S1, seed 43 | **+9.9** [+7.7, +12.3] | +7.7 [+5.6, +10.1] | **+9.3** [+6.9, +11.7] |
  | S2, seed 42 | **+8.9** [+6.7, +11.2] | +7.7 [+5.6, +9.9] | **+9.9** [+7.5, +12.3] |
  | S2, seed 43 | **+9.0** [+6.9, +11.3] | +9.0 [+7.0, +11.1] | **+10.3** [+7.8, +12.6] |
  | Z28 (28,000 rows), seed 42 | **+9.8** [+7.6, +12.0] | — | **+12.2** [+9.6, +14.7] |

  **No rung meets the owner's 2-pt good-enough bar at either seed**; the smallest gap on record is 7.7 pt.
- **ARM F's collapse replicates at both seeds** — job 206225: chunked MRQA .3907, one-chunk .4000, HotpotQA
  .3127 at seed 43 against .3780 / .3767 / .2927 at seed 42 (seed-to-seed differences +1.3 / +2.3 / +2.0 pt).
  Both seeds sit 31.7 to 41.5 pt below S1.
- **Where the gain of pretraining sits replicates across seeds** (chunked MRQA, 250 questions per source,
  s42 / s43): RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP **+40.8 / +38.0**, RACE
  **+36.8 / +37.2** — the sources that need the passage — against TextbookQA **+8.8 / +6.8** and BioASQ
  **+20.8 / +18.4**. HotpotQA bridge **+50.2 / +49.2**, comparison **+7.3 / +6.9**.
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F
  s42, p .902) and −0.5 pt (arm S1 s42, p .621), while the July text-only model the test must register gives
  **+8.8 pt** [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full** (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a
  self-pair and recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13 %** of MRQA's questions
  and 0.00 % of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked
  MRQA read registers **+2.7 pt** [+0.9, +4.5] (job 204966).
- `provisional:` **the text-pretrained 100,000-row rung beats this project's previous best text model on
  HotpotQA at both seeds**: S1 − `ft_Tfull` +3.3 pt [+0.9, +5.8] p .011 (s42) and +4.3 pt [+1.9, +6.9] p .001
  (s43); on MRQA the two are level. Kept provisional, as the verifier asked: `ft_Tfull` is not an arm of this
  campaign and differs in start weights, training set and stage set at once — a waypoint, not a controlled
  comparison.

**Open, and running** (3 cells; **2 of 2 submissions used this wake**)
- **Arm L seed 42 (lr 2e-5) — job 206616**, RUNNING on homer-006, **517 / 781 steps** at 14:40 (66,176 rows of
  99,936 = 0.66 epoch) at 39.97 s/it, 0 NaN / 0 OOM / 0 traceback, config check 4 / 0 unexpected, loss falling
  .8212 → .6294. Ends ≈ 17:35 inside its `--time 11:00:00`.
- **Arm Z28 seed 43's three-part read — job 206850**, launched this wake, `-p gpu-be -x homer-[005-009]
  --requeue --time 4:20:00`, `--env MNT=512 --env PX=1003520`. Argv for argv the seed-42 twin 206768's line,
  only the model dir changed. It closes gate 2's first deciding difference. Lands ≈ 18:15.
- **Arm L seed 43 — job 206851**, launched this wake, `-p gpu --requeue --time 11:00:00`, the committed line
  `scripts/textonly/ft_to.sbatch L 43`, only the seed argument differing from 206616. Trainings in flight
  **2 of CAMP_MAX_TRAIN=2**. Ends ≈ 23:45.
- **Not started:** arm L's two reads (one per seed, ≈ 3.3 GPU-h each), Z500 (round 3, behind the owner
  checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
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
| 206339 | read of arm S1 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:29 | 3 / 3 parts | 3.31 GPU-h; .7073 / .7293 / .7193 |
| 206340 | arm Z28 seed 42, full cell (28,000 rows) | ended COMPLETED 0:0, `best` | 2:23:43 | 219 / 219 steps | 2.40 GPU-h; last loss .6718 |
| 206228 | arm S2 seed 43, full cell | ended COMPLETED 0:0, `best` | 8:39:33 | 781 / 781 steps | 8.66 GPU-h; last loss .5654 |
| 206615 | read of arm S2 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:15:52 | 3 / 3 parts | 3.26 GPU-h; .7167 / .7167 / .7093 |
| 206768 | read of arm Z28 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:20 | 3 / 3 parts | 3.31 GPU-h; .7087 / .7107 / .6900 |
| 206769 | arm Z28 seed 43, full cell (28,000 rows) | ended COMPLETED 0:0, `best` | 2:22:16 | 219 / 219 steps | 2.37 GPU-h; last loss .6771 |
| 206616 | arm L seed 42, full cell (lr 2e-5) | RUNNING homer-006 | 5:46 | **517 / 781 steps** | ends ≈ 17:35 |
| 206850 | read of arm Z28 seed 43 (3 parts) | submitted this wake | — | 0 / 3 parts | `-p gpu-be --time 4:20:00`; lands ≈ 18:15 |
| 206851 | arm L seed 43, full cell (lr 2e-5) | submitted this wake | — | 0 / 781 steps | `-p gpu --time 11:00:00`; ends ≈ 23:45 |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds | nothing — it is the floor of gate 1's first difference, closed |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds: .7133 / .7180 / .7080 and .7073 / .7293 / .7193 | nothing for gate 1; candidate for gate 3's reference |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds: .7173 / .7300 / .7127 and .7167 / .7167 / .7093 | nothing — gate 1 is closed in full; candidate for gate 3 |
| Z28 28,000 rows, s42 | trained and read | paired: gate 2's first difference at seed 42, +0.9 / +2.3 pt |
| Z28 s43 | trained (206769); read 206850 running | pair S2(100k) − Z28(28k) at seed 43 when it lands ≈ 18:15 — that CLOSES gate 2's size difference |
| L lr 2e-5, s42 | training (206616), 517 / 781 | health list ≈ 17:35, then launch its read (3.3 GPU-h) |
| L s43 | training (206851), launched this wake | health list ≈ 23:45, then launch its read |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h. Gate 1 put arm F **31.7 to 41.5 pt** under S1, nowhere near ±2 pt, so the law's rule at `CAMPAIGN.md:78` selects **option (ii)** — 500,000 rows with NO pretraining, the paper's recipe at the paper's size. The checkpoint is written when gate 2's table is complete (the law requires the 28k / 100k / lr table in it), i.e. after arm L's two reads; it must also carry the budget, since Z500 at two seeds is ≈ 97 GPU-h on top of ≈ 108 |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**. Four jobs finished COMPLETED 0:0 and all four passed their
  health list (above): 2 trainings (781 / 781 and 219 / 219 steps, 0 NaN / 0 OOM / 0 traceback, config check
  0 unexpected, loss below its own first point) and 2 reads (3 / 3 parts rc=0, 1,500 / 1,500 judged per part,
  `judge_unparseable` 0, 0 `exceeds`, six eval-code md5s equal reference read 204778's).
- Spend **80.6 of 185 GPU-h** on finished cells (63.0 + 8.66 + 3.26 + 3.31 + 2.37); **20.7 more booked** in
  flight (206616 8.7 of which 5.8 spent, 206850 3.3, 206851 8.7). **Cells 22 of 30.**
- **Forward-looking budget, not a blocker today:** arm L's two reads add ≈ 6.6 GPU-h over 2 more cells, so
  round 2 finishes at ≈ **108 of 185 GPU-h and 24 of 30 cells**. Z500 at two seeds is ≈ 97 GPU-h, i.e. ≈ 205
  total — past the budget, which is why the owner checkpoint must carry the budget as well as the start.
- **Submissions 2 of 2 used**: 206850 (the read gate 2 needs at its second seed) and 206851 (arm L seed 43,
  launched now because its seed-42 twin is 517 / 781 steps in and healthy, so the recipe is proven alive
  before the second seed is spent).
- No code was written or edited this wake (only `campaign_textonly/CAMPAIGN.md` markings,
  `docs/textonly_reference.md`, this file and the two pairing files under `expQ/textonly/`), so nothing is
  owed `--after-commit` and the code review is empty.
- Deliverable `docs/textonly_reference.md`: **rewritten whole** this wake with gate 1's second difference at
  both seeds, gate 2's first difference at seed 42, the eight trained rungs' health table and the fourteen
  paired gap readings. `expmon display --exp textonly` refreshed (22 rows).

**Verifier finding of wake 11 (1 unsupported) and what this wake did.** *Unsupported* — the TL;DR's "Every
rung measured so far sits 7.7 to 10.4 points below the uncompressed decoder", which silently excluded arm F
(about 43 pt below). **Fixed**: the gap bullet and the TL;DR now say "every rung **that has a pretraining
stage**", give the range as **+7.7 to +12.2 pt** over fourteen readings (the four new ones added this wake
widened it), and state arm F's 41.6 to 51.9 pt separately.

## Blockers / needs the owner
**ONE question, in BLOCKED.md (written wake 8, unanswered): should the +2-point pass bar of gates 1 and 2 be
read on the two seeds pooled (3,000 questions) instead of at each seed separately?** Cost of the recommended
option: **0 GPU-hours**; it weakens no judge, no guard and no hard rule, and restores two lines of
`CAMPAIGN.md` if undone. It has **not** changed anything decided so far: gate 1's two differences read the
same per seed and pooled. It still matters for gate 2, whose first difference clears the bar on one set at one
seed. The law stands as written until the owner answers; every gate closing meanwhile is reported under both
readings.

## What the next wake does
1. **Health-list arm L seed 42 (job 206616)** when it ends ≈ 17:35: 781 / 781 steps = 99,936 rows = 1 epoch,
   0 NaN / 0 OOM / 0 traceback, config check 0 unexpected (`hf_training.learning_rate` 1e-4 → 2e-5 is
   allow-listed), last loss below its own first point.
2. **Launch arm L seed 42's three-part read** (the same nine settings, `--time 4:20:00`, `-p gpu-be
   --exclude=homer-[005-009]`), within CAMP_MAX_SUBMIT_PER_WAKE=2.
3. **Pair gate 2's FIRST deciding difference at seed 43 — S2(100,000 rows) − Z28(28,000 rows)** (CPU,
   0 GPU-h) as soon as read 206850 lands ≈ 18:15, into `expQ/textonly/gate2/gate2_s43_Z28_pairings.txt`, and
   add Z28's seed-43 gap to the uncompressed decoder in the same pass. With seed 42's +0.9 / +2.3 pt that
   **closes gate 2's size difference**: the bar needs ≥ +2 pt with the CI above 0 on MRQA **or** HotpotQA at
   BOTH seeds, so HotpotQA at seed 43 decides whether 100,000 rows are recommended over 28,000.
4. **Health-list arm L seed 43 (206851)** when it ends ≈ 23:45 and launch its read.
5. When arm L's two reads are in, **close gate 2's rate difference**, then **write the Z500 owner checkpoint**
   (BLOCKED.md) with gate 1's table, gate 2's complete table, option (i) vs option (ii) — the law's rule
   selects **(ii)** because arm F is nowhere near ±2 pt of S1 — and the budget, which 90 GPU-h overruns.
6. If the owner has answered the bar question, apply his words exactly and re-read the closed gates under the
   chosen form; if not, keep both readings in every table.
