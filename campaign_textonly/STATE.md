# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 17 · 2026-12-27 23:34 · model claude-opus-5 · reason: the owner's REQUEST arrived (plus an empty GATE
and one hand-off) · window to 2027-03-24

**This wake executed the owner's REQUEST of 2026-12-27 23:09, both answers, and deleted it. (1) Every pass
bar of this law now reads the two training seeds POOLED into one 3,000-question test, at the same +2-point
level; `CAMPAIGN.md` gates 1 and 2 are rewritten accordingly. (2) The 500,000-row rung is LAUNCHED in the
form the owner chose — the paper's recipe at the paper's size, NO pretraining, one seed (job 207829, running,
about 40 hours), with its three-part text read chained behind it (job 207830). 2 of 2 submissions used.
No code was written or edited, so nothing is owed `--after-commit` and no code review is due. BLOCKED.md is
deleted: nothing waits on the owner. NEXT is `wake-when job:207829,207830 max 20h`.**

## TL;DR — where this leaves the question (readable as an email)

**One pretraining stage before the question finetune is what makes compression work on plain text at all
(+31.7 to +41.5 points, question by question, at both seeds); which corpus that stage used does not matter
(all four readings inside ±2 points); the learning rate does not matter (+0.5 to −1.0 points). NEW this wake,
and the one thing the owner's pass-bar answer touches: tripling the question rows from 28,000 to 100,000 is
worth +1.97 points pooled on multi-hop text — 290 questions won against 231 lost, 59 net of 3,000 pairs —
which is 0.03 of a point BELOW the +2-point level, one net question short, with its interval above zero. So
100,000 rows are still NOT recommended over 28,000; what the pooled shape changes is that 28,000 can now be
NAMED the recommended size (pooled, both of its steps up are inside ±2 points), where the per-seed form
named none. The text-only reference the owner asked for is written and unchanged: arm S2 (page pretraining +
the pinned 100,000-row finetune), out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, still
8.9 to 10.3 points behind the same decoder reading the text uncompressed — four to five times the owner's
2-point good-enough bar, met by no rung. The last rung is now RUNNING: all 452,959 published question rows
with no pretraining at all, one seed, asking whether 4.5 times the rows build the connector that 100,000
rows could not (the same recipe at 100,000 rows answers 37.8 % / 29.3 %). Spend 110.3 of 185 GPU-hours on
finished cells, about 43 more committed to the two jobs now in flight; 28 of 30 cells. Nothing waits on the
owner.**

## What the owner's REQUEST changed, exactly (both items executed this wake)

**1. The shape of every pass bar — applied, 0 GPU-hours.** Owner's words: *"do as recommended"* → option 1 of
`BLOCKED.md` section 1: the +2-point level stays and is read on the two seeds POOLED (pooled difference ≥
+2 pt, pooled 95 % interval above 0, both seeds positive; matching pooled forms for "nothing registered" and
"it hurts"). Written into `CAMPAIGN.md` gate 1 (the three readings), gate 2 (size and rate) and the
prediction paragraph; the per-seed readings are still computed and reported beside the pooled one.
**It changes no verdict of this campaign**, for a reason only found this wake: see the next bullet.

**2. The 500,000-row rung — launched, one seed.** Owner's words: *"do as recommended"* → reply `Z500 (ii) one
seed`: 500,000 rows with NO pretraining at seed 42, about 43 GPU-hours, inside the budget; a second seed only
if seed 42 lands within 10 points of the text-pretrained rung, and it comes back to the owner first because
it overruns the budget. Launched as job **207829** (`scripts/textonly/ft_to.sbatch Z500 42` with
`--env START_ARM=F`, the committed launcher unchanged), read chained as **207830**.

**Settled**
- **THE POOLED BAR DOES NOT MAKE 100,000 ROWS WORTH THEIR COST — it misses by one net question of 3,000.**
  The deciding pooled reading, S2(100,000 rows) − Z28(28,000 rows) on multi-hop text at 10 paragraphs,
  n **3,000** question-seed pairs (`expQ/textonly/gate2/gate2_pooled_Z28_pairings.txt`, built from jobs
  206055 + 206768 and 206615 + 206850): **+1.97 pt**, 95 % CI [+0.5, +3.4], McNemar p **.011**, **290 won /
  231 lost = 59 net of 3,000 = 0.01967**. The file prints `+0.020` because it rounds to three decimals; the
  bar is +0.020 exactly, so the printed line sits ON the bar while the measured value is **below** it. The
  pisco chat's independent recompute (hand-off `18bc08`, job **207818**,
  `expQ/evalcheck/bar_review/bar_review.txt` section 1) gives the same **+1.97** [+0.3, +3.5] per question.
  Pooled chunked MRQA is **+1.07 pt** [−0.3, +2.5] p .152 (250 / 218). **Verdict under the owner's pooled
  bar: 100,000 rows are NOT recommended over 28,000** (level missed), **and 28,000 IS now the recommended
  size** — pooled, both of its steps to the next size up are inside ±2 pt, which the per-seed form denied
  (seed 42's +2.3 pt put it outside). Direction positive in all four per-seed readings, interval above zero:
  the step is real, and smaller than the level this law calls worth its cost.
- **GATE 2's LEARNING-RATE DIFFERENCE IS CLOSED AND UNCHANGED BY THE NEW BAR.** L (lr 2e-5) − S2 (lr 1e-4),
  same start, same 100,000 rows, n 1,500 paired per set per seed: chunked MRQA +0.5 pt [−1.4, +2.5] p .643
  and −0.3 pt [−2.3, +1.6] p .791; HotpotQA −0.1 pt [−2.2, +1.9] and −1.0 pt [−3.1, +1.1]. **Pooled
  (n 3,000): +0.1 pt [−1.3, +1.5] chunked MRQA and −0.6 pt [−2.0, +0.9] HotpotQA**
  (`gate2_pooled_L_pairings.txt`). No difference registered either way; the page chain's 2e-5 stands.
  Jobs 206866 + 206055 (s42) and 206867 + 206615 (s43).
- **GATE 1 IS CLOSED IN FULL AND READS THE SAME UNDER THE POOLED BAR.** **S1 − F**: chunked MRQA +33.5 pt
  [+30.7, +36.4] and +31.7 pt [+28.9, +34.3]; HotpotQA +41.5 pt [+38.7, +44.4] and +40.7 pt [+37.7, +43.8],
  all p .000, n 1,500 per reading → text pretraining earns its place, sixteen to twenty times the bar.
  **S2 − S1**: +0.4 / +0.9 pt chunked MRQA and +0.5 / −1.0 pt HotpotQA → all four inside ±2 pt, "no
  difference registered"; a pooled estimate lies between two per-seed estimates that are themselves inside
  the band, so the pooled reading is the same.
- **THE REFERENCE'S WRONG-DOCUMENT FLOOR, BOTH SETS, PAIRED** (unchanged from wake 16):
  `expQ/textonly/ft_S2_s42/model` answering the same questions from **another question's documents** scores
  out-of-domain text **.1260** (job 206936 part 1, `eval_seq_206936.out:1730`) and multi-hop text **.0947**
  (job 206990, `eval_seq_206990.out:1715`), n 1,500 each; paired against the page model it replaces
  (`ft_D_s42`, job 204875, same sets and argv, .2567 / .2400): **−13.1 pt** [−15.1, −10.9] (48 won / 244
  lost) and **−14.5 pt** [−16.6, −12.4] (40 / 258), McNemar **p .000** both
  (`expQ/textonly/nodoc/floor_S2_minus_D_{mrqa,hotpotqa}.txt`). The reference answers from the decoder's own
  memory far less often, so its .7173 / .7127 is more credible, not less.
- **GATE 3's REFERENCE IS WRITTEN** (`docs/textonly_reference.md`, Table 3): **arm S2** — page pretraining
  (`expQ/firstshot/D/model`) + the pinned 100,000-row finetune at lr 1e-4, models `expQ/textonly/ft_S2_s42/model`
  and `ft_S2_s43/model`, **chunked MRQA .7173 / .7167, HotpotQA .7127 / .7093**, gap to the uncompressed
  decoder 8.9 / 9.0 and 9.9 / 10.3 pt (paired, all p .000), 8 tokens per slot / 53.3 slots per question,
  23.9 GPU-h for the pair, git `29dfced`. Tie-break, not a measured win: S2 is the only rung within 0.4 pt of
  the best at both seeds (143.0 / 142.6 of 200) and has the highest two-seed total (285.6). **It can no longer
  be re-opened by the rung now running**: gate 3 picks the best rung *at both seeds*, and the owner funded
  Z500 at ONE seed. Kept `provisional:` only for that one contingency (if the owner later funds seed 43).
- **THE GAP TO THE UNCOMPRESSED DECODER**, paired per question, n 1,500 per reading, all p .000: twenty-three
  readings of the rungs that HAVE a pretraining stage, every one between **+7.7 and +12.2 pt**. **No rung
  meets the owner's 2-pt good-enough bar at either seed.** Arm F (no pretraining) is +40.7 to +51.9 pt behind.
- **Gate 0 stays closed in full**: 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.0 on a self-pair and
  recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 %
  of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked MRQA read
  registers +2.7 pt [+0.9, +4.5] (job 204966).
- **Where the gain of pretraining sits replicates across seeds** (chunked MRQA, 250 questions per source,
  s42 / s43): RelationExtraction +48.4 / +45.6 pt, DuoRC +45.6 / +44.0, DROP +40.8 / +38.0, RACE +36.8 / +37.2
  against TextbookQA +8.8 / +6.8 and BioASQ +20.8 / +18.4. HotpotQA bridge +50.2 / +49.2, comparison
  +7.3 / +6.9.
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F
  s42, p .902) and −0.5 pt (arm S1 s42, p .621), while the July text-only model the test must register gives
  **+8.8 pt** [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- `provisional:` **the text-pretrained 100,000-row rung beats this project's previous best text model on
  HotpotQA at both seeds**: S1 − `ft_Tfull` +3.3 pt [+0.9, +5.8] p .011 (s42) and +4.3 pt [+1.9, +6.9] p .001
  (s43); on MRQA the two are level. Kept provisional, as the verifier asked: `ft_Tfull` is not an arm of this
  campaign and differs in start weights, training set and stage set at once — a waypoint, not a control.

**Open, and running** (**2 of 2 submissions used this wake**)
- **Job 207829 — the 500,000-row rung, seed 42, no pretraining.** RUNNING on homer-005 since 23:41.
  3,539 steps = 452,959 rows seen = **1 epoch** of the whole published set, effective batch 128, lr 1e-4,
  CML 256 / DML 512, `save_steps` 500 (so a preemption resumes). Measured at launch: step 2 took **40 s**,
  and steps 6→7 **42 s** apart — the regime of the five finished 781-step cells (39.7–41.1 s/step) — so it
  projects **39 to 41 h** inside its `--time 2-12:00:00` wall with about 19 h of slack. First log checks:
  3,539 steps confirmed, config check **15 difference(s), 0 unexpected -> OK**, **0 matches for `error` or
  `traceback`**. Model will be `expQ/textonly/ft_Z500fromF_s42/model`.
- **Job 207830 — its three-part text read.** PENDING (Dependency), `--dependency afterok:207829`, so it cannot
  run on a failed cell. Argv for argv the line of the five finished reads, `--env MNT=512 --env PX=1003520`,
  `-p gpu-be --exclude=homer-[005-009] --requeue`, `--time 4:20:00` (the slowest finished read of this exact
  line, 3:27:15, × 1.25). Expect ≈ 3.2 GPU-h.
- **How that rung will be read — fixed in the law BEFORE it lands** (`CAMPAIGN.md` gate 2): deciding, one knob,
  **Z500fromF − F(100,000 rows)** at seed 42 (jobs 205119 + 205741; both start from a new model built from the
  config, only the rows differ). Reported, and the owner's condition for a second seed, **Z500fromF −
  S1(100,000 rows)** (jobs 205120 + 205955). **Not** read as gate 2's size clause: it differs from S2 in rows
  AND start at once, so **the size question stays unanswered above 100,000 rows on the page chain's start** —
  a recorded limit of this campaign, not a result. At one seed no pooled verdict is possible.

## Failures this wake
**None.** `expmon check` prints no ✗ line for this campaign; every cell it has launched ended with a verdict
(25 `best`, 1 `closed`), and the two new jobs are healthy at their first look.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| **207829** | **Z500 from F, seed 42 — the whole published set, no pretraining** | **RUNNING** | 10 min at the wake’s end | 7 / 3,539 steps | 42 s/step measured, projects ~41 h of a 60 h wall; config check 0 unexpected |
| **207830** | **read of Z500 from F, seed 42 (3 parts)** | **PENDING (Dependency)** | — | — | `afterok:207829`; ≈ 3.2 GPU-h when it runs |
| 205119 | arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h |
| 205741 | read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h |
| 205955 | read of arm S1 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; .7133 / .7180 / .7080 |
| 205740 | arm S2 seed 42, full cell — **gate 3's reference** | ended COMPLETED 0:0, `best` | 8:45:32 | 781 / 781 steps | 8.76 GPU-h |
| 206055 | read of arm S2 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:13:12 | 3 / 3 parts | 3.22 GPU-h; .7173 / .7300 / .7127 |
| 205956 | arm F seed 43, full cell | ended COMPLETED 0:0, `best` | 8:54:19 | 781 / 781 steps | 8.91 GPU-h |
| 206225 | read of arm F seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 2:23:54 | 3 / 3 parts | 2.40 GPU-h (+1.5 lost to one preemption); .3907 / .4000 / .3127 |
| 206056 | arm S1 seed 43, full cell | ended COMPLETED 0:0, `best` | 8:43:45 | 781 / 781 steps | 8.73 GPU-h; last loss .5711 |
| 206339 | read of arm S1 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:29 | 3 / 3 parts | 3.31 GPU-h; .7073 / .7293 / .7193 |
| 206340 | arm Z28 seed 42, full cell (28,000 rows) | ended COMPLETED 0:0, `best` | 2:23:43 | 219 / 219 steps | 2.40 GPU-h; last loss .6718 |
| 206228 | arm S2 seed 43, full cell — **gate 3's reference** | ended COMPLETED 0:0, `best` | 8:39:33 | 781 / 781 steps | 8.66 GPU-h; last loss .5654 |
| 206615 | read of arm S2 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:15:52 | 3 / 3 parts | 3.26 GPU-h; .7167 / .7167 / .7093 |
| 206768 | read of arm Z28 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:20 | 3 / 3 parts | 3.31 GPU-h; .7087 / .7107 / .6900 |
| 206769 | arm Z28 seed 43, full cell (28,000 rows) | ended COMPLETED 0:0, `best` | 2:22:16 | 219 / 219 steps | 2.37 GPU-h; last loss .6771 |
| 206616 | arm L seed 42, full cell (lr 2e-5) | ended COMPLETED 0:0, `best` | 8:46:19 | 781 / 781 steps | 8.77 GPU-h; last loss .6223 |
| 206850 | read of arm Z28 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:10 | 3 / 3 parts | 3.30 GPU-h; .7040 / .7180 / .6927 |
| 206851 | arm L seed 43, full cell (lr 2e-5) | ended COMPLETED 0:0, `best` | 8:38:28 | 781 / 781 steps | 8.64 GPU-h; last loss .6149 |
| 206866 | read of arm L seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:10:39 | 3 / 3 parts | 3.18 GPU-h; .7227 / .7267 / .7113 |
| 206867 | read of arm L seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:10:44 | 3 / 3 parts | 3.18 GPU-h; .7133 / .7253 / .6993 |
| 206936 | floor read of gate 3's reference (2 parts) | ended TIMEOUT 0:0, `closed` | 1:20:04 | 1 / 2 parts | 1.33 GPU-h; part 1 kept, MRQA floor .1260 |
| 206990 | floor read of gate 3's reference, part 2 only | ended COMPLETED 0:0, `best` | 1:17:22 | 1 / 1 part | 1.29 GPU-h; HotpotQA floor .0947 |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts ·
  **207818** (new, this wake) the pisco chat's bar review, whose per-question recompute of the pooled size
  difference this wake used and credited.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds | nothing — closed; it is now the CONTROL of the running rung |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds | closed; it is the owner's "within 10 points" yardstick for funding a second seed of Z500 |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; floor measured on both sets | **closed — it IS gate 3's reference** |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed: under the pooled bar it is the RECOMMENDED size**; the step up to 100,000 rows is +1.97 pt pooled, below the +2 pt level |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered per seed or pooled; the page chain's 2e-5 stands |
| **Z500 from F, seed 42** | **RUNNING (207829), read chained (207830)** | when both end: health-list the cell, pair it against arm F s42 (deciding) and arm S1 s42 (reported), write the result into `docs/textonly_reference.md`. A second seed is the owner's call and overruns the budget — ask only if seed 42 lands within 10 pt of S1 |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **no ✗ line for this campaign.**
- Job 207829 at its first look: **the law's config gate PASSED** — `[config_check] 15 difference(s), 0
  unexpected -> OK` (`expQ/textonly/ft_to_207829.out:15-32`; the 15 are `data.samples` 100,000 → 500,000,
  `save_steps` 1,000 → 500 and the 13 keys of the `model.init_args` block the no-pretraining start needs, every
  one on this law's allow-list). 7 / 3,539 steps at the wake's end, steps 6→7 **42 s apart**, **0 matches for
  `error` / `traceback`** in its own log, FACTORS line written, `expQ/textonly/ft_Z500fromF_s42/` created.
  At 42 s/step the cell projects **41.3 h** against its 60 h wall. `data.samples=500000` on a set of
  453,023 rows is safe by construction — `pisco/train.py:202` takes `min(len(ds), samples)` — and 452,959 rows
  after the 64-row in-training eval split is exactly the 3,539 steps the law budgeted.
- Landing checks before the launch: `gpucap land a100 1` = **yes, 10 free nodes**, gpu QOS 1 of 8 used; disk
  **2.0 T free** against a 200 G floor; partition `gpu` time limit 15 days, so `2-12:00:00` is accepted as the
  law asks. Trainings of this campaign in flight **1 of CAMP_MAX_TRAIN=2**. Date inside CAMP_UNTIL.
- **Submissions 2 of 2 used. Cells 28 of 30.** Spend 110.3 of 185 GPU-h finished + ≈ 43 h committed.
- **No code was written or edited this wake**, so nothing is owed `--after-commit` and no code review is due.
  Files written: `campaign_textonly/CAMPAIGN.md` (gate 1's three readings, gate 2's readings and the new Z500
  clause, the prediction paragraph's resolved size verdict), `docs/textonly_reference.md` (status block, the
  gate-2 size section and its verdict, the two bar statements, the ladder table's Z500 row, a new section on
  how the running rung will be read, Table 3's provisional note), `campaign_textonly/known_issues.md` (one new
  row), this file. Deleted: `campaign_textonly/BLOCKED.md` (both questions answered) and the executed
  `REQUEST`.
- **The pooled read is CPU-only on files already on disk** (hard rule 9 allows it): no GPU-hour was spent
  settling the bar question.
- `expmon display --exp textonly` refreshed (**28 rows**). It still writes "0 results + 28 runs — no results
  table"; that is the open expmon defect `a95163a1` (already +1'd), so the deliverable table lives in
  `docs/textonly_reference.md` by hand.
- **The "PROMISING, then ONE repeat" rule** (`CAMPAIGN.md`) was re-checked against the size reading: +1.97 pt
  pooled with p .011 is positive at both seeds and clears a sign test, but it is a difference between two
  rungs of the SAME ladder rather than an arm proposed for adoption, and the law's own size clause now names
  28,000 — so no repeat on `longdoc_text_1500` is opened. Recorded here so the next wake does not re-open it.
- Two expmon issues filed: a **+1** on `5ed90ed7` (an empty `GATE` file wakes a loop with no instruction and
  no documented lifetime — one arrived with this REQUEST and was left in place) and a **new defect**
  (`scripts/paired_judge.py` prints the difference rounded to 3 decimals, so +0.01967 reads as "+0.020" and
  looks exactly ON a +2-pt bar; it should print 4 decimals and the net count).

**Verifier findings of wake 16 (0 unsupported, 3 provisional) and what this wake did.** All three were
re-derived by the verifier itself and confirmed exact. (1) *The floor read on both sets, paired* — stays
`provisional:` by its own terms: it compares two models that differ in more than one thing, so it is stated as
a property of the reference against the page model it replaces, never as a cause. (2) *Gate 3's reference* —
stays `provisional:`, now for a narrower reason than before: the running rung has one seed and gate 3 needs
both, so only a second seed the owner has not funded could re-open the choice. (3) *The `ft_Tfull` comparison*
— stays `provisional:` on purpose; `ft_Tfull` is a waypoint, not an arm of this campaign.

## Blockers / needs the owner
**None.** Both standing questions were answered by the owner's REQUEST of 2026-12-27 23:09 and executed this
wake; `BLOCKED.md` is deleted. The only thing that could go back to the owner is the **second seed of the
500,000-row rung**, and only if the first seed lands within 10 points of the text-pretrained rung — the owner
set that condition himself, and it overruns the 185-GPU-hour budget, so the wake launches nothing there on its
own. An empty `GATE` file (0 bytes, written with the REQUEST) is left in place: it is an owner file and carries
no instruction.

## What the next wake does
1. **When 207829 ends**: health-list it against the law's bars — 3,539 / 3,539 steps = 452,959 rows = 1 epoch,
   0 NaN in the logged loss, 0 OOM, 0 traceback, config check 0 unexpected, last-10 training loss below the
   run's own first logged point (arm F's start is a random connector, so a run whose loss never falls below its
   first point is `closed "collapse"`). If it ended TIMEOUT with a newer `checkpoint-N`, the pre-authorised
   resume applies (same recipe, it resumes; max 4 resume relaunches) and **207830 must be re-submitted**,
   because `afterok` will not fire on a TIMEOUT.
2. **When 207830 ends**: check 3 / 3 parts `rc=0`, 1,500 / 1,500 rows judged per part, `judge_unparseable` 0,
   0 `exceeds` in the LOG, six eval-code md5s equal job 204778's. Then pair with `scripts/paired_judge.py`
   (CPU, 0 GPU-h): **deciding** against arm F seed 42 (`expQ/textonly/ft_F_s42/eval/`, jobs 205119 + 205741),
   **reported** against arm S1 seed 42 (205120 + 205955) and against the reference S2 seed 42.
3. **Write the result into `docs/textonly_reference.md`** (ladder table row, the new section on this rung, the
   spend line) and `expmon note` it. If seed 42 lands within 10 points of arm S1, write ONE question to the
   owner for the second seed (≈ 43 GPU-h, which overruns the budget); otherwise record that the condition
   failed and close the rung.
4. **Then the campaign's stop rule is met** (gates 1 and 2 read, gate 3's reference written): `expmon campaign
   report` → `expmon campaign retro` → fill RETRO.md "Lessons" → one `expmon gripe -c retro` line →
   `expmon campaign standby`.
