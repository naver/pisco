# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 22 · 2026-12-31 17:10 · model claude-opus-5 · reason: `condition` (the `wake-when job:208610,208611`
contract was met) · window to 2027-03-24 · **CAMPAIGN COMPLETE — standing down this wake**

**THE LAST TWO CELLS LANDED AND THE CAMPAIGN IS FINISHED. The second training seed of the 452,959-row
no-pretraining text rung (job 208610, COMPLETED 0:0, 39.92 GPU-h) and its three-part read (job 208611,
COMPLETED 0:0, 3.36 GPU-h) both passed every health condition of the law. The pre-registered pairings ran on
CPU at 0 GPU-h: at seed 43 the rung scores .6933 out-of-domain text in 256-token chunks, .6913 as one chunk
and .6993 multi-hop text, and it REPLICATES seed 42. Pooled over the two seeds (n 3,000 question-seed pairs)
it beats the identically-built 100,000-row rung by +30.6 / +39.2 points and sits 1.97 / 1.93 points under the
text-pretrained 100,000-row rung — both inside this law's ±2-point band. `docs/textonly_reference.md` is
rewritten whole, campaign `bidi` has been told, and the retro and stand-down are this wake's last acts.
0 of 2 submissions used (cells 30 of 30), 0 GPU-h spent by the wake, nothing killed, no code written or
edited, no owner file touched.**

## TL;DR — the answer to the owner's question (readable as an email)

**On plain text, one pretraining stage before the question finetune is what makes compression work at all
(+31.7 to +41.5 points of judged answer accuracy, question by question, at both seeds) — but training on 4.5
times the question rows with no pretraining at all now gets within 2 points of it, at both seeds.** The
452,959-row no-pretraining rung answers **69.1 % out-of-domain text and 69.4 % multi-hop text** (pooled over
two seeds) against the pretrained 100,000-row rung's 71.0 / 71.4 %: a shortfall of **1.97 and 1.93 points**,
both inside this campaign's ±2-point "no difference registered" band, with one honest caveat — on the
reported one-chunk read of the same out-of-domain questions the pretrained rung is ahead by 4.0 points with
its interval above zero. Cost: **40 GPU-hours of question rows per seed and nothing else**, against a
pretraining stage measured at **about 322 GPU-hours** plus an 8.7-hour finetune. **Which pretraining corpus is
used does not matter** (all four readings inside ±2 points). **The learning rate does not matter** (+0.5 to
−1.0 points). **Tripling the question rows from 28,000 to 100,000 is worth +1.97 points pooled on multi-hop
text and +1.07 out-of-domain** — real in direction, below the +2-point level, so 28,000 stays the recommended
size. **The fixed text-only reference the owner asked for is written**: arm S2 (page pretraining + the pinned
100,000-row finetune), out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, still **8.9 to 10.3
points** behind the same decoder reading the same text uncompressed — four to five times the owner's 2-point
good-enough bar, which **no rung meets**. Final spend about **199 of 185 GPU-hours** (the overrun the owner
accepted in writing), **30 of 30 cells**, 22 wakes.

## What this wake did

**1. Health-listed the campaign's last two cells and gave each a verdict** (0 GPU-h).
Training **208610** (`ft_to.sbatch Z500 43`, `START_ARM=F`): COMPLETED 0:0 in 1-15:55:25 on homer-006 =
**39.92 GPU-h**; **3,539 / 3,539 optimizer steps = 452,959 published question rows = exactly 1 epoch**;
`restart 0`, one segment, no preemption; training loss **1.458 → last-10 mean 0.5499** (seed 42: 1.459 →
0.5677 — the same curve); **0 NaN, 0 out-of-memory, 0 traceback, 0 CUDA error** in 4,825 log lines (the two
case-insensitive "nan" hits are the letters inside *dominant* in printed sample answers); config check **16
differences, 0 unexpected**. Read **208611**: COMPLETED 0:0 in 03:21:23 on homer-012 = **3.36 GPU-h**; 3 of 3
parts `rc=0`, **1,500 / 1,500 rows judged in each**, `judge_unparseable` **0** three times, **0** `exceeds` in
the log, longest answer **693 characters** against a 512-token cap (0 answers at the cap), mean answer 174 to
189 characters, and all **six eval-code md5s identical** to reference job 204778's and to seed 42's read
207830's (checked by `diff`, not by eye). Evidence
`expQ/textonly/gate2/z500_health_208610_208611.txt`.

**2. Ran the pre-registered pairings, CPU, 0 GPU-h** — per seed and pooled, the files already on disk.
Seed 43: `expQ/textonly/gate2/gate2_s43_Z500fromF_pairings.txt`. Pooled over both seeds (n 3,000
question-seed pairs, each pooled mean checked equal to the average of its two per-seed means to 4 decimals):
`gate2_pooled_Z500fromF_pairings.txt`, with the pooled arm files under `gate2/pooled/`. The gap to the
uncompressed decoder at seed 43 and pooled: `gate2_Z500fromF_gap_to_uncompressed.txt`.

**3. Rewrote the deliverable whole.** `docs/textonly_reference.md`: new status block, the headline fact
restated at two seeds and pooled, the seed-43 training and read rows added to the health tables, the
452,959-row section rewritten with the pooled bar as its deciding row, three new gap readings (twenty-eight in
all), and the reference section's caveat kept in the open. Every `provisional:` label is gone — none is left
to carry.

**4. Told campaign `bidi`** with `expmon handoff tell` (it reads against this campaign's recorded text
reference), refreshed `expmon display --exp textonly`, filled `RETRO.md`, journalled one `expmon gripe -c
retro` line, and stood the campaign down.

**Settled**
- **4.5× THE QUESTION ROWS WITH NO PRETRAINING NEARLY REPLACE THE PRETRAINING STAGE — at BOTH seeds.** The
  452,959-row rung scores chunked MRQA **.6880 / .6933**, one chunk .6760 / .6913, HotpotQA **.6893 / .6993**
  (seed 42 / seed 43). **Deciding, one knob — rows only**, against the 100,000-row rung built the same way
  from the config, **pooled n 3,000**: **+30.6 pt [+28.7, +32.6]** chunked MRQA (1,049 won / 130 lost),
  **+29.5 pt** one chunk, **+39.2 pt [+37.1, +41.3]** HotpotQA (1,318 / 143), McNemar **p .000** on all three,
  positive at both seeds (per seed: +31.0 / +30.3 and +39.7 / +38.7). Jobs 207829 + 207830 and 208610 + 208611
  against 205119 + 205741 and 205956 + 206225, 86.9 GPU-h for the pair of seeds. Evidence
  `expQ/textonly/gate2/gate2_pooled_Z500fromF_pairings.txt`.
- **AND IT IS JUST UNDER 2 POINTS SHORT OF PRETRAINING, pooled over two seeds.** Against the text-pretrained
  100,000-row rung: **−1.97 pt [−3.4, −0.5] p .014** chunked MRQA, **−4.00 pt [−5.6, −2.5] p .000** one chunk,
  **−1.93 pt [−3.3, −0.4] p .014** HotpotQA (n 3,000 each). Per seed: −2.5 / −1.4 chunked MRQA and −1.9 / −2.0
  HotpotQA. Against gate 3's reference, pooled: −2.63 / −3.97 / −1.67 pt. **Both deciding reads are inside the
  law's ±2-point band; the one-chunk read is not** — "nearly replaces", never "replaces".
- **GATE 3's REFERENCE IS WRITTEN AND THE 452,959-ROW RUNG CANNOT REPLACE IT, now at both seeds.** Reference =
  **arm S2**, models `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, chunked MRQA **.7173 / .7167**,
  HotpotQA **.7127 / .7093**, gap to the uncompressed decoder 8.9 / 9.0 and 9.9 / 10.3 pt (paired, all p .000),
  8 tokens per slot / 53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`. The 452,959-row rung
  sums 137.7 (s42) and 139.2 (s43) of 200 against the reference's 143.0 and 142.6, and loses the pooled paired
  test on both sets. Kept in the open: read literally, "highest at both seeds" picks no rung (arm L leads at
  seed 42 with 143.40, arm S1 at seed 43 with 142.66); S2 is the two-seed-total tie-break (285.60 of 400) and
  the three candidates are 0.40 / 0.06 pt apart — inside the measured seed spread.
- **GATE 1 IS CLOSED IN FULL AND READS THE SAME UNDER EVERY BAR.** **S1 − F**: chunked MRQA +33.5 pt
  [+30.7, +36.4] and +31.7 pt [+28.9, +34.3]; HotpotQA +41.5 pt [+38.7, +44.4] and +40.7 pt [+37.7, +43.8],
  all p .000, n 1,500 per reading → text pretraining earns its place, sixteen to twenty times the bar.
  **S2 − S1**: +0.4 / +0.9 pt chunked MRQA and +0.5 / −1.0 pt HotpotQA → all four inside ±2 pt, "no difference
  registered". Jobs 205119/205741, 205120/205955, 205740/206055 and 205956/206225, 206056/206339,
  206228/206615.
- **THE POOLED BAR DOES NOT MAKE 100,000 ROWS WORTH THEIR COST — it misses by one net question of 3,000.**
  S2(100,000 rows) − Z28(28,000 rows) on multi-hop text, n **3,000** pairs: **+1.97 pt** [+0.5, +3.4],
  McNemar p **.011**, 290 won / 231 lost. Pooled chunked MRQA **+1.07 pt** [−0.3, +2.5] p .152 (250 / 218).
  **Verdict of record: 28,000 rows are the recommended size.** The recommendation turns on 0.03 pt against a
  pooled standard error of 0.76 pt; the direction (positive at all four per-seed readings) is not in doubt.
  Evidence `gate2_pooled_Z28_pairings.txt`, jobs 206055 + 206768 and 206615 + 206850.
- **GATE 2's LEARNING-RATE DIFFERENCE IS CLOSED AND UNCHANGED BY ANY BAR.** L (lr 2e-5) − S2 (lr 1e-4), same
  start, same 100,000 rows: pooled (n 3,000) **+0.1 pt [−1.3, +1.5]** chunked MRQA and **−0.6 pt [−2.0, +0.9]**
  HotpotQA; per seed +0.5 / −0.3 and −0.1 / −1.0. Jobs 206866 + 206055, 206867 + 206615.
- **THE REFERENCE'S WRONG-DOCUMENT FLOOR, BOTH SETS, PAIRED.** `ft_S2_s42` answering the same questions from
  **another question's documents** scores MRQA **.1260** (job 206936 part 1) and HotpotQA **.0947** (job
  206990), n 1,500 each; paired against the page model it replaces (`ft_D_s42`, job 204875, .2567 / .2400):
  **−13.1 pt** [−15.1, −10.9] and **−14.5 pt** [−16.6, −12.4], p .000 both. A property of the reference
  against the model it replaces, never a cause: the two models differ in more than one thing.
- **THE GAP TO THE UNCOMPRESSED DECODER**, paired per question, all p .000: **twenty-eight** readings of the
  rungs that reach usable scores, every one between **+7.7 and +12.3 pt** — the 452,959-row rung included
  (11.9 / 12.3 pt at seed 42, 11.3 / 11.5 / 11.3 at seed 43, 11.6 / 12.3 / 11.8 pooled). **No rung meets the
  owner's 2-pt good-enough bar at any seed.** The two 100,000-row rungs with no pretraining are +40.7 to
  +51.9 pt behind.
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
  (s43); on MRQA the two are level. `provisional:` by its own terms — `ft_Tfull` is not an arm of this
  campaign and differs in start weights, training set and stage set at once: a waypoint, not a control.

**Open**
- **Nothing.** Every gate of the law is read at two seeds, the reference is written, cells are 30 of 30 and the
  budget is spent. The law's stop rule ("gates 1 and 2 read at both seeds and gate 3's reference written") is
  met, so the campaign stands down this wake.
- **Recorded as a LIMIT, not a result** (`CAMPAIGN.md` gate 2(c)): the size clause stays **unanswered above
  100,000 rows from the page-pretrained start** — no 500,000-row cell was funded from `expQ/firstshot/D/model`,
  so the rung that ran differs from S2(100k) in rows *and* start at once.

## Failures this wake
**None.** Both cells ended COMPLETED 0:0. No campaign job is in a failed state and no new symptom appeared, so
`known_issues.md` gains no row.

## Owned jobs — the two that closed this wake
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| **208610** | **Z500 from F, seed 43 — the whole published set, no pretraining** | ended COMPLETED 0:0, `best` | 1-15:55:25 | **3,539 / 3,539 steps = 452,959 rows = 1 epoch** | 39.92 GPU-h; loss 1.458 → 0.548; restart 0; cfg 16 diffs / 0 unexpected |
| **208611** | **read of Z500 from F, seed 43 (3 parts)** | ended COMPLETED 0:0, `best` | 03:21:23 | 3 / 3 parts | 3.36 GPU-h; .6933 chunked MRQA / .6913 one chunk / .6993 HotpotQA |

The other 28 cells and their verdicts are in `expmon grid textonly` and in `docs/textonly_reference.md`
tables 1 and 2; every one ended with a verdict (27 `best`, 1 `closed`).

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
**204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
**204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
**204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts ·
**207818** the pisco chat's bar review.

## Health evidence this wake (numbers, not adjectives)
- **Training 208610**: 3,539 / 3,539 steps, 90 logged loss points, 0 NaN/inf, first 1.458 → last-10 mean
  0.5499 (law: below its own first point → PASS), 0 traceback / 0 OOM / 0 CUDA error in a 479 KB log, config
  check 16 differences / 0 unexpected, `restart 0`, model written (7 files).
- **Read 208611**: 3 parts `rc=0`, n 1,500 in each result file, judge `Qwen/Qwen3-8B` prompt `rubric` in all
  three summaries, `unparseable: 0` three times, 0 `exceeds` in the log, longest answer 693 characters, six
  eval-code md5s `diff`-identical to 204778's.
- **Pooling checked, not assumed**: each pooled arm mean equals the average of its two per-seed means to 4
  decimals (Z500 .6907 = (.6880+.6933)/2 chunked, .6837 one chunk, .6943 HotpotQA; F .3843; S1 .7103).
- **Caps**: submissions **0 of 2**; cells **30 of 30**; trainings in flight 0; `CAMP_PATCH_LINES=0` and no code
  was written or edited, so nothing is owed `--after-commit` and no code review is due.
- **Spend about 199 GPU-h** (`sacct`, every attempt) against the 185-hour budget — the overrun the owner
  accepted in writing on 2026-12-29 when he funded this seed, projected then at 197.5.
- Files written this wake: `expQ/textonly/gate2/gate2_s43_Z500fromF_pairings.txt`,
  `gate2_pooled_Z500fromF_pairings.txt`, `gate2_Z500fromF_gap_to_uncompressed.txt`,
  `z500_health_208610_208611.txt`, `gate2/pooled/{F,S1,Z500,base}_pooled_*.json`,
  `docs/textonly_reference.md` (rewritten), `campaign_textonly/STATE.md`, `RETRO.md`, `NEXT`. No file deleted,
  no owner file touched.

**Verifier.** The six `provisional:` marks the verifier of 2026-12-29 raised are now resolved by measurement,
not by argument: the two 452,959-row bullets had "one seed" as their stated reason and are read at two seeds
pooled here; the gate-3 bullet's objection ("highest at both seeds picks no rung") is kept in the open in both
STATE.md and the deliverable rather than dropped; the 28,000-row bullet's "turns on 0.03 pt" caveat is kept in
the bullet itself; the floor bullet's "two models differ in more than one thing" caveat is kept likewise. One
`provisional:` label remains, on the `ft_Tfull` waypoint comparison, because it can never be anything else —
that model is not an arm of this campaign.

## Blockers / needs the owner
**None.** The campaign is complete and stands down this wake. The owner's one decision point (fund the second
seed of the 452,959-row rung) was answered "yes" on 2026-12-29 and is executed.

## What a successor does with this
- **The reference to test a new text recipe against**: arm S2, `expQ/textonly/ft_S2_s4{2,3}/model`, full entry
  in `docs/textonly_reference.md` table 3 (launcher line, rows, lr, both seeds' scores, the gap, the eval
  md5s, the git SHA). Compare on that read, never with a number quoted from elsewhere.
- **The two facts a successor should not re-measure**: text pretraining is what makes text compression work
  (+32 to +42 pt), and which pretraining corpus it used does not matter on text (±2 pt).
- **The open question this campaign could not answer**: how large the finetune must be **above 100,000 rows
  from the page-pretrained start** — the funded rung changed rows and start at once.
