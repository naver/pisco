# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 20 · 2026-12-29 20:45 · model claude-opus-5 · reason: `gate,request` — the owner answered the one open
question · window to 2027-03-24

**THE OWNER SAID YES AND THE SECOND SEED IS RUNNING. The REQUEST of 2026-12-29 20:13 (option 1 of the
answered BLOCKED.md, in the owner's words "yes") funds a second training seed of the 452,959-row text rung —
the recipe with NO pretraining at all that came within 2 to 4 points of the pretrained rung. Both cells were
launched this wake, inside the 2-submission cap: the finetune `ft_to.sbatch Z500 43` as job 208610 (RUNNING on
homer-006 within a minute of submission) and its three-part text read chained `--dependency afterok:208610`
as job 208611 (PENDING, Dependency). Nothing was killed, no code was written or edited, and the pairing of both
cells was proven at 0 GPU-hours before either was submitted. REQUEST executed and deleted; the answered
BLOCKED.md deleted; the empty `GATE` left alone (known_issues row 109 — the tick removes it). NEXT is
`wake-when job:208610,208611 max 60h` + `full`.**

## TL;DR — where this leaves the question (readable as an email)

**On plain text, one pretraining stage before the question finetune is what makes compression work at all
(+31.7 to +41.5 points, question by question, at both seeds) — and training on 4.5 times the question rows
with no pretraining at all gets most of the way there instead (68.8 % out-of-domain text and 68.9 % multi-hop
text against the pretrained rung's 71.3 / 70.8, a shortfall of 2.5 and 1.9 points, at one seed). That one
quotable line — cheap question rows nearly replace a 322-GPU-hour pretraining stage — was the only number in
this campaign resting on a single seed, and the owner has now funded its replicate: the seed-43 finetune
started this evening and its read is chained behind it, about 43.6 GPU-hours and two days of wall clock.
Everything else is closed. Which pretraining corpus is used does not matter (all four readings inside
±2 points); the learning rate does not matter (+0.5 to −1.0 points); tripling the question rows from 28,000 to
100,000 is worth +1.97 points pooled on multi-hop text and +1.07 out-of-domain — real in direction, below this
law's +2-point level, so 28,000 stays the recommended size. The fixed text-only reference the owner asked for
is written and final: arm S2 (page pretraining + the pinned 100,000-row finetune), out-of-domain text 71.7 /
71.7 % and multi-hop text 71.3 / 70.9 %, still 8.9 to 10.3 points behind the same decoder reading the text
uncompressed — four to five times the owner's 2-point good-enough bar, met by no rung. Spend 153.9 of 185
GPU-hours so far, 30 of 30 cells, two running; the funded overrun ends at 197.5.**

## What this wake did

**1. Executed the owner's REQUEST, which is the whole wake.** Read as option 1 of the BLOCKED.md it answers:
fund seed 43 of the 452,959-row rung, ≈ 43.6 GPU-hours, 2 cells, budget 197.5 of 185 accepted. Both cells
launched, then REQUEST deleted and the answered BLOCKED.md deleted. The 0-byte `GATE` of the same minute is
left alone: `known_issues.md` row 109 records that `expmon campaign resolve` touches it and the tick removes it
on a clean exit.

**2. Proved the second seed is the SAME recipe before spending anything** (CPU, 0 GPU-hours). The seven
training-code md5s on disk are byte-identical to the ones job 207829 printed in its own log header —
`train.py 6edaec6d`, `model.py 2a1cc007`, `collator.py b788786d`, `collator_utils.py 5784a146`,
`finetune.yaml 4c10b275`, `ft_to.sbatch b3aefe9b`, `config_check.py 29ad1852` — and `scripts/textonly/` is
git-clean. So seed 43 differs from seed 42 in `+hf_training.seed=43` and nothing else.

**3. Proved the read will pair before launching it** (CPU, 0 GPU-hours). The six eval-code md5s on disk equal
the reference set job 204778 printed and job 207830 re-printed: `eval_seq a0a2a212`, `eval_mnt 900ddc3e`,
`eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007`; all five eval
files are git-clean. Without this the two seeds could not be pooled.

**4. Checked the launch would land before submitting.** `gpucap land a100 1` = yes, 12 free nodes, gpu QOS
4 of 8 used; `expQ/textonly/ft_Z500fromF_s43` did not exist (no collision, no duplicate of a running cell);
trainings of this campaign in flight 0 before the launch, 1 after, of `CAMP_MAX_TRAIN=2`; disk 2.0 T free
against a 200 G floor; date inside `CAMP_UNTIL`. Both submissions were `--dry-run` first and the printed
partition / exclude / time matched job 207829's and 207830's recorded rows exactly.

**5. Rewrote the deliverable and marked the law.** `docs/textonly_reference.md`: the status block, the
spend paragraph and the rung's "one seed" limit now say the second seed is funded and running with its two job
ids, instead of saying a question waits on the owner. `CAMPAIGN.md` gate 2(b) carries the owner's answer and
the exact launch lines, and records that when both cells land the rung's readings are re-run POOLED over the
two seeds as every other gate of this law is read.

**Settled**
- **4.5× THE QUESTION ROWS WITH NO PRETRAINING NEARLY REPLACE THE PRETRAINING STAGE (seed 42; seed 43 now
  training as job 208610).** The 452,959-row rung scores **chunked MRQA .6880** (the deciding read), one-chunk
  MRQA .6760, **HotpotQA at 10 paragraphs .6893**. **Deciding, one knob — rows only**, against the 100,000-row
  rung built the same way from the config (jobs 205119 + 205741, n 1,500 paired each): **+31.0 pt
  [+28.1, +33.7]** chunked MRQA (535 won / 70 lost), **+29.9 pt [+27.1, +32.7]** one chunk, **+39.7 pt
  [+36.9, +42.6]** HotpotQA (665 / 70), McNemar **p .000** on all three. No single source carries it: on MRQA
  the gain runs +9.6 pt (TextbookQA) to +45.2 (DuoRC) and +44.4 (RelationExtraction); on HotpotQA bridge
  +47.8, comparison +7.6. Jobs 207829 + 207830, 43.62 GPU-h. Evidence
  `expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt`.
- **AND IT IS STILL 2 TO 4 POINTS SHORT OF PRETRAINING, at this one seed.** Against the text-pretrained
  100,000-row rung (jobs 205120 + 205955): **−2.5 pt [−4.7, −0.3] p .025** chunked MRQA, **−4.2 pt
  [−6.4, −2.0] p .000** one chunk, **−1.9 pt [−4.3, +0.5] p .116** HotpotQA. Against gate 3's reference
  (205740 + 206055): −2.9 / −5.4 / −2.3 pt. The shortfall is the same order as this project's measured seed
  spread on these sets (0.1 to 1.0 pt), which is exactly why the owner funded the second seed; it is pooled
  only when 208610 + 208611 land.
- **GATE 3's REFERENCE IS FINAL — the 452,959-row rung cannot replace it, and that is measured.** Gate 3
  picks the rung highest at BOTH seeds; at the only seed both have, this rung sums **137.7 of 200** against
  the reference's **143.0**, a 5.3-point deficit no seed can close. Reference = **arm S2**, models
  `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, chunked MRQA **.7173 / .7167**, HotpotQA
  **.7127 / .7093**, gap to the uncompressed decoder 8.9 / 9.0 and 9.9 / 10.3 pt (paired, all p .000), 8 tokens
  per slot / 53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`. Tie-break, not a measured win:
  S2 is the only rung within 0.4 pt of the best at both seeds and has the highest two-seed total (285.6 of 400).
- **GATE 1 IS CLOSED IN FULL AND READS THE SAME UNDER EVERY BAR.** **S1 − F**: chunked MRQA +33.5 pt
  [+30.7, +36.4] and +31.7 pt [+28.9, +34.3]; HotpotQA +41.5 pt [+38.7, +44.4] and +40.7 pt [+37.7, +43.8],
  all p .000, n 1,500 per reading → text pretraining earns its place, sixteen to twenty times the bar.
  **S2 − S1**: +0.4 / +0.9 pt chunked MRQA and +0.5 / −1.0 pt HotpotQA → all four inside ±2 pt, "no difference
  registered". Jobs 205119/205741, 205120/205955, 205740/206055 and 205956/206225, 206056/206339, 206228/206615.
- `provisional:` **THE POOLED BAR DOES NOT MAKE 100,000 ROWS WORTH THEIR COST — it misses by one net question
  of 3,000.** S2(100,000 rows) − Z28(28,000 rows) on multi-hop text, n **3,000** question-seed pairs
  (`expQ/textonly/gate2/gate2_pooled_Z28_pairings.txt`, jobs 206055 + 206768 and 206615 + 206850):
  **+1.97 pt**, 95 % CI [+0.5, +3.4], McNemar p **.011**, **290 won / 231 lost = 59 net of 3,000**. Pooled
  chunked MRQA **+1.07 pt** [−0.3, +2.5] p .152 (250 / 218). **Verdict of record under this law's pooled
  +2-pt bar: 28,000 rows are the recommended size.** `provisional:` for the verifier's reason — the
  *recommendation* turns on 0.03 pt against a pooled standard error of 0.76 pt; the *direction* (positive at
  all four per-seed readings, pooled interval above zero) is not provisional. Under the project-wide bar the
  owner lowered on 2026-12-28 (≥ 2 standard errors, both seeds positive, a pass on a small test = a HINT
  only), multi-hop clears it (2.58 SE) and out-of-domain does not (1.48); reported beside the verdict, never
  used to re-open it.
- **GATE 2's LEARNING-RATE DIFFERENCE IS CLOSED AND UNCHANGED BY ANY BAR.** L (lr 2e-5) − S2 (lr 1e-4), same
  start, same 100,000 rows, n 1,500 paired per set per seed: chunked MRQA +0.5 pt [−1.4, +2.5] p .643 and
  −0.3 pt [−2.3, +1.6] p .791; HotpotQA −0.1 pt [−2.2, +1.9] and −1.0 pt [−3.1, +1.1]. **Pooled (n 3,000):
  +0.1 pt [−1.3, +1.5] chunked MRQA and −0.6 pt [−2.0, +0.9] HotpotQA** (`gate2_pooled_L_pairings.txt`).
  Jobs 206866 + 206055 (s42), 206867 + 206615 (s43).
- `provisional:` **THE REFERENCE'S WRONG-DOCUMENT FLOOR, BOTH SETS, PAIRED.** `expQ/textonly/ft_S2_s42/model`
  answering the same questions from **another question's documents** scores MRQA **.1260** (job 206936 part 1)
  and HotpotQA **.0947** (job 206990), n 1,500 each; paired against the page model it replaces (`ft_D_s42`,
  job 204875, same sets and argv, .2567 / .2400): **−13.1 pt** [−15.1, −10.9] (48 / 244) and **−14.5 pt**
  [−16.6, −12.4] (40 / 258), McNemar **p .000** both. Provisional by its own terms: two models differing in
  more than one thing, so a property of the reference against the model it replaces, never a cause.
- **THE GAP TO THE UNCOMPRESSED DECODER**, paired per question, n 1,500 per reading, all p .000: **twenty-five**
  readings of the rungs that reach usable scores, every one between **+7.7 and +12.3 pt** — the new
  452,959-row rung included (11.9 pt MRQA, 12.3 pt HotpotQA). **No rung meets the owner's 2-pt good-enough
  bar at any seed.** The two 100,000-row rungs with no pretraining are +40.7 to +51.9 pt behind.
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
  (s43); on MRQA the two are level. `ft_Tfull` is not an arm of this campaign and differs in start weights,
  training set and stage set at once — a waypoint, not a control.

**Open** (**2 of 2 submissions used this wake; 2 cells running**)
- **THE SECOND SEED OF THE 452,959-ROW RUNG — the campaign's last two cells, both launched this wake.**
  Finetune **208610** (RUNNING, homer-006, `-p gpu --requeue --time 2-12:00:00`, `START_ARM=F`, 3,539 steps =
  452,959 rows = 1 epoch, save_steps 500 so a preemption resumes) and its chained read **208611** (PENDING on
  Dependency, `-p gpu-be --exclude=homer-[005-009] --time 4:20:00`, three parts). Expected ≈ 40.5 + 3.2 GPU-h
  and about two days of wall clock. **When they land**, the next wake health-lists both against
  `CAMPAIGN.md:64`, then runs on CPU at 0 GPU-h: (a) the deciding one-knob pairing `Z500fromF − F(100k)` at
  seed 43 (controls 205956 + 206225), (b) the reported `Z500fromF − S1(100k)` at seed 43 (206056 + 206339),
  and (c) the **pooled** form of both over the two seeds (n 3,000 question-seed pairs, the
  `gate2_pooled_*.txt` shape), which is the reading this law's bars use. Then the deliverable, the retro and
  the stand-down.

## Failures this wake
**None.** `expmon check` printed no ✗ line for this campaign, no campaign job is in a failed state, and no new
symptom appeared, so `known_issues.md` gains no row.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| **208610** | **Z500 from F, seed 43 — the whole published set, no pretraining (the owner-funded replicate)** | **RUNNING** | just started | 0 of 3,539 steps | `-p gpu --time 2-12:00:00`; 41.1 s/step measured on 207829 → ≈ 40.5 GPU-h, 50.5 h × 1.25 inside the 60 h wall |
| **208611** | **read of Z500 from F, seed 43 (3 parts)** | **PENDING (Dependency)** | — | waits on 208610 | `-p gpu-be --time 4:20:00`; six eval md5s = 204778's, so it pairs with 207830 |
| 207829 | Z500 from F, seed 42 | ended COMPLETED 0:0, `best` | 1-16:28:40 | 3,539 / 3,539 steps = 452,959 rows = 1 epoch | 40.48 GPU-h; loss 1.459 → 0.566; 0 NaN/OOM/traceback; cfg 15 diffs / 0 unexpected |
| 207830 | read of Z500 from F, seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 03:08:36 | 3 / 3 parts | 3.14 GPU-h; .6880 chunked MRQA / .6760 one chunk / .6893 HotpotQA |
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
  **207818** the pisco chat's bar review, whose per-question recompute of the pooled size difference this
  campaign credits.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds | closed; it was the CONTROL of the 452,959-row rung |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds | closed; it was the owner's "within 10 points" yardstick, and the condition was met |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; floor measured on both sets | **closed — it IS gate 3's reference, final** |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed: under this law's pooled bar it is the recommended size** (`provisional:` — the recommendation turns on 0.03 pt) |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered per seed or pooled; the page chain's 2e-5 stands |
| **Z500 from F** | **seed 42 trained and READ (207829 / 207830, both `best`); seed 43 RUNNING (208610) with its read chained (208611)** | **when both land: health-list, then the per-seed and POOLED pairings at 0 GPU-h, then the deliverable, retro and stand-down. This is the last open item in the law** |

## Health evidence this wake (numbers, not adjectives)
- **Both submissions landed in the queue**: `squeue` shows 208610 RUNNING on homer-006 (partition `gpu`) and
  208611 PENDING with reason `Dependency` (partition `gpu-be`), one minute after submission.
- **The training cell started clean** (log read 8 minutes in, `expQ/textonly/ft_to_208610.out`): one A100-80GB,
  `restart 0`, `FACTORS … arm=Z500 seed=43 start=F rows=500000`, config check **"16 difference(s), 0 unexpected
  -> OK"** (seed 42's 15 plus `hf_training.seed 43`, on the allow list), **0 traceback / out-of-memory / CUDA
  error**, and the optimizer is stepping (2 / 3,539). The model dir it writes is
  `expQ/textonly/ft_Z500fromF_s43`.
- **Same recipe, proven at 0 GPU-h**: the seven training-code md5s equal job 207829's log header exactly
  (`train.py 6edaec6d`, `model.py 2a1cc007`, `collator.py b788786d`, `collator_utils.py 5784a146`,
  `finetune.yaml 4c10b275`, `ft_to.sbatch b3aefe9b`, `config_check.py 29ad1852`); `git status --porcelain
  scripts/textonly` is empty.
- **The read will pair, proven at 0 GPU-h**: the six eval-code md5s equal reference read 204778's and job
  207830's (`eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`,
  `judge_mm_docqa 02bc8748`, `model.py 2a1cc007`); the five eval files are git-clean.
- **No duplicate, no collision**: `expQ/textonly/ft_Z500fromF_s43` did not exist before the launch, and the
  launcher itself refuses to overwrite a finished `model/` (`ft_to.sbatch`, "refusing to overwrite").
- **Capacity**: `gpucap land a100 1` = yes, 12 free nodes, gpu QOS 4 of 8 used. Disk 2.0 T free against the
  200 G floor. Date inside `CAMP_UNTIL` (2027-03-24).
- **Caps**: submissions **2 of 2** used; trainings in flight **1 of CAMP_MAX_TRAIN=2**; cells **30 of 30** —
  the campaign can launch nothing more, which is exactly what the owner funded.
- **Spend 153.9 of 185 GPU-h recorded so far** (`expmon campaign report`); the two running cells add ≈ 43.6
  for a final **197.5 of 185**, the overrun the owner accepted in writing.
- **No code was written or edited this wake** (`CAMP_PATCH_LINES=0` anyway), so nothing is owed
  `--after-commit` and no code review is due. Files written: `campaign_textonly/STATE.md` (this file),
  `campaign_textonly/NEXT`, `docs/textonly_reference.md` (status block, spend paragraph, the rung's heading
  and its "one seed" limit), `campaign_textonly/CAMPAIGN.md` gate 2(b) (the owner's answer recorded).
  Files deleted: `campaign_textonly/REQUEST` (executed) and `campaign_textonly/BLOCKED.md` (answered).
- `expmon display --exp textonly` refreshed (**30 rows**). It still writes "0 results + 30 runs — no results
  table": the open expmon defect `a95163a1` (already +1'd), so the deliverable table lives in
  `docs/textonly_reference.md` by hand.

**Verifier.** The ALERT of 2026-12-29 19:57 says the verifier of wake 19 did **not run** — it stopped at its own
turn cap after 41 turns — so wake 19's STATE.md claims are UNCHECKED, not refuted. Nothing in this wake depends
on them: every number re-stated above is copied from the same evidence files wake 19 named, and the only new
work is two launches whose preconditions were re-derived from the files on disk this wake. The brief's own
re-derivation of the four earlier `provisional:` claims agreed with them line for line. The check retries after
this wake.

## Blockers / needs the owner
**None.** The one question is answered ("yes", REQUEST 2026-12-29 20:13) and executed. The campaign is now
waiting only on its own two jobs.

## What the next wake does
1. **When 208610 and 208611 have both left the queue**: health-list both against `CAMPAIGN.md:64` (training —
   3,539 / 3,539 steps, epoch exactly 1, 0 NaN, 0 OOM, 0 traceback, config check 0 unexpected, last-10 loss
   below the run's first point; read — 3/3 parts rc=0, every row judged, `judge_unparseable` 0, 0 `exceeds` in
   the LOG, ≤ 5 % of answers at the cap, the six md5s equal 204778's), then `expmon verdict` each.
2. **Then the pairings, CPU, 0 GPU-h, files already on disk**: seed 43's `Z500fromF − F(100k)` (controls
   205956 + 206225) and `Z500fromF − S1(100k)` (206056 + 206339), and the **pooled** two-seed form of both in
   the `expQ/textonly/gate2/gate2_pooled_*.txt` shape, which is what this law's bars read.
3. **Then close the campaign**: rewrite `docs/textonly_reference.md` whole with the pooled numbers,
   `expmon campaign report`, `expmon campaign retro`, fill `RETRO.md` "Lessons", one `expmon gripe -c retro`
   line, and `expmon campaign standby` as the last act. Nothing else is left to launch — cells are 30 of 30.
4. **If a cell fails**: the pre-authorised relaunch rules apply (a TIMEOUT with an advanced `checkpoint-N`
   resumes the same recipe, max 4; a transient failure relaunches once with `--time` re-derived, max 2), and a
   quoted line of the run's own log must name the cause before any relaunch.
