# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 19 · 2026-12-29 19:40 · model claude-opus-5 · reason: the wait `wake-when job:207829,207830` was met —
both jobs left the queue COMPLETED 0:0 · window to 2027-03-24

**THE LAST CELL LANDED AND THE CAMPAIGN'S SECOND LESSON IS MEASURED: 4.5 times the question rows, with NO
pretraining at all, come within 2 to 4 points of the pretrained rung. The 452,959-row rung trained clean
(job 207829, 40.48 GPU-h, 3,539/3,539 steps = exactly 1 epoch) and was read clean (job 207830, 3.14 GPU-h,
3/3 parts). Deciding, one knob: +31.0 pt out-of-domain and +39.7 pt multi-hop over the 100,000-row rung that
differs from it only in rows. Reported: −2.5 / −1.9 pt against the text-pretrained rung, which MEETS the
owner's own "within 10 pt" condition for a second seed — so ONE question is in BLOCKED.md and nothing was
launched (0 of 2 submissions used, 0 jobs killed, 0 code written). Both jobs verdicted `best`,
`docs/textonly_reference.md` rewritten, the law's 500,000-row prediction marked. NEXT is `waiting-owner`.**

## TL;DR — where this leaves the question (readable as an email)

**On plain text, one pretraining stage before the question finetune is what makes compression work at all
(+31.7 to +41.5 points, question by question, at both seeds) — but it is not the ONLY way to get there. Train
the same finetune on all 452,959 published question rows instead of 100,000, with no pretraining whatsoever,
and it reaches 68.8 % out-of-domain text and 68.9 % multi-hop text against the pretrained rung's 71.3 / 70.8:
a shortfall of 2.5 and 1.9 points, significant on one set and not on the other, where at 100,000 rows the
same recipe was 31 to 42 points behind. In cost: 40.5 GPU-hours of question rows against a pretraining stage
this project measured at about 322 GPU-hours plus 8.7 of finetune. Which pretraining corpus is used does not
matter (all four readings inside ±2 points); the learning rate does not matter (+0.5 to −1.0 points);
tripling the question rows from 28,000 to 100,000 is worth +1.97 points pooled on multi-hop text and +1.07
out-of-domain — real in direction, below this law's +2-point level, so 28,000 stays the recommended size. The
text-only reference the owner asked for is written and now final: arm S2 (page pretraining + the pinned
100,000-row finetune), out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, still 8.9 to 10.3
points behind the same decoder reading the text uncompressed — four to five times the owner's 2-point
good-enough bar, met by no rung. Spend 153.9 of 185 GPU-hours, 28 of 30 cells, nothing running. ONE thing
waits on the owner: a second seed of the 452,959-row rung, 43.6 GPU-hours, 12.5 past the budget.**

## What this wake did

**1. Health-listed both jobs against CAMPAIGN.md:64 — both pass every line.** Training 207829: COMPLETED 0:0,
1 d 16 h 28 min on homer-005 = 40.48 GPU-h, one segment, no resume; **3,539 / 3,539 optimizer steps = final
epoch exactly 1 = 452,959 rows** (`train_samples_per_second` 3.111 × 1.456e5 s = 452,962); config check
**15 differences, 0 unexpected → OK** under the law's allow list for a `START_ARM=F` Z500 cell
(`ft_to_207829.out:32`); **0 NaN / 0 inf** in the 90 logged loss points; grad_norm never 0 (0.016 to 1.086);
**0 traceback / 0 out-of-memory / 0 CUDA error** in the 491 KB log; training loss 1.459 → 0.5656 with the
last-10 mean 0.5677 below its own first point. Read 207830: COMPLETED 0:0, 03:08:36 on homer-011 = 3.14
GPU-h, **3 / 3 parts rc=0**, 1,500 / 1,500 rows judged per part, `judge_unparseable` **0** three times, **0**
`exceeds` in the log, longest answer 722 characters against a 512-token cap (0 of 4,500 at the cap), mean
answer 170 to 186 characters, the **six eval-code md5s identical to reference read 204778's** line for line.
Evidence `expQ/textonly/gate2/z500_health_207829_207830.txt`.

**2. Ran the three pairings the law fixed BEFORE the cell ended** (CPU, 0 GPU-h, files already on disk;
`expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt`, which carries `paired_judge.py` md5 `b1b5135d` in its
header as this law requires).

**3. Wrote the one question the owner's own rule makes askable** (`BLOCKED.md`), and launched nothing for it.

**4. Rewrote the deliverable whole** (`docs/textonly_reference.md`: status block, Table 2's rung row, the
rung's section with all three pairings and its limits, the gap table, the health tables, Table 3's
provisional label discharged, the sources) and **marked the law's 500,000-row prediction** as the law requires
a wrong or inapplicable prediction to be marked, never deleted.

**Settled**
- **4.5× THE QUESTION ROWS WITH NO PRETRAINING NEARLY REPLACE THE PRETRAINING STAGE (seed 42, the only seed
  funded).** The 452,959-row rung scores **chunked MRQA .6880** (the deciding read), one-chunk MRQA .6760,
  **HotpotQA at 10 paragraphs .6893**. **Deciding, one knob — rows only**, against the 100,000-row rung built
  the same way from the config (jobs 205119 + 205741, n 1,500 paired each): **+31.0 pt [+28.1, +33.7]**
  chunked MRQA (535 won / 70 lost), **+29.9 pt [+27.1, +32.7]** one chunk, **+39.7 pt [+36.9, +42.6]**
  HotpotQA (665 / 70), McNemar **p .000** on all three. No single source carries it: on MRQA the gain runs
  +9.6 pt (TextbookQA) to +45.2 (DuoRC) and +44.4 (RelationExtraction); on HotpotQA bridge +47.8, comparison
  +7.6. Jobs 207829 + 207830, 43.62 GPU-h. Evidence
  `expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt`.
- **AND IT IS STILL 2 TO 4 POINTS SHORT OF PRETRAINING, at this one seed.** Against the text-pretrained
  100,000-row rung (jobs 205120 + 205955): **−2.5 pt [−4.7, −0.3] p .025** chunked MRQA, **−4.2 pt
  [−6.4, −2.0] p .000** one chunk, **−1.9 pt [−4.3, +0.5] p .116** HotpotQA. Against gate 3's reference
  (205740 + 206055): −2.9 / −5.4 / −2.3 pt. The shortfall is the same order as this project's measured
  seed spread on these sets (0.1 to 1.0 pt), which is exactly why the second seed is the owner's question.
- **GATE 3's REFERENCE IS FINAL — the 452,959-row rung cannot replace it, and that is now measured.** Gate 3
  picks the rung highest at BOTH seeds; at the only seed both have, this rung sums **137.7 of 200** against
  the reference's **143.0**. The `provisional:` label the reference carried for exactly this contingency is
  discharged. Reference = **arm S2**, models `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, chunked
  MRQA **.7173 / .7167**, HotpotQA **.7127 / .7093**, gap to the uncompressed decoder 8.9 / 9.0 and 9.9 /
  10.3 pt (paired, all p .000), 8 tokens per slot / 53.3 slots per question, 23.9 GPU-h for the pair, git
  `29dfced`. Tie-break, not a measured win: S2 is the only rung within 0.4 pt of the best at both seeds and
  has the highest two-seed total (285.6 of 400).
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

**Open** (**0 of 2 submissions used this wake; nothing running**)
- **ONE OWNER QUESTION — the second training seed of the 452,959-row rung** (`BLOCKED.md` section 1).
  Condition the owner set himself (REQUEST 2026-12-27 23:09, `CAMPAIGN.md` gate 2(b)): ask only if seed 42
  lands within 10 pt of the text-pretrained rung. It lands within **2.5 pt**, so the condition is met. Cost
  **≈ 43.6 GPU-h** (40.5 train + 3.1 read) and 2 cells → 197.5 of the 185-GPU-h budget (12.5 over) and
  exactly 30 of 30 cells. Recommendation written: fund it, because the deciding reading cannot move with a
  seed (+31 to +40 pt against a 0.1-to-1.0 pt seed spread) but the quotable 2-to-4-pt shortfall rests on one
  seed. Alternatives offered: close at one seed (0 GPU-h, the shortfall is never pooled), or fund it later
  from another budget (0 GPU-h now, everything stays on disk). **Nothing is launched until he answers.**

## Failures this wake
**None.** Both waited-on jobs ended COMPLETED 0:0. `expmon check` printed no ✗ line for this campaign before
the wake, and no new symptom appeared, so `known_issues.md` gains no row.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| **207829** | **Z500 from F, seed 42 — the whole published set, no pretraining** | **ended COMPLETED 0:0, `best`** | 1-16:28:40 | **3,539 / 3,539 steps = 452,959 rows = 1 epoch** | 40.48 GPU-h; loss 1.459 → 0.566; 0 NaN/OOM/traceback; cfg 15 diffs / 0 unexpected |
| **207830** | **read of Z500 from F, seed 42 (3 parts)** | **ended COMPLETED 0:0, `best`** | 03:08:36 | **3 / 3 parts** | 3.14 GPU-h; .6880 chunked MRQA / .6760 one chunk / .6893 HotpotQA |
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
| S1 text pretraining, s42 + s43 | trained and READ at both seeds | closed; it is the owner's "within 10 points" yardstick, and the condition is met |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; floor measured on both sets | **closed — it IS gate 3's reference, now final** |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed: under this law's pooled bar it is the recommended size** (`provisional:` — the recommendation turns on 0.03 pt) |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered per seed or pooled; the page chain's 2e-5 stands |
| **Z500 from F, seed 42** | **trained and READ (207829 / 207830), both `best`** | **the only open item: a second seed is the owner's call** (`BLOCKED.md`), 43.6 GPU-h, 12.5 past the budget. At one seed its readings are written per seed, never as a pooled verdict |

## Health evidence this wake (numbers, not adjectives)
- Both waited-on jobs **COMPLETED 0:0** (`sacct -X`): 207829 1-16:28:40 homer-005, 207830 03:08:36 homer-011.
- Training 207829: **3,539 / 3,539 steps**, epoch exactly 1, 41.1 s/step (1.456e5 s / 3,539), 90 logged loss
  points with **0 NaN / 0 inf**, grad_norm 0.016 to 1.086 and never 0, in-training eval loss 1.218 → 0.5226
  (health only, decides nothing), **0 traceback / OOM / CUDA error**, config check **15 diffs, 0 unexpected**.
- Read 207830: **3 / 3 parts rc=0**, 1,500 / 1,500 judged per part, `judge_unparseable` 0 three times, **0**
  `exceeds` in the log, longest answer 722 characters (cap 512 tokens → 0 of 4,500 at the cap), six md5s =
  204778's: `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`,
  `judge_mm_docqa 02bc8748`, `model.py 2a1cc007`.
- **Submissions 0 of 2 used. Cells 28 of 30. Spend 153.9 of 185 GPU-h** (`expmon campaign report`), nothing
  running, nothing queued. Disk 2.0 T free against a 200 G floor. Date inside CAMP_UNTIL (2027-03-24).
- **No code was written or edited this wake** (`CAMP_PATCH_LINES=0` anyway), so nothing is owed
  `--after-commit` and no code review is due. Files written: `expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt`,
  `expQ/textonly/gate2/z500_health_207829_207830.txt`, `docs/textonly_reference.md` (rewritten in place),
  `campaign_textonly/BLOCKED.md`, the marked prediction in `campaign_textonly/CAMPAIGN.md`, and this file.
- Everything computed this wake beyond the two SLURM jobs was **CPU-only on files already on disk** (hard
  rule 9 allows `python3` on small JSON for `paired_judge.py`).
- `expmon display --exp textonly` refreshed (**28 rows**). It still writes "0 results + 28 runs — no results
  table": the open expmon defect `a95163a1` (already +1'd), so the deliverable table lives in
  `docs/textonly_reference.md` by hand.
- **One self-inflicted slip, fixed in the same wake and recorded here rather than hidden**: typing
  `expmon campaign point --exp textonly` to LIST the campaign's points instead CREATED a junk point
  (id `exp`, value `textonly`), which then hid the four real ones. Closed immediately with
  `expmon campaign point exp --close "…"`; the listing is back to "no point recorded yet", which is where it
  was (the brief's four points are re-derived by the tick from this file's fractions each tick, not stored).
  The working lister is `expmon campaign points <label>`. +1'd on the open expmon defect `ce8db7f9` and
  added to `known_issues.md`.
- **Two expmon reports this wake, both +1s of open ones after searching first** (no new report): `dff8e6c8`
  (`expmon runs` is the one subcommand that refuses `--exp <label>`) and `ce8db7f9` (`campaign point` has no
  lister and the obvious guess creates a junk point).

**Verifier findings of wake 18 and what this wake did.** VERIFY.md listed 4 `provisional:` claims, 0
unsupported. (1) *The pooled size verdict* — unchanged, still `provisional:`, numbers re-stated above.
(2) *The floor read* — stays `provisional:` by its own terms. (3) *Gate 3's reference* — **discharged this
wake**: its one contingency was a second seed of the 452,959-row rung re-opening the choice, and the seed-42
read shows that rung 5.3 points below the reference at the only seed both have, so it cannot be highest at
both seeds whatever a seed 43 does. (4) *The `ft_Tfull` comparison* — stays `provisional:` on purpose; a
waypoint, not a control. The fourth entry of VERIFY.md, the running job's progress, is superseded by the
final health list above.

## Blockers / needs the owner
**ONE question, `BLOCKED.md` section 1: fund a second training seed of the 452,959-row rung?** ≈ 43.6 GPU-h,
2 cells, about 2 days wall; it takes the campaign to 197.5 of its 185-GPU-h budget and to exactly 30 of 30
cells. The owner pre-set the condition for asking and it is met (the rung lands 2.5 points from the
text-pretrained rung, against his 10-point threshold). Recommendation written: fund it. Nothing is launched
until he answers; the standing auto-accept rule does not apply (it covers recommendations up to 5 GPU-h).

## What the next wake does
1. **If a REQUEST appears**: execute it first. If it funds the second seed, launch
   `scripts/textonly/ft_to.sbatch Z500 43` with `--time` from the measured **41.1 s/step × 3,539 × 1.25**
   and the read chained `--dependency afterok`, exactly as seed 42 was launched (jobs 207829 / 207830), then
   `wake-when job:<both>`. If it declines, record the decline and go to step 2.
2. **Otherwise the stop rule is met** (gates 1 and 2 read, gate 3's reference written and final, the one
   remaining cell declined or out of budget): `expmon campaign report` → `expmon campaign retro` → fill
   `RETRO.md` "Lessons" → one `expmon gripe -c retro` line → `expmon campaign standby`.
3. Nothing else is left to launch or decide in this law.
