# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 18 · 2026-12-28 20:04 · model claude-opus-5 · reason: the previous wake's `max 20h` cap fired while both
jobs are still live (no condition met, no new result, no alert, no owner file) · window to 2027-03-24

**A no-op wake on the science: nothing was launched (0 of 2 submissions), nothing was killed, no verdict
changed, no code was written. The 500,000-row rung is HALF TRAINED and healthy (1,785 of 3,539 steps, about
20 hours left); its read is still chained behind it. Three things were done, all CPU-only on files already on
disk: (1) the verifier's one downgrade of wake 17 is applied — the pooled size claim now carries
`provisional:`; (2) the campaign's one pre-registered size reading is reported under the project-wide pass bar
the owner lowered on 2026-12-28, beside this law's verdict, which does not change; (3) `docs/textonly_reference.md`
carries both, plus the running rung's progress. NEXT is `wake-when job:207829,207830 max 26h` + `full`.**

## TL;DR — where this leaves the question (readable as an email)

**One pretraining stage before the question finetune is what makes compression work on plain text at all
(+31.7 to +41.5 points, question by question, at both seeds); which corpus that stage used does not matter
(all four readings inside ±2 points); the learning rate does not matter (+0.5 to −1.0 points); tripling the
question rows from 28,000 to 100,000 is worth +1.97 points pooled on multi-hop text and +1.07 out-of-domain —
real in direction, below this law's +2-point level, so 28,000 stays the recommended size. NEW this wake, and
the only new fact: under the project-wide bar the owner LOWERED on 2026-12-28 (pooled gain of at least 2
standard errors, both seeds positive, and on a test this small a pass counts only as a HINT), that same
multi-hop step would clear the hint bar — +1.97 points is 2.58 standard errors — while the out-of-domain step
would not (1.48). This campaign keeps the bar written into its law before its cells ran, so its verdict is
unchanged; the two readings are now printed side by side in the deliverable. The text-only reference the
owner asked for is written and unchanged: arm S2 (page pretraining + the pinned 100,000-row finetune),
out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, still 8.9 to 10.3 points behind the same
decoder reading the text uncompressed — four to five times the owner's 2-point good-enough bar, met by no
rung. The last rung is still RUNNING: all 452,959 published question rows with no pretraining at all, one
seed, half done, loss falling, no error in its log. Spend 110.3 of 185 GPU-hours on finished cells, about 43
more committed to the two jobs in flight; 28 of 30 cells. Nothing waits on the owner.**

## What this wake did (all CPU, 0 GPU-h, no submission)

**1. The verifier's downgrade of wake 17, applied.** VERIFY.md (2026-12-27_2334) read 13 claims: 9 supported,
4 provisional, **0 unsupported**. Three of the four were already labelled `provisional:` by the wake itself.
The fourth — the pooled size verdict — was downgraded by the verifier with its reason quoted here: *"the
numbers are exact, but '28,000 is the recommended size' turns on 0.03 pt — one question of 3,000 — against a
pooled standard error of 0.83 pt, under a 'read as measured, not rounded' clause added to the law the same day
the pooled value was already on disk."* That claim now carries `provisional:` below, and so does the sentence
in `docs/textonly_reference.md` that names 28,000. **No number changed; the label did.**

**2. The same reading under the project-wide bar, reported beside this law's verdict.** The owner lowered the
project bar on 2026-12-28 (`CLAUDE.md`, "Setting a campaign's pass bar"); the sibling news line says an armed
campaign KEEPS the bar of its own law and reports the project reading beside it. For a test of 1,500 questions
or fewer the project rule is: pooled gain ≥ 2 standard errors, both seeds positive, **and a pass there is only
a HINT, to be confirmed on other questions**. Standard error of a paired difference = √(won + lost) / n pairs,
computed here from the counts printed in `expQ/textonly/gate2/gate2_pooled_Z28_pairings.txt`:

| deciding set, pooled (n 3,000 pairs) | difference (pt) | SE (pt) | difference ÷ SE | both seeds positive | project rule | this law's +2-pt level |
|---|---|---|---|---|---|---|
| HotpotQA at 10 paragraphs | **+1.97** (290 won / 231 lost) | 0.76 | **2.58** | yes (+2.3 / +1.7) | **passes = a hint** | misses by 0.03 pt |
| MRQA, 256-token chunks | +1.07 (250 / 218) | 0.72 | 1.48 | yes (+0.9 / +1.3) | does not pass | misses |
| MRQA, one chunk (reported) | +0.90 (238 / 211) | 0.71 | 1.27 | no (+1.9 / −0.1) | does not pass | misses |

Two honest caveats, both written into the deliverable: the project bar was lowered **after** these numbers were
on disk, which `CLAUDE.md` itself names as the thing not to go looking for — so it is reported once, next to
the pre-registered verdict, and never used to re-open it; and the project rule calls a pass on a test this
small a hint needing confirmation elsewhere, not an adoption.

**3. The running rung, looked at but not touched.** Health numbers below. No pre-authorised action applied:
nothing failed, nothing stalled, no `starved util`, no fast deaths, no PENDING older than its guard.

**Settled**
- `provisional:` **THE POOLED BAR DOES NOT MAKE 100,000 ROWS WORTH THEIR COST — it misses by one net question
  of 3,000.** S2(100,000 rows) − Z28(28,000 rows) on multi-hop text at 10 paragraphs, n **3,000** question-seed
  pairs (`expQ/textonly/gate2/gate2_pooled_Z28_pairings.txt`, from jobs 206055 + 206768 and 206615 + 206850):
  **+1.97 pt**, 95 % CI [+0.5, +3.4], McNemar p **.011**, **290 won / 231 lost = 59 net of 3,000 = 0.01967**.
  Pooled chunked MRQA **+1.07 pt** [−0.3, +2.5] p .152 (250 / 218). **Verdict of record under this law's
  pooled +2-pt bar: 100,000 rows are NOT recommended over 28,000, and 28,000 is the recommended size.**
  `provisional:` for the verifier's reason — the size *recommendation* turns on 0.03 pt, one question of
  3,000, against a pooled standard error of 0.76 pt; the *direction* (positive at all four per-seed readings,
  pooled interval above zero) is not provisional. Cross-check: the pisco chat's independent per-question
  recompute (job **207818**, `expQ/evalcheck/bar_review/bar_review.txt` section 1) gives the same +1.97.
- **GATE 2's LEARNING-RATE DIFFERENCE IS CLOSED AND UNCHANGED BY ANY BAR.** L (lr 2e-5) − S2 (lr 1e-4), same
  start, same 100,000 rows, n 1,500 paired per set per seed: chunked MRQA +0.5 pt [−1.4, +2.5] p .643 and
  −0.3 pt [−2.3, +1.6] p .791; HotpotQA −0.1 pt [−2.2, +1.9] and −1.0 pt [−3.1, +1.1]. **Pooled (n 3,000):
  +0.1 pt [−1.3, +1.5] chunked MRQA and −0.6 pt [−2.0, +0.9] HotpotQA** (`gate2_pooled_L_pairings.txt`). No
  difference registered under this law's bar or the project's. Jobs 206866 + 206055 (s42), 206867 + 206615 (s43).
- **GATE 1 IS CLOSED IN FULL AND READS THE SAME UNDER EVERY BAR.** **S1 − F**: chunked MRQA +33.5 pt
  [+30.7, +36.4] and +31.7 pt [+28.9, +34.3]; HotpotQA +41.5 pt [+38.7, +44.4] and +40.7 pt [+37.7, +43.8],
  all p .000, n 1,500 per reading → text pretraining earns its place, sixteen to twenty times the bar.
  **S2 − S1**: +0.4 / +0.9 pt chunked MRQA and +0.5 / −1.0 pt HotpotQA → all four inside ±2 pt, "no difference
  registered".
- `provisional:` **THE REFERENCE'S WRONG-DOCUMENT FLOOR, BOTH SETS, PAIRED.** `expQ/textonly/ft_S2_s42/model`
  answering the same questions from **another question's documents** scores out-of-domain text **.1260** (job
  206936 part 1) and multi-hop text **.0947** (job 206990), n 1,500 each; paired against the page model it
  replaces (`ft_D_s42`, job 204875, same sets and argv, .2567 / .2400): **−13.1 pt** [−15.1, −10.9] (48 / 244)
  and **−14.5 pt** [−16.6, −12.4] (40 / 258), McNemar **p .000** both. Provisional by its own terms: it
  compares two models that differ in more than one thing, so it is a property of the reference against the
  model it replaces, never a cause.
- `provisional:` **GATE 3's REFERENCE IS WRITTEN** (`docs/textonly_reference.md`, Table 3): **arm S2** — page
  pretraining (`expQ/firstshot/D/model`) + the pinned 100,000-row finetune at lr 1e-4, models
  `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, **chunked MRQA .7173 / .7167, HotpotQA .7127 /
  .7093**, gap to the uncompressed decoder 8.9 / 9.0 and 9.9 / 10.3 pt (paired, all p .000), 8 tokens per slot
  / 53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`. Tie-break, not a measured win: S2 is the
  only rung within 0.4 pt of the best at both seeds (143.0 / 142.6 of 200) and has the highest two-seed total
  (285.6). The running rung cannot re-open it (gate 3 picks the best rung *at both seeds*; Z500 has one seed);
  `provisional:` only for that one contingency, if the owner later funds seed 43.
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
  (s43); on MRQA the two are level. `ft_Tfull` is not an arm of this campaign and differs in start weights,
  training set and stage set at once — a waypoint, not a control.

**Open, and running** (**0 of 2 submissions used this wake**)
- **Job 207829 — the 500,000-row rung, seed 42, no pretraining.** RUNNING on homer-005, **1,785 of 3,539 steps
  = 50 %** at 2026-12-28 20:05 = **228,480 of 452,959 rows seen**, 41.2 s/step, so **≈ 20.1 h of training
  left** against its 60 h wall (projects 40.5 h total, 19.5 h of slack). Health from its own log
  (`expQ/textonly/ft_to_207829.out`): training loss **1.318 → 0.6248** (:4385 → :4527), in-training eval loss
  **1.218 → 1.035 → 0.6251** at steps 400 / 800 / 1,200, grad_norm 0.028–0.074 and never 0, **0 matches for
  error / traceback / NaN / out-of-memory**, checkpoints written at steps **1,000 and 1,500** (`save_steps`
  500, so a preemption resumes). Model will be `expQ/textonly/ft_Z500fromF_s42/model`.
- **Job 207830 — its three-part text read.** PENDING (Dependency), `--dependency afterok:207829`, so it cannot
  run on a failed cell. Argv for argv the line of the five finished reads, `--env MNT=512 --env PX=1003520`,
  `-p gpu-be --exclude=homer-[005-009] --requeue`, `--time 4:20:00`. Expect ≈ 3.2 GPU-h.
- **How that rung will be read — fixed in the law BEFORE it lands** (`CAMPAIGN.md` gate 2): deciding, one knob,
  **Z500fromF − F(100,000 rows)** at seed 42 (jobs 205119 + 205741). Reported, and the owner's condition for a
  second seed, **Z500fromF − S1(100,000 rows)** (jobs 205120 + 205955). **Not** read as gate 2's size clause:
  it differs from S2 in rows AND start at once, so **the size question stays unanswered above 100,000 rows on
  the page chain's start** — a recorded limit of this campaign, not a result. At one seed no pooled verdict is
  possible.

## Failures this wake
**None.** `expmon check` prints no ✗ line for this campaign (both live jobs OK); every cell it has launched
ended with a verdict (25 `best`, 1 `closed`). No new symptom, so no new row in `known_issues.md`.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| **207829** | **Z500 from F, seed 42 — the whole published set, no pretraining** | **RUNNING** | 20:31 | **1,785 / 3,539 steps (50 %)** | 41.2 s/step; loss 1.318 → 0.625; 0 error/NaN; ckpt 1000, 1500 |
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
  **207818** the pisco chat's bar review, whose per-question recompute of the pooled size difference this
  campaign credits.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds | closed; it is now the CONTROL of the running rung |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds | closed; it is the owner's "within 10 points" yardstick for funding a second seed of Z500 |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; floor measured on both sets | **closed — it IS gate 3's reference** |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed: under this law's pooled bar it is the recommended size** (`provisional:` — the recommendation turns on 0.03 pt); the step up to 100,000 rows is +1.97 pt pooled, which clears the project's small-test HINT bar (2.58 SE) but not this law's +2-pt level |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered per seed or pooled; the page chain's 2e-5 stands |
| **Z500 from F, seed 42** | **RUNNING (207829) at 50 %, read chained (207830)** | when both end: health-list the cell, pair it against arm F s42 (deciding) and arm S1 s42 (reported), write the result into `docs/textonly_reference.md`. A second seed is the owner's call and overruns the budget — ask only if seed 42 lands within 10 pt of S1 |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **no ✗ line for this campaign** (207829 RUNNING OK, 207830 PENDING OK).
- Job 207829: **1,785 / 3,539 steps**, 41.2 s/step, loss 1.318 → 0.6248, eval loss 1.218 → 1.035 → 0.6251,
  grad_norm never 0, **0 error / traceback / NaN / OOM** in `expQ/textonly/ft_to_207829.out`, checkpoints at
  1,000 and 1,500. Projects 40.5 h of a 60 h wall. Probe recorded: `expmon probe 207829 --step 1785`.
- **Submissions 0 of 2 used. Cells 28 of 30.** Spend 110.3 of 185 GPU-h finished + ≈ 43 h committed = ≈ 153
  of 185. Disk 2.3 T free against a 200 G floor. Date inside CAMP_UNTIL (2027-03-24).
- **No code was written or edited this wake** (`CAMP_PATCH_LINES=0` anyway), so nothing is owed
  `--after-commit` and no code review is due. Files written: `docs/textonly_reference.md` (status block, the
  gate-2 project-bar table and its two caveats, the running rung's progress block) and this file.
- Everything computed this wake was **CPU-only on files already on disk** (hard rule 9 allows it): the three
  standard errors come from the won / lost counts already printed in `gate2_pooled_Z28_pairings.txt`.
- `expmon display --exp textonly` refreshed (**28 rows**). It still writes "0 results + 28 runs — no results
  table": the open expmon defect `a95163a1` (already +1'd), so the deliverable table lives in
  `docs/textonly_reference.md` by hand.
- **One expmon gap filed this wake** (searched first, nothing matched): a `wake-when` whose **max cap** fires —
  no condition met, nothing new, no `full` line in NEXT — still ran the pinned `claude-opus-5` instead of the
  light bookkeeping model; suggestion in the report is to default such a wake to light and to print its reason
  as `cap`, not `scheduled`.
- **One news line posted to the sibling campaigns** (`expmon handoff tell`, id `nafcc29`): the text
  finetune-size reading under both bars, with its proof file. No hand-off was needed: nothing here waits on
  another loop.
- **The efficiency line "3.2 h (13 %) waiting for the owner" does not apply this wake**: no question is open,
  `BLOCKED.md` is absent, and the only thing that could go to the owner (a second seed of the running rung) is
  conditional on a number that does not exist yet.

**Verifier findings of wake 17 (0 unsupported, 4 provisional) and what this wake did.** All four were
re-derived by the verifier itself and confirmed exact; the work was labels, not numbers. (1) *The pooled size
verdict* — **newly downgraded, now applied**: it carries `provisional:` here and the deliverable says so too.
(2) *The floor read* — stays `provisional:` by its own terms (two models differing in more than one thing).
(3) *Gate 3's reference* — stays `provisional:` for one contingency only: a seed 43 of the running rung the
owner has not funded. (4) *The `ft_Tfull` comparison* — stays `provisional:` on purpose; a waypoint, not a
control.

## Blockers / needs the owner
**None.** `BLOCKED.md` is absent and no `REQUEST`, `GATE` or `ALERT` file exists. The only thing that could go
back to the owner is the **second seed of the 500,000-row rung**, and only if seed 42 lands within 10 points
of the text-pretrained rung — the owner set that condition himself, and it overruns the 185-GPU-hour budget,
so the wake launches nothing there on its own and asks only when the number exists.

## What the next wake does
1. **When 207829 ends** (≈ 2026-12-29 16:00): health-list it against the law's bars — 3,539 / 3,539 steps =
   452,959 rows = 1 epoch, 0 NaN in the logged loss, 0 OOM, 0 traceback, config check 0 unexpected, last-10
   training loss below the run's own first logged point (1.318). If it ended TIMEOUT with a newer
   `checkpoint-N`, the pre-authorised resume applies (same recipe, it resumes; max 4 resume relaunches) and
   **207830 must be re-submitted**, because `afterok` will not fire on a TIMEOUT.
2. **When 207830 ends**: check 3 / 3 parts `rc=0`, 1,500 / 1,500 rows judged per part, `judge_unparseable` 0,
   0 `exceeds` in the LOG, six eval-code md5s equal job 204778's. Then pair with `scripts/paired_judge.py`
   (CPU, 0 GPU-h): **deciding** against arm F seed 42 (jobs 205119 + 205741), **reported** against arm S1
   seed 42 (205120 + 205955) and against the reference S2 seed 42.
3. **Write the result into `docs/textonly_reference.md`** (ladder table row, the running-rung section, the
   spend line), report it under BOTH bars as this wake did for the size reading, and `expmon note` it. If seed
   42 lands within 10 points of arm S1, write ONE question to the owner for the second seed (≈ 43 GPU-h, which
   overruns the budget); otherwise record that the condition failed and close the rung.
4. **Then the campaign's stop rule is met** (gates 1 and 2 read, gate 3's reference written): `expmon campaign
   report` → `expmon campaign retro` → fill `RETRO.md` "Lessons" → one `expmon gripe -c retro` line →
   `expmon campaign standby`.
