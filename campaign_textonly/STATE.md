# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 15 · 2026-12-27 04:10 · model claude-opus-5 · reason: the wait `job:206936` ended, and it ended TIMEOUT ·
window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**This wake diagnosed the one failure (the reference's floor read hit its wall), kept the half of it that is
complete and healthy, relaunched ONLY the unfinished half, and wrote the measured floor into the reference
document.** No gate changed. 1 of 2 submissions used. No code was written or edited.

## TL;DR — where this leaves the question (readable as an email)

**Nothing about the science moved this wake. The campaign's whole ladder is still read at both training seeds
and the text-only reference the owner asked for is still written: one pretraining stage before the question
finetune is what makes compression work on plain text at all (+31.7 to +41.5 points, question by question,
against the same finetune with no pretraining); which corpus it used does not matter (all four readings inside
±2 points); tripling the question rows from 28,000 to 100,000 buys +0.9 to +2.3 points, which clears the pass
bar at one seed and pooled over the two (+2.0 points [+0.5, +3.4]) but not at both seeds separately; and the
learning rate does not matter (+0.5 to −1.0 points). The reference is arm S2 (page pretraining + the pinned
100,000-row finetune): out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, 8.9 to 10.3 points
behind the same decoder reading the text uncompressed — four to five times the owner's 2-point good-enough
bar, met by no rung. NEW this wake: the reference's "wrong documents" floor on out-of-domain text is 12.6 %,
less than half the 25.7 % of the page model it replaces — the reference leans much less on what the decoder
already knows, which makes its 71.7 % more credible, not less. Spend 109.0 of 185 GPU-hours, 1.6 booked;
26 of 30 cells. The SAME TWO questions still wait on the owner: the shape of the pass bar (0 GPU-hours, it
changes exactly one verdict) and whether to spend about 43 GPU-hours on one seed of the 500,000-row rung.**

**Settled**
- **THE REFERENCE'S WRONG-DOCUMENT FLOOR IS MEASURED ON OUT-OF-DOMAIN TEXT: 12.6 %** (job 206936, part 1 of 2).
  `expQ/textonly/ft_S2_s42/model` answering the 1,500 MRQA questions from **another question's documents**:
  judge **.1260**, n 1,500, one chunk (CML 4096), `eval_seq_206936.out:1730`. Health: 1,500 / 1,500 rows, a
  `judge` on every row, `judge_unparseable` **0** (`:1738`), `=== eval_seq set 1 rc=0` (`:1740`), 0 empty
  predictions, **0** of 1,500 answers above 1,200 characters, mean answer 234.4 characters, 0 `exceeds` in the
  log, six eval-code md5s equal reference read 204778's (`:1,2,5,6,7,8`). **The comparable read of the page
  model `ft_D_s42` gave 25.7 %** (job 204875), so the reference answers from parametric memory **half as
  often**. Per source the same: BioASQ 25.2 % and TextbookQA 32.4 % against `ft_D_s42`'s 45.6 % and 59.2 %.
  Written into `docs/textonly_reference.md` (Table 2's floor rows, Table 3's floor field, and the arm-F
  section, where the quoted floor now names its model).
- **GATE 2's SECOND DECIDING DIFFERENCE — L (lr 2e-5) − S2 (lr 1e-4) — IS READ AT BOTH SEEDS AND CLOSED**
  (wake 14, unchanged), both 100,000 rows = 781 steps = 1 epoch, same start `expQ/firstshot/D/model`, n 1,500
  paired per set per seed: deciding chunked MRQA **+0.5 pt** [−1.4, +2.5] p .643 (118 / 110) at seed 42 and
  **−0.3 pt** [−2.3, +1.6] p .791 (111 / 116) at seed 43; HotpotQA at 10 paragraphs **−0.1 pt** [−2.2, +1.9]
  p .949 and **−1.0 pt** [−3.1, +1.1] p .388; MRQA one chunk −0.3 and +0.9 pt. **Verdict
  (`CAMPAIGN.md:56`): no difference registered at n 1,500; the page chain's 2e-5 stands.** It does NOT flip
  with the shape of the bar: pooled (n 3,000) chunked MRQA **+0.1 pt** [−1.3, +1.5], HotpotQA **−0.6 pt**
  [−2.0, +0.9]. Files `expQ/textonly/gate2/gate2_s42_L_pairings.txt`, `gate2_s43_L_pairings.txt`,
  `gate2_pooled_L_pairings.txt`; jobs 206866 + 206055 and 206867 + 206615.
- **The law's FOURTH prediction is marked WRONG at both seeds** (`CAMPAIGN.md:164`): it predicted "lr 1e-4
  beats 2e-5 at 100,000 rows"; measured +0.5 / −0.3 pt chunked MRQA and −0.1 / −1.0 pt HotpotQA.
- **GATE 3's REFERENCE IS WRITTEN** (`docs/textonly_reference.md`, Table 3): **arm S2** — page pretraining
  (`expQ/firstshot/D/model`) + the pinned 100,000-row question finetune at lr 1e-4, models
  `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, **chunked MRQA .7173 / .7167, HotpotQA .7127 / .7093**,
  gap to the uncompressed decoder 8.9 / 9.0 pt and 9.9 / 10.3 pt (paired, all p .000), 8 tokens per slot /
  53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`, the seven code md5s listed. The law's rule
  ("highest MRQA + HotpotQA at both seeds") selects no rung literally — L leads at seed 42 (143.4 of 200
  summed) and S1 at seed 43 (142.7) — so the written tie-break is: **S2 is the only rung within 0.4 pt of the
  best at both seeds (143.0 / 142.6) and has the highest two-seed total (285.6 vs 284.8 S1, 284.7 L, 279.5
  Z28)**, and it starts from the checkpoint the page chain already owns. The three leaders are separated by
  less than the instrument resolves (±1.7 / ±2.1 pt), so this is a tie-break, not a measured win.
- **ARM L IS TRAINED AND HEALTHY AT BOTH SEEDS** — seed 42 job 206616 (8.77 GPU-h, last loss .6223 below its
  first point .8212) and seed 43 job 206851 (8.64 GPU-h, 781 / 781 steps = 99,936 rows = 1 epoch at
  39.70 s/it, 0 NaN / 0 OOM / 0 traceback, config check 0 unexpected, last loss .6149 below its first .826).
- **ARM L's TWO READS ARE COMPLETE AND HEALTHY** — jobs 206866 and 206867, 3.18 GPU-h each, 3 / 3 parts rc=0,
  seed 42 chunked MRQA **.7227** / one chunk **.7267** / HotpotQA **.7113**, seed 43 **.7133** / **.7253** /
  **.6993**; 1,500 / 1,500 judged per part, `judge_unparseable` 0 six times, six md5s equal 204778's.
- **GATE 2's FIRST DECIDING DIFFERENCE — S2 (100,000 rows) − Z28 (28,000) — IS READ AT BOTH SEEDS**: deciding
  chunked MRQA **+0.9 pt** [−1.1, +2.9] and **+1.3 pt** [−0.7, +3.3]; HotpotQA **+2.3 pt** [+0.2, +4.4] p .042
  and **+1.7 pt** [−0.3, +3.7] p .134; one chunk +1.9 and −0.1 pt. **Under the law as written 100,000 rows are
  NOT recommended over 28,000** (the bar needs one set at ≥ +2 pt with its CI above 0 at BOTH seeds); 28,000
  cannot be called the recommended size either. Pooled over the two seeds (n 3,000) HotpotQA **+2.0 pt**
  [+0.5, +3.4] p .011 DOES clear it: **the only reading of this campaign that flips with the shape of the bar.**
- **GATE 1 IS CLOSED IN FULL, BOTH SEEDS.** **S1 − F**: chunked MRQA **+33.5 pt** [+30.7, +36.4] and
  **+31.7 pt** [+28.9, +34.3]; HotpotQA **+41.5 pt** [+38.7, +44.4] and **+40.7 pt** [+37.7, +43.8], all
  p .000 → text pretraining earns its place at both seeds, 16× the bar. **S2 − S1**: chunked MRQA **+0.4**
  [−1.3, +2.1] and **+0.9** [−0.7, +2.7]; HotpotQA **+0.5** [−1.3, +2.2] and **−1.0** [−2.7, +0.7] → all four
  inside ±2 pt, "no difference registered at n 1,500".
- **THE GAP TO THE UNCOMPRESSED DECODER, paired per question, n 1,500 per reading, all p .000** — twenty-three
  readings of the rungs that HAVE a pretraining stage, **every one between +7.7 and +12.2 pt, every interval
  above zero**. **No rung meets the owner's 2-pt good-enough bar at either seed**; the smallest gap is 7.7 pt.
  (`expQ/textonly/gate2/gate2_L_gap_to_uncompressed.txt` and the gate-1 files.)
- **ARM F AGAINST THE UNCOMPRESSED DECODER, paired** (`gate1_armF_gap_to_uncompressed.txt`, six readings of
  n 1,500, all p .000): chunked MRQA **+42.9** and **+41.6 pt**, one chunk **+43.0** and **+40.7**, HotpotQA
  **+51.9** and **+49.9**. Arm F's collapse replicates at both seeds — chunked MRQA .3780 / .3907, one chunk
  .3767 / .4000, HotpotQA .2927 / .3127 (jobs 205741, 206225).
- **Where the gain of pretraining sits replicates across seeds** (chunked MRQA, 250 questions per source,
  s42 / s43): RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP **+40.8 / +38.0**, RACE
  **+36.8 / +37.2** against TextbookQA **+8.8 / +6.8** and BioASQ **+20.8 / +18.4**. HotpotQA bridge
  **+50.2 / +49.2**, comparison **+7.3 / +6.9**.
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F
  s42, p .902) and −0.5 pt (arm S1 s42, p .621), while the July text-only model the test must register gives
  **+8.8 pt** [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full**: 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a self-pair and
  recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13 %** of MRQA's questions and 0.00 % of
  HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked MRQA read
  registers **+2.7 pt** [+0.9, +4.5] (job 204966).
- `provisional:` **the text-pretrained 100,000-row rung beats this project's previous best text model on
  HotpotQA at both seeds**: S1 − `ft_Tfull` +3.3 pt [+0.9, +5.8] p .011 (s42) and +4.3 pt [+1.9, +6.9] p .001
  (s43); on MRQA the two are level. Kept provisional, as the verifier asked: `ft_Tfull` is not an arm of this
  campaign and differs in start weights, training set and stage set at once — a waypoint, not a control.

**Open, and running** (1 cell; **1 of 2 submissions used this wake**)
- **The reference's floor read, part 2 — job 206990**, submitted this wake, PENDING (Resources) at 04:10.
  `-p gpu-be -x homer-[005-009] --requeue --time 2:05:00`, `--env MNT=512 --env PX=1003520`, argv
  `expQ/textonly/ft_S2_s42/model pisco CML=4096 TOPK=10 expQ/textonly/nodoc/text_hotpotqa_1500_shuf` — the
  multi-hop half of the floor read that 206936 could not finish. Part 1 is NOT re-run (see the failure below).
- **Not started and not startable by the wake:** Z500 (round 3) — behind the owner checkpoint.
  **Nothing else in this law is launchable.**

## The one failure this wake, diagnosed to a cause (state + exit code + log together)
**Job 206936 — TIMEOUT 0:0, 01:20:04 of `--time 1:20:00`, homer-012** (`sacct -j 206936 -D -X`). Verdict
`closed` with the evidence; **part 1 kept, part 2 relaunched as 206990** (relaunch 1 of the 2 the law allows
for this cell, `CAMPAIGN.md` pre-authorised row "a wall-time misestimate").
- **What survived:** part 1 (MRQA with wrong documents) finished and is healthy — the Settled bullet above.
- **What was lost:** part 2 (HotpotQA with wrong documents) reached `[30/1500]` (`eval_seq_206936.out:1800`)
  before the wall.
- **Cause, measured, not guessed:** the wall was derived from the SAME read on ANOTHER model (job 204875's
  total 1:02:50 × 1.25). Generation time is set by how much the MODEL writes, not by the question set: on
  wrong documents the reference writes **234.4 characters per answer against `ft_D_s42`'s 71.1**, so mean
  decode is **2.7575 s/question against 0.8863** (`eval_seq_206936.out:1711` vs `eval_seq_204875.out:1711`)
  and part 1's generation alone took **4,310 s** (`:1679`) of an 80-minute wall. No node fault, no code fault,
  no NaN, no OOM; the six eval-code md5s are the frozen reference set.
- **New wall, re-derived from this model's own output:** part 2 generation = part 1's 4,310 s × the 1.19
  part-2/part-1 ratio measured on 204875 (1,778 / 1,495 s) = **5,125 s**, which agrees with part 2's own
  3.33 s/question over its first 30 rows; + 120 s model load + ≈ 400 s judge = 5,645 s × 1.25 = **1:58**,
  set to **2:05:00** (SLURM bills actual use, so over-sizing a wall spends no GPU-hour).
- **Why only part 2 was relaunched:** `eval_mm_4b.sh`'s done markers carry `$SLURM_JOB_ID`
  (`eval_mm_4b.sh:68-70` — "the job id survives a requeue, so a new launch (new id) always regenerates"), so a
  fresh 2-part job would regenerate part 1 and **overwrite a complete, healthy result file**, at a cost of
  ≈ 1.3 GPU-h. `eval_seq.sbatch` takes the sets positionally, so part 2 was passed alone with the same
  `KEY=VAL` exports it had in the original argv (`CML=4096 TOPK=10`, env `MNT=512 PX=1003520`).
- Added to `known_issues.md` as one row (symptom → verdict → action).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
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
| 206936 | floor read of gate 3's reference (2 parts) | ended **TIMEOUT 0:0**, `closed` | 1:20:04 | **1 / 2 parts** | 1.33 GPU-h; part 1 kept, MRQA floor **.1260** |
| 206990 | floor read of gate 3's reference, part 2 only | submitted this wake, PENDING | — | 0 / 1 part | `-p gpu-be --time 2:05:00`; ≈ 1.6 GPU-h |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds; paired against the uncompressed decoder | nothing — closed |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds | nothing — closed; runner-up for the reference (two-seed total 284.8) |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; **its wrong-document floor is now measured on out-of-domain text (12.6 %)** | **closed — it IS gate 3's reference**; only the multi-hop half of its floor read is outstanding (206990), and it changes no gate |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed**: not recommended over 28,000 under the law as written, recommended under a pooled bar |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered at n 1,500 per seed or pooled; the page chain's 2e-5 stands |
| Z500 whole set, 453,023 rows | not started (round 3) | **OWNER CHECKPOINT OPEN** (BLOCKED.md section 2). The law's rule at `CAMPAIGN.md:78` selects option (ii) — 500,000 rows with NO pretraining — because gate 1 put arm F 31.7 to 41.5 pt under S1. Recommended form: **(ii) at ONE seed first, 42.5 GPU-h, inside the remaining 76 h**; second seed only if seed 42 lands within 10 pt of S1. The committed launcher already supports it with no code change (`--env START_ARM=F … ft_to.sbatch Z500 42`, `scripts/textonly/ft_to.sbatch:43,49-57`) |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **one ✗ line for this campaign, 206936 TIMEOUT, diagnosed above to a measured cause** and
  cleared by a verdict. Everything else of this campaign has ended with a verdict.
- Part 1 of 206936 passes the full read health list: 1,500 / 1,500 rows, a `judge` on every row,
  `judge_unparseable` 0, 0 `exceeds` in the log, 0 empty predictions, 0 answers above 1,200 characters, mean
  234.4 characters, `set 1 rc=0`, six eval-code md5s equal reference read 204778's.
- Spend **109.0 of 185 GPU-h** on finished cells (107.7 + 1.33); **≈ 1.6 more booked** (206990).
  **Cells 26 of 30.** Z500 at two seeds is ≈ 85 GPU-h against ≈ 74 remaining, which is why the owner
  checkpoint carries the budget as well as the start, and why the recommendation is one seed (42.5 h) first.
- **Submissions 1 of 2 used**: 206990. Nothing else in the law is launchable without the owner.
- **No code was written or edited this wake.** Files written: `docs/textonly_reference.md` (the floor rows and
  field, the read-cost rule, the per-source floor sentence), `campaign_textonly/known_issues.md` (one row),
  this file. Nothing is owed `--after-commit`; the code review is empty.
- **`expmon display --exp textonly` refreshed** (26 rows). It still writes "0 results + 26 runs — no results
  table"; that is the open expmon defect a95163a1, so the deliverable table lives in
  `docs/textonly_reference.md` by hand. Two +1s filed this wake: 4e86225e (a TIMEOUT cell with half its parts
  complete is reported as a bare `✗ TIMEOUT`, with a concrete `EXPMON_PART` suggestion) and ec336139 (no way
  to size a read's wall from the previous run's own `time_decode_mean_s`).
- **The "PROMISING, then ONE repeat" rule (`CAMPAIGN.md:72-77`) was re-checked and does NOT apply to any arm.**

**Verifier findings of wake 14 (0 unsupported, 3 provisional) and what this wake did.** All three were
re-checked and the verifier's own note says the numbers check out. (1) *Gate 3's reference* — the file and
every number verified; it stays `provisional:` only because the 500,000-row rung could re-open the choice.
(2) *Gate 2's size difference* — exact; it stays flagged as the one reading that flips with the owner's open
question, which is the honest state. (3) *The `ft_Tfull` comparison* — stays `provisional:` on purpose.

## Blockers / needs the owner
**TWO questions, both in `campaign_textonly/BLOCKED.md`, both unchanged and unanswered.**
1. **The shape of the pass bar** (written wake 8): should the +2-point bar of gates 1 and 2 be read on the two
   seeds pooled (3,000 questions) instead of at each seed separately? Cost of the recommended option:
   **0 GPU-hours**; it weakens no judge, no guard and no hard rule, and restores two lines of `CAMPAIGN.md` if
   undone. **It changes exactly one reading**: 28,000 → 100,000 rows is "not earned" per seed and "earned on
   multi-hop text" pooled (+2.0 pt [+0.5, +3.4] p .011). Gate 1's two differences and gate 2's rate difference
   read the same either way.
2. **The Z500 owner checkpoint** (written wake 14, the law's `CAMPAIGN.md:78`): should the 500,000-row
   finetune run, and in which form? Two seeds cost ≈ **85 GPU-h** against ≈ 74 remaining of 185.
   **Recommended: option (ii), 500,000 rows with NO pretraining, at ONE seed first, ≈ 42.5 GPU-h**, inside the
   remaining budget and needing no budget decision; the second seed only if seed 42 lands within 10 pt of S1.
   Declining costs 0 and closes the campaign with the reference written.
The law stands as written until the owner answers, and every gate is reported under both readings of the bar.

## What the next wake does
1. **Health-list job 206990** when it lands: 1 / 1 part rc=0, 1,500 / 1,500 rows judged, `judge_unparseable` 0,
   0 `exceeds`, six eval-code md5s equal 204778's. Write its number into Table 2's floor row and Table 3's
   floor field of `docs/textonly_reference.md` (the comparable read of `ft_D_s42` gave HotpotQA 24.0, job
   204875) and `expmon verdict`. **If it TIMEOUTs again** (relaunch 2 of 2 would be the last the law allows),
   the cause is in `known_issues.md`: size from `time_decode_mean_s` × 1,500 × 1.25, never from another
   model's elapsed.
2. **If a REQUEST has arrived, execute it first.** For the pass bar: apply the owner's words exactly, restate
   gate 2's size verdict under the chosen form in `CAMPAIGN.md` and `docs/textonly_reference.md`, delete the
   REQUEST. For Z500: launch exactly the form chosen (`--env START_ARM=F`, `--time 2-12:00:00`, `-p gpu
   --requeue`, `gpucap land a100 1` first) and chain its three-part read `--dependency afterok`.
3. **If neither question is answered, there is nothing left to launch or decide**: NEXT becomes
   `waiting-owner` once 206990 is health-listed. Do NOT start Z500, and do not re-open a closed arm.
4. **Close-out, only when the owner declines Z500 or its reading is in:** `expmon campaign report`, then
   `expmon campaign retro`, fill RETRO.md "Lessons", one `expmon gripe -c retro` line, then
   `expmon campaign standby`. Everything the close-out needs is already written except Z500's row.
