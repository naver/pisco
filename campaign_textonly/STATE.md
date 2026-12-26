# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 · 2026-12-27 02:35 · model claude-opus-5 · reason: the wait `job:206866,206867` ended ·
window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**This wake closed GATE 2's learning-rate difference at both seeds** (the last comparison the campaign could
run without an owner decision), health-listed the three finished jobs, gave arm L its six paired gap readings
to the uncompressed decoder, **wrote gate 3's reference into `docs/textonly_reference.md`**, launched the
reference's floor read, and **wrote the Z500 owner checkpoint**. Round 2 is finished. 1 of 2 submissions used.

## TL;DR — where this leaves the question (readable as an email)

**Every question this campaign can answer from models already on disk is now answered at both training seeds,
and the text-only reference the owner asked for is written. One pretraining stage before the question finetune
is what makes compression work on plain text at all (+31.7 to +41.5 points, question by question, against the
same finetune with no pretraining); which corpus it used does not matter (all four readings inside ±2 points);
tripling the question rows from 28,000 to 100,000 buys +0.9 to +2.3 points, which clears the pass bar at one
seed and clears it pooled over the two (+2.0 points [+0.5, +3.4]) but not at both seeds separately; and the
learning rate does not matter at all — a five-times-lower rate moves +0.5 to −1.0 points, inside the band at
both seeds and pooled, so the page chain's 2e-5 stands. The reference is arm S2 (page pretraining + the pinned
100,000-row finetune): out-of-domain text 71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, which is 8.9 to 10.3
points behind the same decoder reading the text uncompressed — four to five times the owner's 2-point
good-enough bar, met by no rung of the ladder. Spend 107.7 of 185 GPU-hours, 1.1 booked; 25 of 30 cells. TWO
questions now wait on the owner: the shape of the pass bar (0 GPU-hours, it changes exactly one verdict) and
whether to spend about 43 GPU-hours on one seed of the 500,000-row rung — the only rung left, and the one that
would test the PISCO paper's own claim that pretraining stops mattering at 450,000 training questions.**

**Settled**
- **GATE 2's SECOND DECIDING DIFFERENCE — L (lr 2e-5) − S2 (lr 1e-4) — IS READ AT BOTH SEEDS AND CLOSED**,
  both 100,000 rows = 781 steps = 1 epoch, same start `expQ/firstshot/D/model`, same recipe, seed held, n 1,500
  paired per set per seed: deciding chunked MRQA **+0.5 pt** [−1.4, +2.5] p .643 (118 / 110) at seed 42 and
  **−0.3 pt** [−2.3, +1.6] p .791 (111 / 116) at seed 43; HotpotQA at 10 paragraphs **−0.1 pt** [−2.2, +1.9]
  p .949 (123 / 125) and **−1.0 pt** [−3.1, +1.1] p .388 (124 / 139); MRQA one chunk −0.3 and +0.9 pt.
  **Verdict (`CAMPAIGN.md:56`): no difference registered at n 1,500; the page chain's 2e-5 stands.** All six
  readings inside the ±2 pt band, no CI excluding 0, the two seeds disagreeing in sign on every set. **This
  answer does NOT flip with the shape of the bar**: pooled over the two seeds (n 3,000 question-seed pairs)
  chunked MRQA **+0.1 pt** [−1.3, +1.5] p .925, HotpotQA **−0.6 pt** [−2.0, +0.9] p .479, one chunk +0.3 pt.
  Files `expQ/textonly/gate2/gate2_s42_L_pairings.txt`, `gate2_s43_L_pairings.txt`,
  `gate2_pooled_L_pairings.txt`; jobs 206866 + 206055 and 206867 + 206615.
- **The law's FOURTH prediction is marked WRONG at both seeds** (`CAMPAIGN.md:164`): it predicted "lr 1e-4
  beats 2e-5 at 100,000 rows"; measured +0.5 / −0.3 pt chunked MRQA and −0.1 / −1.0 pt HotpotQA.
- **GATE 3's REFERENCE IS WRITTEN** (`docs/textonly_reference.md`, Table 3): **arm S2** — page pretraining
  (`expQ/firstshot/D/model`) + the pinned 100,000-row question finetune at lr 1e-4, models
  `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, **chunked MRQA .7173 / .7167, HotpotQA .7127 / .7093**,
  gap to the uncompressed decoder 8.9 / 9.0 pt and 9.9 / 10.3 pt (paired, all p .000), 8 tokens per slot /
  53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`, the seven code md5s listed. The law's rule
  ("highest MRQA + HotpotQA at both seeds") selects no rung literally — L leads at seed 42 (143.4 of 200
  summed) and S1 at seed 43 (142.7) — so the tie-break used and written down is: **S2 is the only rung within
  0.4 pt of the best at both seeds (143.0 / 142.6) and has the highest two-seed total (285.6 vs 284.8 S1,
  284.7 L, 279.5 Z28)**, and it starts from the checkpoint the page chain already owns. The three leaders are
  separated by less than the instrument resolves (±1.7 / ±2.1 pt), so this is a tie-break, not a measured win.
- **ARM L IS TRAINED AND HEALTHY AT BOTH SEEDS** — seed 42 job 206616 (8.77 GPU-h, last loss .6223 below its
  first point .8212) and **seed 43 job 206851, COMPLETED 0:0 08:38:28 homer-006 = 8.64 GPU-h, 781 / 781 steps =
  99,936 rows = 1 epoch at 39.70 s/it**, 0 NaN / 0 OOM / 0 traceback, config check **5 difference(s), 0
  unexpected** (`ft_to_206851.out:22`), last logged loss **.6149** below its own first point **.826**
  (`:4370-4480`), train_loss .6483, eval_loss .6293 Rouge-L .7684 (health only), model written.
- **ARM L's TWO READS ARE COMPLETE AND HEALTHY** — jobs 206866 and 206867, COMPLETED 0:0 03:10:39 and 03:10:44
  on homer-012 = 3.18 GPU-h each, 3 / 3 parts rc=0 each (`:1740,3479,5199`), seed 42 chunked MRQA **.7227** /
  one chunk **.7267** / HotpotQA **.7113**, seed 43 **.7133** / **.7253** / **.6993**. 1,500 / 1,500 rows judged
  per part, `judge_unparseable` 0 six times (`:1738,3477,5197`), 0 `exceeds` in either log, 0 empty predictions,
  2 of 9,000 answers above 1,200 characters, mean answer 165.7 to 174.0 characters. All six eval-code md5s equal
  reference read 204778's in both logs.
- **GATE 2's FIRST DECIDING DIFFERENCE — S2 (100,000 rows) − Z28 (28,000) — IS READ AT BOTH SEEDS** (wake 13,
  unchanged): deciding chunked MRQA **+0.9 pt** [−1.1, +2.9] and **+1.3 pt** [−0.7, +3.3]; HotpotQA **+2.3 pt**
  [+0.2, +4.4] p .042 and **+1.7 pt** [−0.3, +3.7] p .134; one chunk +1.9 and −0.1 pt. **Under the law as
  written 100,000 rows are NOT recommended over 28,000** (the bar needs one set at ≥ +2 pt with its CI above 0
  at BOTH seeds; only seed 42's HotpotQA delivers it), and 28,000 cannot be called the recommended size either
  (its step up is not inside ±2 pt at both seeds). Pooled over the two seeds (n 3,000) HotpotQA **+2.0 pt**
  [+0.5, +3.4] p .011 DOES clear it: **the only reading of this campaign that flips with the shape of the bar**.
- **GATE 1 IS CLOSED IN FULL, BOTH SEEDS** (wakes 10 and 12, unchanged). **S1 − F**: chunked MRQA **+33.5 pt**
  [+30.7, +36.4] and **+31.7 pt** [+28.9, +34.3]; HotpotQA **+41.5 pt** [+38.7, +44.4] and **+40.7 pt**
  [+37.7, +43.8], all p .000 → text pretraining earns its place at both seeds, 16× the bar. **S2 − S1**:
  chunked MRQA **+0.4** [−1.3, +2.1] and **+0.9** [−0.7, +2.7]; HotpotQA **+0.5** [−1.3, +2.2] and **−1.0**
  [−2.7, +0.7] → all four inside ±2 pt, "no difference registered at n 1,500".
- **THE GAP TO THE UNCOMPRESSED DECODER, paired per question, n 1,500 per reading, all p .000** — now
  **twenty-three** readings of the rungs that HAVE a pretraining stage, **every one between +7.7 and +12.2 pt,
  every interval above zero**. The six added this wake are arm L: chunked MRQA **+8.4 pt** [+6.2, +10.7] (s42)
  and **+9.3 pt** [+7.1, +11.7] (s43), one chunk **+8.0** and **+8.1**, HotpotQA **+10.1** [+7.7, +12.5] and
  **+11.3** [+8.9, +13.7] (`expQ/textonly/gate2/gate2_L_gap_to_uncompressed.txt`).
  **No rung meets the owner's 2-pt good-enough bar at either seed**; the smallest gap on record is 7.7 pt.
- **ARM F AGAINST THE UNCOMPRESSED DECODER, paired** (wake 13, unchanged):
  `expQ/textonly/gate1/gate1_armF_gap_to_uncompressed.txt`, six readings of n 1,500, all p .000 — chunked MRQA
  **+42.9 pt** and **+41.6 pt**, one chunk **+43.0** and **+40.7**, HotpotQA **+51.9** and **+49.9**.
- **ARM F's collapse replicates at both seeds** — chunked MRQA .3780 / .3907, one chunk .3767 / .4000,
  HotpotQA .2927 / .3127 (jobs 205741, 206225); both seeds 31.7 to 41.5 pt below S1.
- **Where the gain of pretraining sits replicates across seeds** (chunked MRQA, 250 questions per source,
  s42 / s43): RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP **+40.8 / +38.0**, RACE
  **+36.8 / +37.2** against TextbookQA **+8.8 / +6.8** and BioASQ **+20.8 / +18.4**. HotpotQA bridge
  **+50.2 / +49.2**, comparison **+7.3 / +6.9**.
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F
  s42, p .902) and −0.5 pt (arm S1 s42, p .621), while the July text-only model the test must register gives
  **+8.8 pt** [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full** (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a
  self-pair and recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13 %** of MRQA's
  questions and 0.00 % of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the
  deciding chunked MRQA read registers **+2.7 pt** [+0.9, +4.5] (job 204966).
- `provisional:` **the text-pretrained 100,000-row rung beats this project's previous best text model on
  HotpotQA at both seeds**: S1 − `ft_Tfull` +3.3 pt [+0.9, +5.8] p .011 (s42) and +4.3 pt [+1.9, +6.9] p .001
  (s43); on MRQA the two are level. Kept provisional, as the verifier asked: `ft_Tfull` is not an arm of this
  campaign and differs in start weights, training set and stage set at once — a waypoint, not a controlled
  comparison.

**Open, and running** (1 cell; **1 of 2 submissions used this wake**)
- **The reference's floor read — job 206936**, submitted this wake, `-p gpu-be -x homer-[005-009] --requeue
  --time 1:20:00`, `--env MNT=512 --env PX=1003520`. The law's 1-GPU-h floor read of gate 3's reference cell
  (`CAMPAIGN.md:37`, owner 2026-12-25): `expQ/textonly/ft_S2_s42/model` on the same questions with ANOTHER
  question's documents (`expQ/textonly/nodoc/text_mrqa_ood_1500_shuf` and `text_hotpotqa_1500_shuf`), argv for
  argv the line of job 204875, only the model dir changed. `--time` MEASURED: 204875 ran 1:02:50 × 1.25 =
  1:18:33. Lands ≈ 04:00.
- **Not started and not startable by the wake:** Z500 (round 3) — behind the owner checkpoint written this wake.
  **Nothing else in this law is launchable.**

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
| 206936 | floor read of gate 3's reference (2 parts) | submitted this wake | — | 0 / 2 parts | `-p gpu-be --time 1:20:00`; lands ≈ 04:00 |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds; paired against the uncompressed decoder | nothing — closed |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds: .7133 / .7180 / .7080 and .7073 / .7293 / .7193 | nothing — closed; runner-up for the reference (two-seed total 284.8) |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds: .7173 / .7300 / .7127 and .7167 / .7167 / .7093 | **closed — it IS gate 3's reference** (highest two-seed total 285.6, within 0.4 pt of the best at both seeds); its floor read 206936 is running |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed**: gate 2's size difference (+0.9 / +2.3 and +1.3 / +1.7 pt) — not recommended over 28,000 under the law as written, recommended under a pooled bar |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds: .7227 / .7267 / .7113 and .7133 / .7253 / .6993 | **closed**: no difference registered at n 1,500 per seed or pooled; the page chain's 2e-5 stands |
| Z500 whole set, 453,023 rows | not started (round 3) | **OWNER CHECKPOINT WRITTEN this wake** (BLOCKED.md section 2). The law's rule at `CAMPAIGN.md:78` selects option (ii) — 500,000 rows with NO pretraining, the paper's recipe at the paper's size — because gate 1 put arm F 31.7 to 41.5 pt under S1, not inside ±2 pt. Recommended form: **(ii) at ONE seed first, 42.5 GPU-h, inside the remaining 76 h**, second seed funded only if seed 42 lands within 10 pt of S1. The committed launcher already supports it with no code change (`--env START_ARM=F … ft_to.sbatch Z500 42`, `scripts/textonly/ft_to.sbatch:43,49-57`) |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**. All three finished jobs COMPLETED 0:0 and passed their
  health list (above): 1 training (781 / 781 steps = 99,936 rows = 1 epoch, 0 NaN / 0 OOM / 0 traceback, config
  check 0 unexpected, last loss .6149 below its own first point .826) and 2 reads (3 / 3 parts rc=0 each,
  1,500 / 1,500 judged per part, `judge_unparseable` 0 six times, 0 `exceeds`, 0 empty, six eval-code md5s
  equal reference read 204778's in both logs).
- Spend **107.7 of 185 GPU-h** on finished cells (92.7 + 8.64 + 3.18 + 3.18); **1.1 more booked** (206936).
  **Cells 25 of 30.** Round 2 finished at 107.7 of 185 GPU-h, inside the 108 forecast at wake 12. Z500 at two
  seeds is ≈ 85 GPU-h against ≈ 76 remaining, which is why the checkpoint carries the budget as well as the
  start, and why the recommendation is one seed (42.5 h) first.
- **Submissions 1 of 2 used**: 206936, the reference's floor read. Nothing else in the law is launchable
  without the owner.
- **No code was written or edited this wake.** Files written: `campaign_textonly/CAMPAIGN.md` (the prediction
  marking only), `campaign_textonly/BLOCKED.md` (one new section), `docs/textonly_reference.md` (gate 2's rate
  section, gate 3's reference, the updated health and gap tables), this file, four pairing files and three
  pooled inputs under `expQ/textonly/gate2/`. Nothing is owed `--after-commit`; the code review is empty.
- **`expmon display --exp textonly` refreshed** (25 rows). It still writes "0 results + 25 runs — no results
  table"; that is the open expmon defect a95163a1 (+1 added this wake), so the deliverable table lives in
  `docs/textonly_reference.md` by hand. A second +1 went to 58298520 (no verb for a pooled two-seed paired
  read; this wake hand-built the pooled inputs twice).
- **The "PROMISING, then ONE repeat" rule (`CAMPAIGN.md:72-77`) was checked and does NOT apply to any arm.**
  It is for a gain that clears the usual bar (sign test p < 0.05 at every seed) but not the noise band. Gate 2's
  size difference is p .042 / .134 on HotpotQA and p .434 / .238 on chunked MRQA, so it never enters; the rate
  difference is a null. No repeat on `eval_data/longdoc_text_1500` is owed.

**Verifier findings of wake 13 (0 unsupported, 3 provisional) and what this wake did.** (1) *Gate 2's size
difference, provisional because the law's bar needs ≥ +2 pt at both seeds and it has it at one* — the number is
exact and the verdict is now written under BOTH readings of the bar in `docs/textonly_reference.md`; it stays
flagged as the one reading that flips with the owner's open question, which is the honest state, not an
unsupported claim. (2) *Arm F's "41.6 to 51.9 pt behind the uncompressed decoder", downgraded at wake 12
because no paired file existed* — **fixed at wake 13** and re-checked here: the six paired readings are in
`gate1_armF_gap_to_uncompressed.txt`. (3) *The `ft_Tfull` comparison* — stays `provisional:` on purpose, as the
verifier asked.

## Blockers / needs the owner
**TWO questions, both in `campaign_textonly/BLOCKED.md`.**
1. **The shape of the pass bar** (written wake 8, unanswered): should the +2-point bar of gates 1 and 2 be read
   on the two seeds pooled (3,000 questions) instead of at each seed separately? Cost of the recommended
   option: **0 GPU-hours**; it weakens no judge, no guard and no hard rule, and restores two lines of
   `CAMPAIGN.md` if undone. **It changes exactly one reading**: gate 2's size difference (28,000 → 100,000
   rows) is "not earned" per seed and "earned on multi-hop text" pooled (+2.0 pt [+0.5, +3.4] p .011). Gate 1's
   two differences and gate 2's rate difference read the same either way.
2. **The Z500 owner checkpoint** (written THIS wake, the law's `CAMPAIGN.md:78`): should the 500,000-row
   finetune run, and in which form? Two seeds cost ≈ **85 GPU-h** against ≈ 76 remaining of 185 — about 9 h
   over budget. The law's rule selects **option (ii)**, 500,000 rows with NO pretraining (the paper's recipe at
   the paper's size, testing PISCO Section 4.3's claim that pretraining stops mattering at 450k samples),
   because gate 1 put arm F 31.7 to 41.5 pt under S1. **Recommended: (ii) at ONE seed first, ≈ 42.5 GPU-h,
   inside the remaining budget and needing no budget decision**; the second seed only if seed 42 lands within
   10 pt of S1. Declining costs 0 and closes the campaign today with the reference written.
The law stands as written until the owner answers, and every gate is reported under both readings of the bar.

## What the next wake does
1. **Health-list the reference's floor read (job 206936)** when it lands ≈ 04:00: 2 / 2 parts rc=0,
   1,500 / 1,500 judged per part, `judge_unparseable` 0, 0 `exceeds`, six eval-code md5s equal 204778's. Then
   write its two numbers into Table 3 of `docs/textonly_reference.md` (the comparable read of `ft_D_s42` gave
   MRQA .2567 / HotpotQA .2400, job 204875) and `expmon verdict`.
2. **If a REQUEST has arrived, execute it first.** For the pass bar: apply the owner's words exactly, restate
   gate 2's size verdict under the chosen form in `CAMPAIGN.md` and `docs/textonly_reference.md`, delete the
   REQUEST. For Z500: launch exactly the form chosen (the committed launcher takes `--env START_ARM=F`;
   `--time 2-12:00:00`, `-p gpu --requeue`, `gpucap land a100 1` first) and chain its three-part read
   `--dependency afterok`.
3. **If neither question is answered, there is nothing left to launch or decide**: NEXT is `waiting-owner`
   once the floor read is health-listed. Do NOT start Z500, and do not re-open a closed arm.
4. **Close-out, only when the owner declines Z500 or its reading is in:** `expmon campaign report`, then
   `expmon campaign retro`, fill RETRO.md "Lessons", one `expmon gripe -c retro` line, then
   `expmon campaign standby`. Everything the close-out needs is already written except Z500's row.
