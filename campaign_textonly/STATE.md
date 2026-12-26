# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 13 · 2026-12-26 18:30 · model claude-opus-5 · reason: the wait `job:206616,206850` ended ·
window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**This wake read GATE 2's SIZE difference at its second seed** (so it is now read at both seeds),
health-listed the two finished jobs, gave arm F its missing paired comparison against the uncompressed
decoder (the verifier's one downgrade of wake 12), and launched arm L's two reads — the last two cells of
round 2 (2 of 2 submissions used).

## TL;DR — where this leaves the question (readable as an email)

**Gate 1 stays closed at both seeds: one pretraining stage is what makes compression work on plain text at
all (+31.7 to +41.5 points, question by question, against the same finetune with no pretraining), and WHICH
corpus it used does not matter (all four readings inside ±2 points). Gate 2's first half — how many question
rows the finetune needs — is now read at both seeds, and it is the first number of this campaign whose answer
flips with the SHAPE of the pass bar. Going from 28,000 to 100,000 rows buys +0.9 and +1.3 points on the
out-of-domain set and +2.3 and +1.7 points on the multi-hop set (first seed / second seed): all four positive,
but the law's bar — at least +2 points with the interval above zero at BOTH seeds — is met at one seed only,
so under the law as written 100,000 rows are NOT recommended over 28,000. Pooling the two seeds into one
3,000-question test (exactly the question waiting with the owner, 0 GPU-hours) gives +2.0 points [+0.5, +3.4]
p .011 on multi-hop text, which DOES clear it. The last open comparison is the learning rate: the 2e-5 rung is
trained and healthy at the first seed, still training at the second, and both reads are launched and will
land by about 03:00. Every rung with a pretraining stage remains 7.7 to 12.2 points below the uncompressed
decoder over seventeen paired readings — four to six times the owner's 2-point "good enough" bar — and the
rung with no pretraining is 40.7 to 51.9 points below it (now measured paired, not by subtracting averages).
Spend 92.7 of 185 GPU-hours finished, 15.3 more booked; 24 of 30 cells. One question waits on the owner (the
shape of the pass bar); it now changes one reading, gate 2's size answer.**

**Settled**
- **GATE 2's FIRST DECIDING DIFFERENCE — S2 (100,000 rows) − Z28 (28,000 rows) — IS READ AT BOTH SEEDS**,
  same start `expQ/firstshot/D/model`, same recipe, seed held, n 1,500 paired per set per seed: deciding
  chunked MRQA **+0.9 pt** [−1.1, +2.9] p .434 (124 / 111) at seed 42 and **+1.3 pt** [−0.7, +3.3] p .238
  (126 / 107) at seed 43; HotpotQA at 10 paragraphs **+2.3 pt** [+0.2, +4.4] p .042 (149 / 115) and
  **+1.7 pt** [−0.3, +3.7] p .134 (141 / 116); MRQA one chunk +1.9 pt and −0.1 pt.
  **Verdict under the law as written (`CAMPAIGN.md:56`): 100,000 rows are NOT recommended over 28,000** — the
  bar needs ≥ +2 pt with the CI above 0 on one set at BOTH seeds and only seed 42's HotpotQA delivers it. The
  law's other clause fails too: 28,000 cannot be called "the recommended size" because its step up is not
  inside ±2 pt on both sets at both seeds (seed 42 HotpotQA +2.3). So no size is recommended by that clause
  until Z500 is read; 100,000 is the smallest size not excluded. Files
  `expQ/textonly/gate2/gate2_s42_Z28_pairings.txt` and `gate2_s43_Z28_pairings.txt`; jobs 206055 + 206768 and
  206615 + 206850.
- **Reported, deciding nothing under the law as written: the same difference POOLED over the two seeds**
  (n 3,000 question-seed pairs, every `query_id` suffixed `#s42` / `#s43`, file
  `gate2_pooled_Z28_pairings.txt`): HotpotQA **+2.0 pt** [+0.5, +3.4] p .011 (290 / 231), chunked MRQA
  **+1.1 pt** [−0.3, +2.5] p .152, one-chunk MRQA +0.9 pt. The pooled files were built by concatenating the
  four recorded result files; each arm's pooled mean equals the average of its two per-seed means to four
  decimals (checked: S2 chunked .7170, Z28 chunked .7063). **This is the first gate whose answer flips with
  the shape of the bar**, which is the open owner question.
- **The law's THIRD prediction is now marked WRONG ON MRQA AT BOTH SEEDS** (`CAMPAIGN.md:164`): it predicted
  100,000 rows beat 28,000 "by more than +2 to +5 pt on MRQA"; measured +0.9 and +1.3 pt, both inside the
  ±2 pt band.
- **ARM L SEED 42 (lr 2e-5) IS TRAINED AND HEALTHY** — job 206616, COMPLETED 0:0 08:46:19 homer-006 =
  8.77 GPU-h, 781 / 781 steps = 99,936 rows = 1 epoch at 40.29 s/it; 0 NaN / 0 OOM / 0 traceback, config check
  **4 difference(s), 0 unexpected** (`ft_to_206616.out:21`; lr 1e-4 → 2e-5, the two dtype overrides and the
  `firstshot/D` start, all allow-listed), last logged loss **.6223** below its own first point **.8212**,
  train_loss .6483, model written to `expQ/textonly/ft_L_s42/model`.
- **ARM Z28 SEED 43's READ IS COMPLETE AND HEALTHY** — job 206850, COMPLETED 0:0 03:18:10 homer-012 =
  3.30 GPU-h, 3 / 3 parts rc=0: chunked MRQA **.7040** (deciding), one-chunk MRQA **.7180**, HotpotQA
  **.6927**. 1,500 / 1,500 rows judged per part, `judge_unparseable` 0 (`eval_seq_206850.out:1738,3477,5197`),
  0 `exceeds` in the log, 0 empty predictions, 2 of 4,500 answers above 1,200 characters, mean answer 180.5 /
  181.3 / 171.7 characters. Six eval-code md5s equal reference read 204778's.
- **GATE 1 IS CLOSED IN FULL, BOTH SEEDS** (wakes 10 and 12, unchanged). **S1 − F** (text pretraining),
  n 1,500 paired per set per seed: chunked MRQA **+33.5 pt** [+30.7, +36.4] (577 / 74) and **+31.7 pt**
  [+28.9, +34.3] (542 / 67); HotpotQA **+41.5 pt** [+38.7, +44.4] (687 / 64) and **+40.7 pt** [+37.7, +43.8]
  (680 / 70), all p .000 → PASS on both sets at both seeds. **S2 − S1** (page pretraining in place of text
  pretraining): chunked MRQA **+0.4 pt** [−1.3, +2.1] and **+0.9 pt** [−0.7, +2.7]; HotpotQA **+0.5 pt**
  [−1.3, +2.2] and **−1.0 pt** [−2.7, +0.7] → all four inside ±2 pt, read as "no difference registered at
  n 1,500", never "equal". Files `gate1_s4{2,3}_S1_pairings.txt`, `gate1_s4{2,3}_S2_pairings.txt`.
- **THE GAP TO THE UNCOMPRESSED DECODER, paired per question, n 1,500 per reading, all p .000** — now
  **seventeen** readings of the rungs that HAVE a pretraining stage, **every one between +7.7 and +12.2 pt,
  every interval above zero** (`gate1_s4{2,3}_gap_to_uncompressed.txt`, `gate2_s42_Z28_pairings.txt`,
  `gate2_s43_Z28_pairings.txt`). The three added this wake are Z28 seed 43: chunked MRQA **+10.3 pt**
  [+8.1, +12.5], one chunk **+8.9 pt**, HotpotQA **+11.9 pt** [+9.6, +14.5].
  **No rung meets the owner's 2-pt good-enough bar at either seed**; the smallest gap on record is 7.7 pt.
- **ARM F AGAINST THE UNCOMPRESSED DECODER IS NOW A PAIRED FILE** (the verifier's one downgrade of wake 12,
  fixed): `expQ/textonly/gate1/gate1_armF_gap_to_uncompressed.txt`, six readings of n 1,500 each, all p .000 —
  chunked MRQA **+42.9 pt** [+40.2, +45.7] (seed 42) and **+41.6 pt** [+38.9, +44.4] (seed 43), one-chunk MRQA
  **+43.0** and **+40.7**, HotpotQA **+51.9** [+49.1, +54.8] and **+49.9** [+47.1, +52.8]. The paired range is
  **40.7 to 51.9 pt**, so wake 12's point-estimate arithmetic (41.6 to 51.9) was right in size and is now
  measured the way the owner's bar requires.
- **ARM F's collapse replicates at both seeds** — chunked MRQA .3780 / .3907, one-chunk .3767 / .4000,
  HotpotQA .2927 / .3127 (jobs 205741, 206225); both seeds sit 31.7 to 41.5 pt below S1.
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

**Open, and running** (3 cells; **2 of 2 submissions used this wake**)
- **Arm L seed 43 (lr 2e-5) — job 206851**, RUNNING on homer-006 since 14:52, 3:35 elapsed at 18:27 inside its
  `--time 11:00:00`; config check printed **5 difference(s), 0 unexpected** at start. Ends ≈ 23:40.
- **Arm L seed 42's three-part read — job 206866**, launched this wake, RUNNING on homer-012, `-p gpu-be
  -x homer-[005-009] --requeue --time 4:20:00`, `--env MNT=512 --env PX=1003520`. Argv for argv the line of
  every read of this campaign (job 204778's), only the model dir changed. Lands ≈ 21:45.
- **Arm L seed 43's three-part read — job 206867**, launched this wake with `--dependency afterok:206851`, so
  it cannot run on a training that did not finish clean. Lands ≈ 03:00.
- **Not started:** Z500 (round 3, behind the owner checkpoint). Nothing else in the law is launchable.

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
| 206616 | arm L seed 42, full cell (lr 2e-5) | ended COMPLETED 0:0, `best` | 8:46:19 | 781 / 781 steps | 8.77 GPU-h; last loss .6223 |
| 206850 | read of arm Z28 seed 43 (3 parts) | ended COMPLETED 0:0, `best` | 3:18:10 | 3 / 3 parts | 3.30 GPU-h; .7040 / .7180 / .6927 |
| 206851 | arm L seed 43, full cell (lr 2e-5) | RUNNING homer-006 | 3:35 | ≈ 320 / 781 steps | ends ≈ 23:40 |
| 206866 | read of arm L seed 42 (3 parts) | submitted this wake, RUNNING | 0:04 | 0 / 3 parts | `-p gpu-be --time 4:20:00`; lands ≈ 21:45 |
| 206867 | read of arm L seed 43 (3 parts) | submitted this wake, PENDING | — | 0 / 3 parts | `--dependency afterok:206851`; lands ≈ 03:00 |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 + s43 | trained and READ at both seeds; now also paired against the uncompressed decoder | nothing — closed |
| S1 text pretraining, s42 + s43 | trained and READ at both seeds: .7133 / .7180 / .7080 and .7073 / .7293 / .7193 | candidate for gate 3's reference |
| S2 page pretraining, s42 + s43 | trained and READ at both seeds: .7173 / .7300 / .7127 and .7167 / .7167 / .7093 | candidate for gate 3's reference |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds: .7087 / .7107 / .6900 and .7040 / .7180 / .6927 | **closed**: gate 2's size difference read at both seeds (+0.9 / +2.3 and +1.3 / +1.7 pt) — not recommended over 28,000 under the law as written, recommended under a pooled bar |
| L lr 2e-5, s42 | trained and healthy (206616); read 206866 running | pair L − S2 at seed 42 when it lands ≈ 21:45 |
| L s43 | training (206851), ends ≈ 23:40; read 206867 chained | pair L − S2 at seed 43 ≈ 03:00 — that CLOSES gate 2's rate difference and all of round 2 |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h. Gate 1 put arm F **31.7 to 41.5 pt** under S1, nowhere near ±2 pt, so the law's rule at `CAMPAIGN.md:78` selects **option (ii)** — 500,000 rows with NO pretraining, the paper's recipe at the paper's size. The checkpoint is written next wake, once arm L's two reads complete gate 2's table; it must carry the budget, since Z500 at two seeds is ≈ 97 GPU-h on top of ≈ 108 |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign**. Both finished jobs COMPLETED 0:0 and both passed their
  health list (above): 1 training (781 / 781 steps, 0 NaN / 0 OOM / 0 traceback, config check 0 unexpected,
  last loss below its own first point) and 1 read (3 / 3 parts rc=0, 1,500 / 1,500 judged per part,
  `judge_unparseable` 0, 0 `exceeds`, 0 empty, six eval-code md5s equal reference read 204778's).
- Spend **92.7 of 185 GPU-h** on finished cells (80.6 + 8.77 + 3.30); **15.3 more booked** in flight (206851
  8.7 of which ≈ 3.6 spent, 206866 3.3, 206867 3.3). **Cells 24 of 30.** Round 2 therefore finishes at
  ≈ **108 of 185 GPU-h and 24 of 30 cells**, as forecast at wake 12. Z500 at two seeds is ≈ 97 GPU-h, i.e.
  ≈ 205 total — past the budget, which is why the owner checkpoint must carry the budget as well as the start.
- **Submissions 2 of 2 used**: 206866 (arm L seed 42's read, its model on disk since 17:35) and 206867 (arm L
  seed 43's read, chained `afterok:206851` so the two remaining reads need no further launch wake).
- No code was written or edited this wake (only `campaign_textonly/CAMPAIGN.md` markings,
  `docs/textonly_reference.md`, this file, three pairing files and one pooled-file folder under
  `expQ/textonly/`), so nothing is owed `--after-commit` and the code review is empty.
- Deliverable `docs/textonly_reference.md`: **rewritten whole** this wake with gate 2's size difference at
  both seeds and pooled, Z28 seed 43's three gap readings, arm F's six paired gap readings and arm L seed
  42's health row. `expmon display --exp textonly` refreshed (24 rows).

**Verifier findings of wake 12 (0 unsupported, 3 provisional) and what this wake did.** (1) *Gate 2's first
difference, provisional because it had one seed* — now read at both seeds and no longer provisional; the
verdict is written under both readings of the bar. (2) *Arm F's "41.6 to 51.9 pt behind the uncompressed
decoder", downgraded because it was arithmetic on point estimates with no paired file* — **fixed**: the six
paired readings are in `gate1_armF_gap_to_uncompressed.txt` and give 40.7 to 51.9 pt, every interval above
zero. (3) *The `ft_Tfull` comparison* — stays `provisional:` on purpose, as the verifier asked: `ft_Tfull` is
not an arm of this campaign.

## Blockers / needs the owner
**ONE question, in BLOCKED.md (written wake 8, unanswered): should the +2-point pass bar of gates 1 and 2 be
read on the two seeds pooled (3,000 questions) instead of at each seed separately?** Cost of the recommended
option: **0 GPU-hours**; it weakens no judge, no guard and no hard rule, and restores two lines of
`CAMPAIGN.md` if undone. **It now changes one reading**: gate 2's size difference (28,000 → 100,000 rows) is
"not earned" per seed and "earned on multi-hop text" pooled (+2.0 pt [+0.5, +3.4] p .011). Gate 1's two
differences read the same either way. The law stands as written until the owner answers, and every gate is
reported under both readings.

## What the next wake does
1. **Health-list arm L seed 42's read (job 206866)** when it lands ≈ 21:45: 3 / 3 parts rc=0, 1,500 / 1,500
   judged per part, `judge_unparseable` 0, 0 `exceeds`, six eval-code md5s equal 204778's.
2. **Health-list arm L seed 43 (job 206851)** when it ends ≈ 23:40 (781 / 781 steps = 99,936 rows = 1 epoch,
   0 NaN / 0 OOM / 0 traceback, config check 0 unexpected, last loss below its own first point) and then its
   read (job 206867) ≈ 03:00. No launch is needed for either — the read is already chained.
3. **Pair gate 2's SECOND deciding difference, L (lr 2e-5) − S2 (lr 1e-4), at both seeds** (CPU, 0 GPU-h),
   into `expQ/textonly/gate2/gate2_s4{2,3}_L_pairings.txt`, with the pooled reading beside it and each rung's
   gap to the uncompressed decoder. **That closes gate 2 and all of round 2.**
4. **Write gate 3's reference** into `docs/textonly_reference.md` — the healthy rung with the highest chunked
   MRQA + HotpotQA at both seeds among S1, S2, Z28 and L (today S2 leads on 143.0 / 142.6 against S1's
   142.1 / 142.6, inside the instrument's resolution, so arm L's two reads may decide it).
5. **Write the Z500 owner checkpoint** (BLOCKED.md) with gate 1's table, gate 2's complete table, option (i)
   vs option (ii) — the law's rule selects **(ii)**, 500,000 rows with no pretraining — and the budget, which
   90 GPU-h overruns.
6. If the owner has answered the bar question, apply his words exactly and re-read gate 2's size difference
   under the chosen form; if not, keep both readings in every table.
