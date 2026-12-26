# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 16 · 2026-12-27 06:04 · model claude-opus-5 · reason: the wait `job:206990` ended, and it ended
COMPLETED · window to 2027-03-24

**This wake health-listed the campaign's last running job, wrote its number into the reference document, and
turned the "the reference leans less on parametric memory" claim from two point estimates into a paired test
on the same 1,500 questions (0 GPU-h, files already on disk). No gate changed. 0 of 2 submissions used. No
code was written or edited. Nothing of this campaign is running, nothing in the law is launchable without the
owner: NEXT is `waiting-owner`.**

## TL;DR — where this leaves the question (readable as an email)

**The science is unchanged and complete except for the one rung the owner has not funded. One pretraining
stage before the question finetune is what makes compression work on plain text at all (+31.7 to +41.5 points,
question by question, against the same finetune with no pretraining); which corpus that stage used does not
matter (all four readings inside ±2 points); tripling the question rows from 28,000 to 100,000 buys +0.9 to
+2.3 points, which clears the pass bar pooled over the two seeds (+2.0 points [+0.5, +3.4]) but not at both
seeds separately; and the learning rate does not matter (+0.5 to −1.0 points). The text-only reference the
owner asked for is written: arm S2 (page pretraining + the pinned 100,000-row finetune), out-of-domain text
71.7 / 71.7 % and multi-hop text 71.3 / 70.9 %, still 8.9 to 10.3 points behind the same decoder reading the
text uncompressed — four to five times the owner's 2-point good-enough bar, met by no rung. NEW this wake: the
reference's "wrong documents" floor is now measured on BOTH sets — out-of-domain text 12.6 %, multi-hop text
9.5 % — and, paired question by question against the page model it replaces, it is 13.1 and 14.5 points LOWER
(p .000 both). The reference answers far less often from what the decoder already knows, which makes its
71.7 / 71.3 more credible, not less. Spend 110.3 of 185 GPU-hours, nothing in flight; 26 of 30 cells. The SAME
TWO questions still wait on the owner: the shape of the pass bar (0 GPU-hours, it changes exactly one verdict)
and whether to spend about 43 GPU-hours on one seed of the 500,000-row rung.**

**Settled**
- **THE REFERENCE'S WRONG-DOCUMENT FLOOR IS MEASURED ON BOTH SETS, AND THE COMPARISON IS NOW PAIRED.**
  `expQ/textonly/ft_S2_s42/model` answering the same questions from **another question's documents**:
  out-of-domain text (MRQA) judge **.1260** (job 206936 part 1, `eval_seq_206936.out:1730`) and multi-hop text
  (HotpotQA, 10 paragraphs) judge **.0947** (job 206990, `eval_seq_206990.out:1715`), n 1,500 each.
  **Paired per question against the comparable read of the page model `ft_D_s42`** (job 204875, same sets,
  same argv, .2567 / .2400): **−13.1 pt** [−15.1, −10.9] on MRQA (48 won / 244 lost) and **−14.5 pt**
  [−16.6, −12.4] on HotpotQA (40 / 258), McNemar **p .000** both
  (`expQ/textonly/nodoc/floor_S2_minus_D_mrqa.txt`, `floor_S2_minus_D_hotpotqa.txt`; this replaces the
  unpaired "half as often" the verifier flagged `provisional`). Every source moves the same way: BioASQ
  25.2 vs 45.6, TextbookQA 32.4 vs 59.2, HotpotQA bridge 3.3 vs 15.0, comparison 34.0 vs 59.7. Health of
  206990: COMPLETED 0:0, 01:17:22 homer-016 = 1.29 GPU-h, `=== eval_seq set 1 rc=0` (`:1721`), 1,500 / 1,500
  rows judged, `judge_unparseable` **0** (`:1719`), 0 empty predictions, **0** of 1,500 answers above 1,200
  characters, mean answer 224.9 characters, 0 `exceeds` in the log, six eval-code md5s equal reference read
  204778's (`:1,2,6,7,8,9`). Written into `docs/textonly_reference.md` (Table 2 floor row, Table 3 floor
  field, the read-cost rule and the per-source floor paragraph).
- **GATE 3's REFERENCE IS WRITTEN** (`docs/textonly_reference.md`, Table 3): **arm S2** — page pretraining
  (`expQ/firstshot/D/model`) + the pinned 100,000-row question finetune at lr 1e-4, models
  `expQ/textonly/ft_S2_s42/model` and `ft_S2_s43/model`, **chunked MRQA .7173 / .7167, HotpotQA .7127 / .7093**,
  gap to the uncompressed decoder 8.9 / 9.0 pt and 9.9 / 10.3 pt (paired, all p .000), 8 tokens per slot /
  53.3 slots per question, 23.9 GPU-h for the pair, git `29dfced`, the seven code md5s listed. The law's rule
  ("highest MRQA + HotpotQA at both seeds") selects no rung literally — L leads at seed 42 (143.4 of 200
  summed) and S1 at seed 43 (142.7) — so the written tie-break is: **S2 is the only rung within 0.4 pt of the
  best at both seeds (143.0 / 142.6) and has the highest two-seed total (285.6 vs 284.8 S1, 284.7 L, 279.5
  Z28)**, and it starts from the checkpoint the page chain already owns. The three leaders are separated by
  less than the instrument resolves (±1.7 / ±2.1 pt), so this is a tie-break, not a measured win. Kept
  `provisional:` only because the 500,000-row rung could re-open the choice.
- **GATE 2's LEARNING-RATE DIFFERENCE — L (lr 2e-5) − S2 (lr 1e-4) — IS READ AT BOTH SEEDS AND CLOSED**, both
  100,000 rows = 781 steps = 1 epoch, same start `expQ/firstshot/D/model`, n 1,500 paired per set per seed:
  deciding chunked MRQA **+0.5 pt** [−1.4, +2.5] p .643 (118 / 110) at seed 42 and **−0.3 pt** [−2.3, +1.6]
  p .791 (111 / 116) at seed 43; HotpotQA at 10 paragraphs **−0.1 pt** [−2.2, +1.9] p .949 and **−1.0 pt**
  [−3.1, +1.1] p .388; MRQA one chunk −0.3 and +0.9 pt. **Verdict (`CAMPAIGN.md:56`): no difference registered
  at n 1,500; the page chain's 2e-5 stands.** It does NOT flip with the shape of the bar: pooled (n 3,000)
  chunked MRQA **+0.1 pt** [−1.3, +1.5], HotpotQA **−0.6 pt** [−2.0, +0.9]. Files
  `expQ/textonly/gate2/gate2_s42_L_pairings.txt`, `gate2_s43_L_pairings.txt`, `gate2_pooled_L_pairings.txt`;
  jobs 206866 + 206055 and 206867 + 206615.
- **The law's FOURTH prediction is marked WRONG at both seeds** (`CAMPAIGN.md:164`): it predicted "lr 1e-4
  beats 2e-5 at 100,000 rows"; measured +0.5 / −0.3 pt chunked MRQA and −0.1 / −1.0 pt HotpotQA.
- **ARM L IS TRAINED AND HEALTHY AT BOTH SEEDS** — seed 42 job 206616 (8.77 GPU-h, last loss .6223 below its
  first point .8212) and seed 43 job 206851 (8.64 GPU-h, 781 / 781 steps = 99,936 rows = 1 epoch at
  39.70 s/it, 0 NaN / 0 OOM / 0 traceback, config check 0 unexpected, last loss .6149 below its first .826);
  **its two reads are complete and healthy** — jobs 206866 and 206867, 3.18 GPU-h each, 3 / 3 parts rc=0,
  seed 42 chunked MRQA **.7227** / one chunk **.7267** / HotpotQA **.7113**, seed 43 **.7133** / **.7253** /
  **.6993**; 1,500 / 1,500 judged per part, `judge_unparseable` 0 six times, six md5s equal 204778's.
- **GATE 2's SIZE DIFFERENCE — S2 (100,000 rows) − Z28 (28,000) — IS READ AT BOTH SEEDS**: deciding chunked
  MRQA **+0.9 pt** [−1.1, +2.9] and **+1.3 pt** [−0.7, +3.3]; HotpotQA **+2.3 pt** [+0.2, +4.4] p .042 and
  **+1.7 pt** [−0.3, +3.7] p .134; one chunk +1.9 and −0.1 pt. **Under the law as written 100,000 rows are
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

**Open, and running** (nothing; **0 of 2 submissions used this wake**)
- **No job of this campaign is running or queued.** Every cell launched has ended with a verdict.
- **Not started and not startable by the wake:** Z500 (round 3) — behind the owner checkpoint.
  **Nothing else in this law is launchable.**

## Failures this wake
**None.** The one open ✗ of the previous wake (job 206936 TIMEOUT) was diagnosed, verdicted and its unfinished
half relaunched then; the relaunch (206990) ended COMPLETED 0:0 and is health-listed above. The wall rule the
previous wake derived — size a wrong-document read from **this model's own `time_decode_mean_s`**, ≈ 2.8 s per
question per set, never from another model's elapsed — **held**: the 2:05:00 wall it produced finished in
1:17:22 with 48 minutes to spare. That confirmation is recorded in the matching `known_issues.md` row.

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
| 206936 | floor read of gate 3's reference (2 parts) | ended TIMEOUT 0:0, `closed` | 1:20:04 | 1 / 2 parts | 1.33 GPU-h; part 1 kept, MRQA floor **.1260** |
| 206990 | floor read of gate 3's reference, part 2 only | ended **COMPLETED 0:0**, `best` | 1:17:22 | 1 / 1 part | 1.29 GPU-h; HotpotQA floor **.0947** |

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
| S2 page pretraining, s42 + s43 | trained and READ at both seeds; **its wrong-document floor is now measured on BOTH sets and paired** (12.6 % and 9.5 %, −13.1 / −14.5 pt against the page model) | **closed — it IS gate 3's reference**; nothing outstanding |
| Z28 28,000 rows, s42 + s43 | trained and READ at both seeds | **closed**: not recommended over 28,000 under the law as written, recommended under a pooled bar |
| L lr 2e-5, s42 + s43 | trained and READ at both seeds | **closed**: no difference registered at n 1,500 per seed or pooled; the page chain's 2e-5 stands |
| Z500 whole set, 453,023 rows | not started (round 3) | **OWNER CHECKPOINT OPEN** (BLOCKED.md section 2). The law's rule at `CAMPAIGN.md:78` selects option (ii) — 500,000 rows with NO pretraining — because gate 1 put arm F 31.7 to 41.5 pt under S1. Recommended form: **(ii) at ONE seed first, 42.5 GPU-h, inside the remaining 74.7 h**; second seed only if seed 42 lands within 10 pt of S1. The committed launcher already supports it with no code change (`--env START_ARM=F … ft_to.sbatch Z500 42`) |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **no ✗ line for this campaign.** Every cell it launched has ended with a verdict (24 `best`,
  1 `closed`, plus 206990 `best` this wake).
- Job 206990 passes the full read health list: `=== eval_seq set 1 rc=0`, 1,500 / 1,500 rows judged,
  `judge_unparseable` **0**, 0 `exceeds` in the log, 0 empty predictions, 0 of 1,500 answers above 1,200
  characters, mean answer 224.9 characters, six eval-code md5s equal reference read 204778's.
- The paired floor test is CPU-only, stdlib `python3`, on files already on disk (hard rule 9 allows it):
  `scripts/paired_judge.py` reports `n: A 1500, B 1500, paired 1500` on both sets, so no question was dropped.
- Spend **110.3 of 185 GPU-h**, all on finished cells, **nothing in flight**. **Cells 26 of 30.** Z500 at two
  seeds is ≈ 85 GPU-h against 74.7 remaining, which is why the owner checkpoint carries the budget as well as
  the start, and why the recommendation is one seed (42.5 h) first.
- **Submissions 0 of 2 used.** Nothing in the law is launchable without the owner.
- **No code was written or edited this wake**, so nothing is owed `--after-commit` and no code review is due.
  Files written: `docs/textonly_reference.md` (Table 2 floor row, Table 3 floor field, the read-cost rule, the
  per-source floor paragraph, the spend/cells line, the read-health paragraph),
  `expQ/textonly/nodoc/floor_S2_minus_D_mrqa.txt` and `floor_S2_minus_D_hotpotqa.txt` (new, the paired floor
  tests), `campaign_textonly/known_issues.md` (the wall-sizing row confirmed), this file.
- **`expmon display --exp textonly` refreshed** (26 rows). It still writes "0 results + 26 runs — no results
  table"; that is the open expmon defect a95163a1 (already +1'd), so the deliverable table lives in
  `docs/textonly_reference.md` by hand.
- **The "PROMISING, then ONE repeat" rule (`CAMPAIGN.md:72-77`) was re-checked and does NOT apply to any arm.**
- **One self-inflicted slip, repaired:** `expmon note --did/--saw/--next` refused this wake's ledger entry with
  only a usage block and no word count, so the wake probed the cap with a three-word throw-away note — which
  `known_issues.md:95` warns against — and it landed in the repo-tracked `EXPERIMENTS.md`. The junk entry was
  removed by hand and the real note written with `--long`. Two +1s filed: `fd7506a8` (the refusal path of the
  three-field form prints no word count, while the other forms do) and `c7823b08` (`expmon note` has no
  `--undo-last`, so a wake must hand-edit the ledger).

**Verifier findings of wake 15 (0 unsupported, 3 provisional) and what this wake did.** (1) *The floor
comparison was "two point estimates with no paired test"* — **fixed this wake**: it is now a paired test on the
same 1,500 questions per set, −13.1 pt [−15.1, −10.9] and −14.5 pt [−16.6, −12.4], p .000 both, and the Settled
bullet quotes it. It is still a comparison of two models that differ in more than one thing (start, finetune
set, rows), so it is stated as a property of the reference against the page model it replaces, never as a cause.
(2) *Gate 3's reference* — every number re-verified by the verifier itself; it stays `provisional:` only
because the 500,000-row rung could re-open the choice. (3) *The `ft_Tfull` comparison* — stays `provisional:`
on purpose; `ft_Tfull` is a waypoint, not an arm of this campaign.

## Blockers / needs the owner
**TWO questions, both in `campaign_textonly/BLOCKED.md`, both unchanged and unanswered. They are now the ONLY
thing between this campaign and its close-out.**
1. **The shape of the pass bar** (written wake 8): should the +2-point bar of gates 1 and 2 be read on the two
   seeds pooled (3,000 questions) instead of at each seed separately? Cost of the recommended option:
   **0 GPU-hours**; it restores two lines of `CAMPAIGN.md` if undone. **It changes exactly one reading**:
   28,000 → 100,000 rows is "not earned" per seed and "earned on multi-hop text" pooled (+2.0 pt [+0.5, +3.4]
   p .011). Gate 1's two differences and gate 2's rate difference read the same either way. It did not come
   back under the owner's standing rule, which is correct: changing the shape of a pass bar is a direction
   decision, so the wake does not take it itself.
2. **The Z500 owner checkpoint** (written wake 14, the law's `CAMPAIGN.md:78`): should the 500,000-row
   finetune run, and in which form? Two seeds cost ≈ **85 GPU-h** against 74.7 remaining of 185.
   **Recommended: option (ii), 500,000 rows with NO pretraining, at ONE seed first, ≈ 42.5 GPU-h**, inside the
   remaining budget and needing no budget decision; the second seed only if seed 42 lands within 10 pt of S1.
   Declining costs 0 and closes the campaign with the reference written.
The law stands as written until the owner answers, and every gate is reported under both readings of the bar.

## What the next wake does
1. **If a REQUEST has arrived, execute it first.** For the pass bar: apply the owner's words exactly, restate
   gate 2's size verdict under the chosen form in `CAMPAIGN.md` and `docs/textonly_reference.md`, delete the
   REQUEST. For Z500: launch exactly the form chosen (`--env START_ARM=F`, `--time 2-12:00:00`, `-p gpu
   --requeue`, `gpucap land a100 1` first) and chain its three-part read `--dependency afterok`.
2. **If neither question is answered, there is nothing to launch or decide.** Do NOT start Z500, do not
   re-open a closed arm, and leave NEXT at `waiting-owner`.
3. **Close-out, only when the owner declines Z500 or its reading is in:** `expmon campaign report`, then
   `expmon campaign retro`, fill RETRO.md "Lessons", one `expmon gripe -c retro` line, then
   `expmon campaign standby`. Everything the close-out needs is already written except Z500's row.
