# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 32 · 2027-01-02 14:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the second deciding read came back, so gate 2's pooled number for four passes exists

Woken by the condition the last wake wrote (`wake-when job:212647 max 3h`); no alert, no failure, no owner file.
**1 submission** (cap 1), **≈ 1.8 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job
killed, no owner file touched, the law untouched this wake.

Done this wake: read 212647 (the 5,000 document questions on arm B's seed-43 finetune) ended COMPLETED 0:0, was
health-listed from its own files and verdicted `best`; it was paired at 0 GPU-h against both comparators; **the two
seeds were pooled into the 10,000 question-seed pairs the owner's bar is written on**; the deliverable
`docs/passes_results.md` was rewritten with gate 2's answer tables and the page `display_passes.html` refreshed;
and the wake's single submission went to **the first guard read** (six house sets, seed 42, job 212747).
Artifacts written: `gate2_s43_B_read_health_212647.txt`, `gate2_s43_B_minus_D_5000.txt`,
`gate2_s43_B_minus_A_5000.txt`, `gate2_s43_null_BvsB.txt`, `gate2_s43_B_splits.txt`,
`gate2_s43_B_gap_to_uncompressed.txt`, `gate2_s43_B_slots_per_page.txt`, `pool_B_docs5000.json`,
`gate2_pooled_B_minus_D_10000.txt`, `gate2_pooled_B_minus_A_10000.txt`, `gate2_pooled_B_splits.txt`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **FOUR PASSES OF PAGE PRETRAINING BEAT THE ONE-PASS PRODUCTION RECIPE BY +2.89 pt ON DOCUMENT ANSWERS**, pooled
  over the two finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.695 against
  .667**, [+2.13, +3.65], 895 won / 606 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_B_minus_D_10000.txt`,
  jobs 212623 / 212647 against 206673 / 206773). Both seeds positive: **+3.04** (seed 42) and **+2.74** (seed 43).
  The owner's bar is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until 2026-12-28. **The guards are not read yet**, so gate 2 is not closed.
- **BUT THE THIRD AND FOURTH PASS ADD ONLY +0.81 pt OVER THE SECOND — UNDER THE BAR THE CAMPAIGN DECIDES ON.**
  Four passes minus TWO passes at the same finetune seed, pooled: **.695 against .687**, **+0.81 pt**
  [+0.10, +1.52], 700 won / 619 lost, McNemar p 0.028 (`gate2_pooled_B_minus_A_10000.txt`). Both seeds positive
  (**+0.40** and **+1.22**) but the pooled figure is below +1.0, so by this campaign's own rule the extra two
  passes do **not** pass. Most of what more page pretraining buys on documents is already bought by pass 2
  (+2.08 pt of the +2.89).
- **SEED 43'S DECIDING READ IS HEALTHY AND PAIRS WITH ITS CONTROLS** (job 212647, COMPLETED 0:0 in 01:25:40 on
  homer-010 = **1.43 GPU-h**; `gate2_s43_B_read_health_212647.txt`): 5,000 of 5,000 rows judged, `unparseable` 0,
  **0 `exceeds`** and 0 traceback in 5,599 log lines, rc=0, longest answer 1,788 characters against a 512-token cap
  (3 of 5,000 over 1,000 characters = 0.06%, bar 5%), the six eval-code md5s printed by the job equal control read
  206773's line for line, `FACTORS` identical but for `ckpt`, `git status` empty on all six files. Judge accuracy
  **.6958** (infographics .5321, scanned pages .7815, slides .7738). Null self-pair **+0.000 pt** on every line.
- **THE OLD AND THE NEW QUESTIONS BOTH MOVE, AND THEY MOVE DIFFERENTLY** (`gate2_pooled_B_splits.txt`, the owner's
  2026-12-28 rule). Against ONE pass: older questions (n 3,730) **+4.08 pt** [+2.76, +5.39], new questions
  (n 6,270) **+2.19 pt** [+1.26, +3.11], held-out documents (n 730) **+6.58 pt** [+3.46, +9.70]. Against TWO
  passes: older **+0.59 pt** [−0.63, +1.81], new **+0.94 pt** [+0.07, +1.82], held-out **+2.88 pt** [−0.02, +5.78].
- **COMPRESSION IS HELD CONSTANT AT BOTH SEEDS**: 2,141,991 slots over 20,000 pages = **107.10 slots per page** at
  8 tokens per slot, the same decimal in all six deciding files (`gate2_s43_B_slots_per_page.txt`,
  `gate2_s42_B_slots_per_page.txt`). None of the gain is bought with slots.
- **THE GAP TO THE UNCOMPRESSED DECODER IS 12.1 pt at seed 43** (uncompressed .817 against .696, n 5,000,
  [+11.0, +13.2]; `gate2_s43_B_gap_to_uncompressed.txt`), 12.2 pt at seed 42, against 12.6 pt for two passes and
  15.2 pt for one. The owner's "good enough" bar is within 2 pt of the uncompressed decoder: still far outside.
- **TWO PASSES BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt pooled** (10,000 pairs, .687 against .667, [+1.37, +2.83],
  844 / 636, p < 0.001; `gate2_pooled_A_minus_D_10000.txt`, jobs 208587 / 208588 against 206673 / 206773), seeds
  **+2.64** and **+1.52**. Gate 2 passed for arm A, guards included.
- **BOTH OF ARM B'S FINETUNES ARE TRAINED AND PASS EVERY LINE OF THE LAW'S HEALTH LIST.** Seed 42 (job 211864,
  **11.27 GPU-h**) and seed 43 (job 211963, **11.08 GPU-h**). Each: **437 of 437 optimizer steps = 27,968 rows =
  final epoch exactly 1.0**, in-job config check **`3 difference(s), 0 unexpected -> OK`**, 0 NaN / inf / traceback
  / out-of-memory / CUDA error, 43 logged gradient norms with none zero. Both logs name the start model they
  loaded, `expQ/passes/B/model`. Health only, deciding nothing: `train_loss` 0.3624 / 0.3659 against arm A's twins
  0.3814 / 0.3779.
- **A THIRD AND A FOURTH PASS STILL ADD TO THE PAGE REBUILD: +2.8 pt over two passes** (job 211464, **2.16 GPU-h**;
  `gate1_gold_B_minus_A.txt`): share of the reference page's words rebuilt from the slots alone, 360 gold document
  pages, paired page by page, **.822 against .794** [+1.0, +4.6], 188 better / 98 worse, sign p 1.1e-07; against
  one pass **+7.3 pt** [+5.6, +9.2]. Null self-pair +0.000.
- **AND THE SAME TWO EXTRA PASSES ANSWERED NO MORE OF THE PAGE BEFORE THE FINETUNE: +0.0 pt** (job 211629,
  **1.82 GPU-h**; `gate1ii_nofinetune_B.txt`): the four-pass stage-2 model with no finetune at all scores **.6327
  against arm A's .6327** on the 1,500 document questions, 115 won / 115 lost, p 1.000, [−1.9, +1.9]; against one
  pass +2.9 pt [+0.7, +5.0] — the same +2.9 pt two passes already had.
- **SO MORE OF THE PAGE GOES INTO THE SLOTS THAN COMES OUT AS ANSWERS.** The two extra passes add +2.8 pt of page
  words rebuilt and +4.5 pt of numbers kept in order, but +0.0 pt of answers before the finetune and +0.81 pt after
  it. Rebuilding more of a page is not the same as answering more about it. (No test compares those readings — they
  are different model pairs; the project's one precedent runs the other way, campaign `firstshot` led by +2.3 pt
  before its finetune and ended at −0.9 / 0.0 pt after it, job 204653, `EXPERIMENTS.md:2572`.)
- **GATE 1 IS COMPLETE FOR ARM B AND IT RELEASED THE FINETUNES**: the law stops the arm only when **both** gate-1
  readings are inside ±1.2 pt; reading (i) is +2.8 pt against arm A and +7.3 against the control, so the stop
  cannot fire. The degradation guard (page recall ≤ −3 pt, CI wholly below 0) is not close.
- **NUMBERS AND NAMES STAY BOUND AND KEEP IMPROVING** (360 pages, reported, deciding nothing;
  `gate1_binding_B_vs_A_vs_D.txt`): numbers with both neighbours in order (n 330) 44.9 → 52.8 → **57.3%**, so four
  minus two passes **+4.5 pt** [+2.4, +6.7] and four minus one **+12.4 pt**. Shuffle floors 7.9 / 10.3%.
- **ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON**, four minus two passes is **+0.4 pt** with the interval
  straddling 0 ([−2.7, +3.1]) while the paired per-page sign test is positive (70 better / 29 worse, p 4.6e-05);
  four minus one pass **+13.1 pt** [+8.4, +17.8]. Reported, decides nothing.
- **FOUR PASSES EXIST AND THE TRAINING WAS HEALTHY ON EVERY LINE** (job 208752, **64.05 GPU-h**, one segment,
  restart 0): 4,978 / 4,978 steps = **318,578 rows = overall pass 4 of 4**, final epoch exactly 2.0, 0 NaN / inf in
  527 logged loss points, 0 traceback / OOM / CUDA error in 7,105 lines, config check 2 differences / 0 unexpected
  (both allowed), the control's task mix on all four data workers.
- **GATE 2'S GUARDS FOR TWO PASSES: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600).
  Pooled: photographs +0.000 pt, single-passage text +1.2, HotpotQA at 10 paragraphs +2.9, house documents +3.4,
  held-out documents +3.7, charts +2.2. **Arm B's own guards are the two remaining cells.**
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back each
  control model's stored 1,500-question file with 0 won / 0 lost at both seeds; known positive uncompressed minus
  control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by +0.4 pt [−0.6, +1.3].
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **EVERY ARM-B FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training: the seven training-code md5s of job 208752
  equal arm A's 206620. Page rebuild: the ten recall md5s of 211464 equal 208321's. No-finetune read: the six
  eval-code md5s of 211629 equal 208640's and 201221's. Finetunes: 211864 and 211963 equal arm A's 208419 / 208456.
  Deciding reads: 212623's six equal 206673's, **212647's six equal 206773's**. Guard read: the eight eval-code
  md5s re-measured this wake on the working tree (`a0a2a212 · 900ddc3e · b46cb720 · ef3c2b35 · 02bc8748 ·
  2a1cc007 · 5a8bb256 · b1b5135d`) equal arm A's 208589 and the preflight file, `git status --porcelain` empty on
  all eight. **No control re-read is owed.**
- **provisional: as a RECIPE, "run stage 2 for more than one pass" still needs ONE repeat.** The finetune is
  replicated (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run
  (seed 43): the two-pass run 206620 and the four-pass continuation 208752 against the one-pass run campaign
  `firstshot` left on disk. Price of the missing repeat: **≈ 64 GPU-h for a second-seed stage-2 run plus ≈ 22 for
  its two finetunes**. Nobody has run it; this campaign cannot fund it.
- **THE SIBLING CAMPAIGNS WERE TOLD ARM A'S RESULT**: news items `na03600` and `nc4767d`, posted 2026-12-31 by
  `pisco:passes`, on disk at `campaign_passes/ticks/2026-12-31_0225.log` lines 37 and 39. All 19 siblings are off.

**Open, and running**

| what | job | started | node | state | expected |
|---|---|---|---|---|---|
| **gate 2, guard read 1 of 2: the six house sets on the seed-42 finetune of the four-pass model** | **212747** | 2027-01-02 14:58 | homer-016 | RUNNING | ≈ 1 h 46 min = **1.8 GPU-h**, ends ≈ 16:45 |

- **Read 212747 was launched argument for argument and variable for variable as the files it will be paired with.**
  Launcher `scripts/longdoc/eval_seq.sbatch` unedited, model `expQ/passes/ft_B_s42/model`, the control's set order
  (house documents 1,500 · photographs 1,500 · held-out documents 365 · held-out charts 500 · `CML=4096`
  single-passage text MRQA 1,500 · `TOPK=10` HotpotQA at 10 paragraphs 1,500), `--env MNT=512 --env PX=1003520`,
  `-p gpu-be --exclude=homer-[005-009],homer-[011-014],homer-017,homer-019`, `--time 2:15:00`. The `--time` is
  measured, not guessed: control read 199747 ran 1:47:26 and arm A's twins 1:45:25 (208589) and 1:46:28 (208600);
  1:47:26 × 1.25 = 2:14. The dry run printed `partition=gpu-be constraint=- exclude=homer-[005-009],
  homer-[011-014],homer-017,homer-019 time=2:15:00 gres=gpu:1 cpus=4 mem=16G`, and the submitted `sbatch` line is
  arm A's 208589 line with only the model path changed. It pairs against the six files of
  `expQ/firstshot/ft_D_s42/eval`, all on disk, so the pairing costs 0 GPU-h.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation"). The next owner-facing moment is arm B's complete gate-2
  result, which needs the two guard reads.

## What the verifier asked for, and what this wake did

The 2027-01-02_1455 pass found **0 unsupported** claims and 4 provisional ones:

1. *the +3.0 pt headline rests on one of two seeds.* **Answered by data, not by wording**: seed 43's read is in and
   both pairings are now pooled over 10,000 question-seed pairs (+2.89 pt against one pass, +0.81 against two).
2. *the pre-finetune / post-finetune agreement rests on one finetune seed.* **Answered**: the post-finetune half is
   now both seeds pooled (+0.81 pt), against +0.0 pt before the finetune.
3. *"no more comes out as answers" is missing its repeat.* **Answered**: job 212647 ran; the statement is now
   written from the pooled pair and says +0.81 pt, not "nothing".
4. *the missing stage-2 repeat.* **Kept, still prefixed `provisional:`** — no second stage-2 seed exists in the
   label's 27 runs, and the law forbids this campaign to fund one.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 212747 | **gate 2, guard read seed 42 — LAUNCHED THIS WAKE** | RUNNING | 00:06 at 15:04 | six house sets, one job | ≈ 1.8 GPU-h expected, `--time 2:15:00` |
| 212647 | **gate 2, deciding read seed 43 — READ AND PAIRED** | COMPLETED 0:0 | 01:25:40 | 5,000/5,000 judged, **.6958** | verdict `best`, **1.43 GPU-h**; **+2.74 pt** vs one pass, **+1.22 pt** vs two |
| 212623 | **gate 2, deciding read seed 42 — READ AND PAIRED** | COMPLETED 0:0 | 01:26:10 | 5,000/5,000 judged, **.6952** | verdict `best`, **1.44 GPU-h**; **+3.04 pt** vs one pass, **+0.40 pt** vs two |
| 211963 | B-ft, finetune seed 43 | COMPLETED 0:0 | 11:04:43 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, **11.08 GPU-h**, model at `expQ/passes/ft_B_s43/model` |
| 211864 | B-ft, finetune seed 42 | COMPLETED 0:0 | 11:16:30 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, **11.27 GPU-h** |
| 211774 | B-ft, 20-step finetune smoke | COMPLETED 0:0 | 00:37:42 | 20/20 steps | verdict `best`, 0.63 GPU-h, plumbing only |
| 211629 | B, gate 1(ii): no-finetune answer read | COMPLETED 0:0 | 01:49:17 | 3 sets × 1,500 questions | verdict `best`, 1.82 GPU-h; documents **+0.0 pt** vs two passes |
| 211464 | B, gate 1(i): page rebuild | COMPLETED 0:0 | 02:09:49 | 360 gold + 100 held-out dense pages | verdict `best`, 2.16 GPU-h; **+2.8 pt** vs two passes |
| 208752 | **B, four passes (continued) — THE MAIN CELL** | COMPLETED 0:0 | 2-16:03:12 | 4,978/4,978 = 318,578 rows = overall pass 4 of 4 | verdict `best`, **64.05 GPU-h**, restart 0 |
| 208751 | B, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:50 | 20/20 steps | verdict `best`, 0.43 GPU-h |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences | verdict `best`, 0 GPU-h |
| 208640 | gate 1(ii) for ARM A, no-finetune read | COMPLETED 0:0 | 01:31:25 | 3/3 sets rc=0 | verdict `best`, 1.52 GPU-h; documents +2.9 pt |
| 208600 | gate 2, guards, seed 43 (arm A) | COMPLETED 0:0 | 01:46:28 | 6/6 sets rc=0 | verdict `best`, 1.77 GPU-h; no set loses |
| 208589 | gate 2, guards, seed 42 (arm A) | COMPLETED 0:0 | 01:45:25 | 6/6 sets rc=0 | verdict `best`, 1.76 GPU-h; no set loses |
| 208588 | gate 2, deciding read, seed 43 (arm A) | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; +1.52 pt |
| 208587 | gate 2, deciding read, seed 42 (arm A) | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; +2.64 pt |
| 208456 | A-ft, finetune, seed 43 | COMPLETED 0:0 | 10:58:33 | 437/437 steps | verdict `best`, 10.98 GPU-h |
| 208419 | A-ft, finetune, seed 42 | COMPLETED 0:0 | 11:09:37 | 437/437 steps | verdict `best`, 11.16 GPU-h |
| 208399 | A-ft, 20-step smoke | COMPLETED 0:0 | 00:35:23 | 20/20 steps | verdict `best`, 0.59 GPU-h |
| 208321 | A, gate 1(i): page rebuild | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out pages | verdict `best`, 2.23 GPU-h |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 = 318,578 rows = 2 passes | verdict `best`, 63.8 GPU-h |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps | verdict `best`, 0.42 GPU-h |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored | verdict `best`, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s | 00:00:00 | — | verdict `closed`, 0 GPU-h |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs are the expmon daemon (204808, unlabelled) and the Reranking project's
198427. Neither was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **both deciding reads in: +2.89 pt vs one pass (passes the bar), +0.81 pt vs two passes (under it)** | the two guard reads close gate 2; a guard losing ≥ 1 pt with its CI wholly below 0 fails it whatever the documents say |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
The per-wake cap is **1 submission**, so the one remaining cell costs one wake.

1. **When job 212747 ends** (≈ 16:45): health-list it (6 of 6 sets `rc=0`, every record judged, `unparseable` 0,
   0 `exceeds`, the eight md5s), pair each of the six sets against `expQ/firstshot/ft_D_s42/eval` at 0 GPU-h, read
   the guard rule's **two** conditions separately (a loss of at least 1 pt **and** a 95% interval wholly below 0 —
   `known_issues.md` row 132), and spend the wake's single submission on **the seed-43 guard read**
   (`scripts/longdoc/eval_seq.sbatch` on `expQ/passes/ft_B_s43/model`, same set order, same env, same exclusions,
   `--time 2:15:00`, ≈ 1.8 GPU-h).
2. **Then the verdict of gate 2 and of the campaign**, with both numbers side by side: four passes against the
   one-pass production recipe (**+2.89 pt**, clears the bar) and four passes against two (**+0.81 pt**, under it).
3. **Writing the answer.** A null is written **"two more passes continued from the two-pass model did not move
   documents past the bar"**, never "four passes do not help": the continuation restarts the linear schedule, a
   second difference from arm A, and the clean 1/2/4 ladder was costed at 160 GPU-h and refused at the checkpoint.
4. **Then close-out**: `RETRO.md`, the retro gripe, `expmon campaign standby`, after the deliverable page and
   `docs/passes_results.md` carry the final tables.

## Decisions taken by the wake itself this time
- **The guard read was launched before the pairing arithmetic was finished**, because the two are independent: the
  guard read needs only its own md5 check (done first, 0 GPU-h, all eight identical) and the arithmetic needs no
  GPU. That keeps ≈ 1.8 h of wall clock from idling behind a CPU computation.
- **The broader node exclusion of arm A's guard reads was copied verbatim**
  (`homer-[005-009],homer-[011-014],homer-017,homer-019`), not narrowed to the law's `homer-[005-009]`: answers
  move with the node (`docs/batching_diagnosis.md`), and "launched exactly as its control's" is the law's wording
  for a gate-2 read.
- **The pooled files were built with the recipe `known_issues.md` row 130 records** (the two seeds' judged JSONs
  concatenated with every `query_id` suffixed `#s42` / `#s43`, one `summary` kept), and the printed difference was
  self-checked against (won − lost) / n: +2.89 pt = (895 − 606) / 10,000 and +0.81 pt = (700 − 619) / 10,000.
- **Every pairing was run with the arm file FIRST** (`known_issues.md` row 94), so each printed `diff` is already
  arm minus reference and no sign was flipped by hand.
- **The deliverable was refreshed now, not at close-out**, because the deciding number exists: the tail of
  `docs/passes_results.md` was REWRITTEN (not appended to) as a new section 8 with gate 2's answer tables, and the
  stale "what is still to clear" text was deleted.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 212647`: `COMPLETED 0:0 01:25:40 2027-01-02T13:01:26 → 14:27:06 homer-010`,
  `gres/gpu:a100-sxm4-80gb=1` → 1.43 GPU-h.
- `expQ/passes/gate2_s43_B_read_health_212647.txt`: 5,000 of 5,000 rows judged (0 records with a null judge),
  `unparseable: 0` (log line 5596), 0 `exceeds`, 0 traceback in 5,599 lines, `rc=0` (line 5598), longest answer
  1,788 characters, 3 answers over 1,000 characters and 2 over 1,200, the six md5s beside control 206773's, both
  `FACTORS` lines, and the slot recomputation.
- Null control `gate2_s43_null_BvsB.txt`: arm B's seed-43 file against itself, **+0.000 pt**, 0 won / 0 lost on
  all four rows.
- `expmon launch --dry-run` for 212747 printed the same placement line as arm A's 208589;
  `gpucap land a100 1`: **VERDICT yes**, 14 free nodes, per-user gpu cap 8 with 0 in use.
- Free GPUs at launch: 69 (the tick's brief). Disk 2.2 T free (floor 200 G).

## Spend
- **197.2 GPU-h of 210 over 27 finished runs** (`expmon campaign report`, 2027-01-02 15:06, SLURM only), plus
  **≈ 1.8 h** for the guard read in flight (212747) → **≈ 199.0 h committed**.
- Still to come: the seed-43 guard read at ≈ 1.8 GPU-h. Projected total at arm B's decision **≈ 200.8 of 210**,
  leaving ≈ 9 h of margin — enough for one relaunched read, not for more.
- **28 cells** launched (`CAMP_MAX_CELLS` 26 is advisory, not enforced; the law's own per-arm list already adds up
  to more than 26). One more cell to come → 29.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 212747, gate 2's first guard read. No code written or edited
  (`CAMP_PATCH_LINES=0`); nothing owed `--after-commit`. No job killed, no owner file created or deleted, nothing
  written under another label's directory, no rule touched.
- **One hook refusal, noted and not worked around:** an attempt to refresh the project's memory note for this
  campaign with the four-pass result was refused because it lives under `~/.claude`, which is off limits to a
  wake (hard rule 3). Nothing was lost: the result is in this file, in `docs/passes_results.md` and in the
  ledger. The owner or the `~/.claude` chat can refresh that note.
- A throwaway analysis script for the question-part split was written to `/tmp/splits_wake32.py` and run with
  `python3 -I`; it is not repo code and nothing under `scripts/` or `pisco/` was touched. Its ALL row was
  self-checked against `scripts/paired_judge.py` on the same files (+2.74 / +1.22 pt at seed 43, identical).
- Files written: this file, `NEXT`, the eleven artifacts listed at the top, `docs/passes_results.md` (rewritten
  tail), `display_passes.html`, and ledger entries. `CAMPAIGN.md` and `known_issues.md` unchanged — no new symptom
  appeared.

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is the complete gate-2 result, after
the two guard reads.
