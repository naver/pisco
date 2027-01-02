# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 33 · 2027-01-02 16:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the first guard read came back, and the last cell of the campaign went out

Woken by the condition the last wake wrote (`wake-when job:212747 max 3h`); no alert, no failure, no owner file.
**1 submission** (cap 1), **≈ 1.8 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job
killed, no owner file touched, the law untouched this wake.

Done this wake: guard read 212747 (the six house sets on arm B's seed-42 finetune) ended COMPLETED 0:0, was
health-listed from its own files and verdicted `best`; its six sets were paired at 0 GPU-h against the one-pass
control finetune (the law's bar) and against arm A's two-pass finetune (reported only); **no guard fires at
seed 42**; the deliverable `docs/passes_results.md` gained the guard table and the page `display_passes.html` was
refreshed; and the wake's single submission went to **the last cell of the campaign**, the seed-43 guard read
(job 212813). Artifacts written: `gate2_s42_guards_read_health_212747.txt`, `gate2_s42_guards_B_minus_D.txt`,
`gate2_s42_guards_B_minus_A.txt`, `gate2_s42_guards_null_BvsB.txt`, `gate2_s43_guards_pairing_preflight.txt`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **FOUR PASSES OF PAGE PRETRAINING BEAT THE ONE-PASS PRODUCTION RECIPE BY +2.89 pt ON DOCUMENT ANSWERS**, pooled
  over the two finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.695 against
  .667**, [+2.13, +3.65], 895 won / 606 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_B_minus_D_10000.txt`,
  jobs 212623 / 212647 against 206673 / 206773). Both seeds positive: **+3.04** (seed 42) and **+2.74** (seed 43).
  The owner's bar is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until 2026-12-28. **One guard read of two is in**, so gate 2 is not closed.
- **BUT THE THIRD AND FOURTH PASS ADD ONLY +0.81 pt OVER THE SECOND — UNDER THE BAR THE CAMPAIGN DECIDES ON.**
  Four passes minus TWO passes at the same finetune seed, pooled: **.695 against .687**, **+0.81 pt**
  [+0.10, +1.52], 700 won / 619 lost, McNemar p 0.028 (`gate2_pooled_B_minus_A_10000.txt`). Both seeds positive
  (**+0.40** and **+1.22**) but the pooled figure is below +1.0, so by this campaign's own rule the extra two
  passes do **not** pass. Most of what more page pretraining buys on documents is already bought by pass 2
  (+2.08 pt of the +2.89).
- **GATE 2'S GUARDS FOR FOUR PASSES, SEED 42: NOT ONE OF THE SIX HOUSE SETS LOSES** (job 212747, **1.78 GPU-h**;
  `gate2_s42_guards_B_minus_D.txt`). Four passes minus the one-pass control, paired per question: house documents
  **+3.5 pt** [+1.3, +5.5] n 1,500 · photographs **−0.1 pt** [−1.8, +1.7] n 1,500 · held-out documents **+6.0 pt**
  [+1.4, +10.1] n 365 · charts **+2.6 pt** [+0.0, +5.4] n 500 · single-passage text **+0.5 pt** [−1.2, +2.1]
  n 1,500 · HotpotQA at 10 paragraphs **+3.3 pt** [+1.5, +5.1] n 1,500. The law's guard needs BOTH a loss of at
  least 1 pt AND an interval wholly below 0 (`known_issues.md` row 132); the one negative is −0.1 pt with a
  straddling interval, so nothing fires. Null self-pair +0.000 pt, 0 won / 0 lost.
- **THAT GUARD READ IS HEALTHY ON EVERY LINE** (`gate2_s42_guards_read_health_212747.txt`): 6 of 6 sets `rc=0`,
  every record judged with 0 missing judge values, `unparseable` 0 on all six, **0 `exceeds`** and 0 traceback in
  7,980 log lines, longest answer 2,652 characters with 0.13% of answers over 1,200 (bar 5%), one judge throughout
  (Qwen3-8B, rubric prompt); the six eval-code md5s equal arm A's guard read 208589 line for line and `FACTORS`
  differs only in `ckpt=ft_B_s42`.
- **REPORTED, DECIDING NOTHING — the same six sets, four passes minus TWO passes at seed 42**: −0.7, −0.5, +0.8,
  −0.6, −0.5, −0.5 pt, every interval across 0 (`gate2_s42_guards_B_minus_A.txt`). The third and fourth pass move
  nothing on these six sets either way, which matches their +0.40 pt on the 5,000 document questions at this seed.
- **SEED 43'S DECIDING READ IS HEALTHY AND PAIRS WITH ITS CONTROLS** (job 212647, COMPLETED 0:0 in 01:25:40 on
  homer-010 = **1.43 GPU-h**; `gate2_s43_B_read_health_212647.txt`): 5,000 of 5,000 rows judged, `unparseable` 0,
  **0 `exceeds`** and 0 traceback in 5,599 log lines, rc=0, longest answer 1,788 characters against a 512-token cap
  (3 of 5,000 over 1,000 characters = 0.06%, bar 5%), the six eval-code md5s equal control read 206773's line for
  line, `git status` empty on all six. Judge accuracy **.6958** (infographics .5321, scanned pages .7815, slides
  .7738). Null self-pair **+0.000 pt** on every line.
- **THE OLD AND THE NEW QUESTIONS ARE REPORTED SEPARATELY, AS THE OWNER ASKS (2026-12-28); NO TEST COMPARES THE TWO
  SPLITS AND NONE IS CLAIMED** (`gate2_pooled_B_splits.txt`). Against ONE pass: older questions (n 3,730)
  **+4.08 pt** [+2.76, +5.39], new questions (n 6,270) **+2.19 pt** [+1.26, +3.11], held-out documents (n 730)
  **+6.58 pt** [+3.46, +9.70] — all three positive, the two intervals overlapping. Against TWO passes: older
  +0.59 pt [−0.63, +1.81] (no move registered), new +0.94 pt [+0.07, +1.82], held-out +2.88 pt [−0.02, +5.78].
- **COMPRESSION IS HELD CONSTANT AT BOTH SEEDS**: 2,141,991 slots over 20,000 pages = **107.10 slots per page** at
  8 tokens per slot, the same decimal in all six deciding files (`gate2_s43_B_slots_per_page.txt`,
  `gate2_s42_B_slots_per_page.txt`). None of the gain is bought with slots.
- **THE GAP TO THE UNCOMPRESSED DECODER, PER SEED, NEVER MIXED** (5,000 questions each; the arm's own files
  `gate2_s4*_B_gap_to_uncompressed.txt`, the comparators from the grid probes of 206673 / 206773 / 208587 /
  208588): seed 42 one pass **15.2** → two passes **12.6** → four passes **12.2 pt**; seed 43 one pass **14.8** →
  two passes **13.3** → four passes **12.1 pt**. The owner's "good enough" bar is within 2 pt of the uncompressed
  decoder: still far outside.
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
- **FOUR READINGS PUT SIDE BY SIDE, NOT TESTED AGAINST EACH OTHER** (different model pairs, different metrics, so
  no paired test exists): the two extra passes add **+2.8 pt** of page words rebuilt and **+4.5 pt** of numbers
  kept in order, while answers move **+0.0 pt** before the finetune and **+0.81 pt** after it. Read as a
  juxtaposition it says rebuilding more of a page is not the same as answering more about it; the project's one
  precedent runs the other way (campaign `firstshot` led by +2.3 pt before its finetune and ended at −0.9 / 0.0 pt
  after it, job 204653, `EXPERIMENTS.md:2572`).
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
  held-out documents +3.7, charts +2.2.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back each
  control model's stored 1,500-question file with 0 won / 0 lost at both seeds; known positive uncompressed minus
  control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by +0.4 pt [−0.6, +1.3].
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **EVERY ARM-B FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training: the seven training-code md5s of job 208752
  equal arm A's 206620. Page rebuild: the ten recall md5s of 211464 equal 208321's. No-finetune read: the six
  eval-code md5s of 211629 equal 208640's and 201221's. Finetunes: 211864 and 211963 equal arm A's 208419 / 208456.
  Deciding reads: 212623's six equal 206673's, 212647's six equal 206773's. Guard reads: 212747's six equal arm A's
  208589's, and the eight md5s re-measured this wake on the working tree (`a0a2a212 · 900ddc3e · b46cb720 ·
  ef3c2b35 · 02bc8748 · 2a1cc007 · 5a8bb256 · b1b5135d`) equal arm A's seed-43 guard read 208600 and 212747, with
  `git status --porcelain` empty on all eight (`gate2_s43_guards_pairing_preflight.txt`). **No control re-read is
  owed.**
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
| **gate 2, guard read 2 of 2 (THE LAST CELL): the six house sets on the seed-43 finetune of the four-pass model** | **212813** | 2027-01-02 17:00 | homer-016 | RUNNING | ≈ 1 h 47 min = **1.8 GPU-h**, ends ≈ 18:47 |

- **Read 212813 was launched argument for argument and variable for variable as the files it will be paired with.**
  Launcher `scripts/longdoc/eval_seq.sbatch` unedited, model `expQ/passes/ft_B_s43/model`, the control's set order
  (house documents 1,500 · photographs 1,500 · held-out documents 365 · held-out charts 500 · `CML=4096`
  single-passage text MRQA 1,500 · `TOPK=10` HotpotQA at 10 paragraphs 1,500), `--env MNT=512 --env PX=1003520`,
  `-p gpu-be --exclude=homer-[005-009],homer-[011-014],homer-017,homer-019`, `--time 2:15:00`. The `--time` is
  measured, not guessed: the three twins ran 1:45:25 (208589), 1:46:28 (208600) and 1:46:35 (212747);
  1:46:35 × 1.25 = 2:13. The dry run printed `partition=gpu-be constraint=- exclude=homer-[005-009],
  homer-[011-014],homer-017,homer-019 time=2:15:00 gres=gpu:1 cpus=4 mem=16G`. No guard file existed under
  `ft_B_s43/eval`, so nothing is overwritten. It pairs against the six files of `expQ/firstshot/ft_D_s43/eval`
  (the law's bar) and of `expQ/passes/ft_A_s43/eval` (the extra-passes question), all on disk, so the pairing
  costs 0 GPU-h.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation"). The next owner-facing moment is arm B's complete
  gate-2 result, one guard read away.

## What the verifier asked for, and what this wake did

The 2027-01-02_1455 pass found **0 unsupported** claims and 4 provisional ones. Three were wording, and this wake
rewrote them; the fourth is a real hole that stays marked.

1. *"the old and the new questions move differently" has no test of that difference.* **Fixed in the wording**: the
   bullet now reports the two splits side by side, says the intervals overlap and that no test compares them, and
   says plainly that the older split registers no move against two passes.
2. *the gap-to-uncompressed ladder mixed seeds (seed-43 headline, seed-42 comparators).* **Fixed**: the ladder is
   now written per seed from the grid probes — seed 42: 15.2 → 12.6 → 12.2 pt; seed 43: 14.8 → 13.3 → 12.1 pt.
3. *"more goes into the slots than comes out as answers" rests on juxtaposed readings.* **Fixed**: the bullet now
   opens by saying the four readings are put side by side and not tested against each other, and keeps the
   contrary precedent.
4. *the missing second stage-2 seed.* **Kept, still prefixed `provisional:`** — no second page-pretraining seed
   exists in the label's 28 runs, and the law forbids this campaign to fund one.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 212813 | **gate 2, guard read seed 43 — LAUNCHED THIS WAKE, the campaign's last cell** | RUNNING | 00:10 at 17:10 | six house sets, one job | ≈ 1.8 GPU-h expected, `--time 2:15:00` |
| 212747 | **gate 2, guard read seed 42 — READ AND PAIRED** | COMPLETED 0:0 | 01:46:35 | 6/6 sets rc=0, every row judged | verdict `best`, **1.78 GPU-h**; no guard loses |
| 212647 | gate 2, deciding read seed 43 — READ AND PAIRED | COMPLETED 0:0 | 01:25:40 | 5,000/5,000 judged, **.6958** | verdict `best`, **1.43 GPU-h**; **+2.74 pt** vs one pass, **+1.22 pt** vs two |
| 212623 | gate 2, deciding read seed 42 — READ AND PAIRED | COMPLETED 0:0 | 01:26:10 | 5,000/5,000 judged, **.6952** | verdict `best`, **1.44 GPU-h**; **+3.04 pt** vs one pass, **+0.40 pt** vs two |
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
| **B. four passes (continued)** | both deciding reads in (+2.89 pt vs one pass, +0.81 pt vs two) and **seed 42's guards clean**; seed 43's guards running | when 212813 ends: the last pairing, then gate 2's verdict and the campaign's close-out |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
Nothing is left to launch. The per-wake cap is 1 submission and it was spent on the campaign's last cell.

1. **When job 212813 ends** (≈ 18:47): health-list it (6 of 6 sets `rc=0`, every record judged, `unparseable` 0,
   0 `exceeds`, the md5s), pair each of the six sets against `expQ/firstshot/ft_D_s43/eval` at 0 GPU-h and
   against `expQ/passes/ft_A_s43/eval` beside it, and read the guard rule's **two** conditions separately (a loss
   of at least 1 pt **and** a 95% interval wholly below 0 — `known_issues.md` row 132). Pool the two seeds' guard
   files with the `known_issues.md` row 130 recipe and report the pooled reading beside the per-seed one, saying
   which the law decides on (per seed).
2. **Then the verdict of gate 2 and of the campaign**, with both numbers side by side: four passes against the
   one-pass production recipe (**+2.89 pt**, clears the bar) and four passes against two (**+0.81 pt**, under it).
3. **Writing the answer.** A null is written **"two more passes continued from the two-pass model did not move
   documents past the bar"**, never "four passes do not help": the continuation restarts the linear schedule, a
   second difference from arm A, and the clean 1/2/4 ladder was costed at 160 GPU-h and refused at the checkpoint.
4. **Then close-out**: `docs/passes_results.md` and `display_passes.html` final, `RETRO.md`, the retro gripe,
   `expmon campaign standby`.

## Decisions taken by the wake itself this time
- **The seed-43 guard read was launched before the seed-42 pairing arithmetic was finished**, because the two are
  independent: the launch needs only its own md5 / overwrite check (done first, 0 GPU-h, all eight identical, no
  existing guard file under `ft_B_s43/eval`) and the arithmetic needs no GPU. That keeps ≈ 1.8 h of wall clock
  from idling behind a CPU computation.
- **The broader node exclusion of arm A's guard reads was copied verbatim again**
  (`homer-[005-009],homer-[011-014],homer-017,homer-019`), not narrowed to the law's `homer-[005-009]`: answers
  move with the node (`docs/batching_diagnosis.md`), and "launched exactly as its control's" is the law's wording
  for a gate-2 read.
- **Every pairing was run with the arm file FIRST** (`known_issues.md` row 94), so each printed `diff` is already
  arm minus reference and no sign was flipped by hand. The null self-pair on the house documents returned
  +0.000 pt, 0 won / 0 lost, on the same code path.
- **The guard rule was read as two conditions, not one** (`known_issues.md` row 132): photographs at −0.1 pt with
  an interval across 0 is not a guard failure, and is reported as the small negative it is.
- **The deliverable was refreshed now, not at close-out**: `docs/passes_results.md` gained the seed-42 guard table
  inside section 8, its stale "still missing" text was REWRITTEN (not appended to), the gap-to-uncompressed ladder
  was rewritten per seed as the verifier asked, and `display_passes.html` was rebuilt (112 rows).
- **No new symptom appeared**, so `known_issues.md` is unchanged; `CAMPAIGN.md` is untouched.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 212747`: `COMPLETED 0:0 01:46:35 2027-01-02T15:00:01 → 16:46:36 homer-016`,
  `gres/gpu:a100-sxm4-80gb=1` → 1.78 GPU-h.
- `expQ/passes/gate2_s42_guards_read_health_212747.txt`: per-file records 1,500 / 1,500 / 365 / 500 / 1,500 /
  1,500, 0 missing judge values and `judge_unparseable` 0 on every file, judged scores .6753 / .6907 / .6603 /
  .3920 / .7167 / .6107, longest answer 2,652 characters, 0.13% over 1,200, one judge model and prompt.
- Log `expQ/longdoc/eval_seq_212747.out`: 6 × `rc=0` (lines 1724, 3446, 3912, 4523, 6261, 7979), 6 ×
  `unparseable: 0`, 0 `exceeds`, 0 traceback in 7,980 lines.
- `expmon launch --dry-run` for 212813 printed the same placement line as arm A's 208600 and as 212747;
  `gpucap land a100 1`: **VERDICT yes**, 14 free nodes, per-user gpu cap 8 with 0 in use.
- Free GPUs at launch: 65 (the tick's brief). Disk 2.2 T free (floor 200 G).

## Spend
- **198.9 GPU-h of 210 over 28 finished runs** (`expmon campaign report`, 2027-01-02 17:10, SLURM only), plus
  **≈ 1.8 h** for the guard read in flight (212813) → **≈ 200.7 h committed**.
- Nothing else is to be launched: the projected total at the campaign's close is **≈ 200.7 of 210**, leaving
  ≈ 9 h of margin — enough for one relaunched read if 212813 dies, not for more.
- **29 cells** launched (`CAMP_MAX_CELLS` 26 is advisory, not enforced; the law's own per-arm list already adds up
  to more than 26). None left to come.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 212813, gate 2's second and last guard read. No code written or edited
  (`CAMP_PATCH_LINES=0`); nothing owed `--after-commit`. No job killed, no owner file created or deleted, nothing
  written under another label's directory, no rule touched.
- The health table and the pairings were computed on the frontend with `python3 -I` reading JSON already on disk
  (`scripts/paired_judge.py` is stdlib-only by its own docstring; `known_issues.md` row 113). Seconds of CPU, no
  GPU, no dataset load, no pixi environment. Nothing was written to `/tmp` that outlives the wake, and no file
  under `scripts/` or `pisco/` was touched.
- Files written: this file, `NEXT`, the five artifacts listed at the top, `docs/passes_results.md` (rewritten
  tail), `display_passes.html`, and ledger entries.

## Blockers / needs the owner
**None.** The campaign runs its last cell unattended. The next owner-facing moment is arm B's complete gate-2
result, after job 212813 is read and paired.
