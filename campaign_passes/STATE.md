# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 34 · 2027-01-02 19:25 · model claude-opus-5 · **THE CAMPAIGN IS FINISHED AND STANDS DOWN**

## What this wake was for: the last cell came back, gate 2 closed, the campaign closed

Woken by the condition the last wake wrote (`wake-when job:212813 max 3h`); no alert, no failure, no owner file.
**0 submissions**, **0 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job killed, the law
untouched. Everything this wake computed ran on already-written JSON with `python3 -I` (stdlib-only
`scripts/paired_judge.py`, `known_issues.md` row 113): seconds of CPU, no GPU, no dataset load.

Done this wake: the campaign's last cell — the seed-43 guard read 212813 — ended COMPLETED 0:0, was health-listed
from its own files and verdicted `best`; its six sets were paired at 0 GPU-h against the one-pass control finetune
(the law's bar) and against arm A's two-pass finetune (reported only); **no guard fires at seed 43 either, so gate 2
is complete and arm B PASSES**; the two seeds' guard files were pooled; the deliverable `docs/passes_results.md`
was rewritten (sections 6 and 8 and the header, not appended to) and `display_passes.html` refreshed; the siblings
were told (news `n0df134`); the owner's one adoption question was written to `BLOCKED.md`; `RETRO.md` was filled
and the campaign was put on standby. Artifacts written: `gate2_s43_guards_read_health_212813.txt`,
`gate2_s43_guards_B_minus_D.txt`, `gate2_s43_guards_B_minus_A.txt`, `gate2_s43_guards_null_BvsB.txt`,
`gate2_pooled_guards_B_minus_D.txt`, and the six pooled guard files under `expQ/passes/pool_guards/B_*.json`.

## TL;DR — the campaign's answer (readable as an email)

**Settled**

- **BOTH ARMS PASS GATE 2. The AMOUNT of page pretraining is a real lever on document answers** — the first
  stage-2 change in this project to survive the question finetune at both seeds. Judge accuracy (Qwen3-8B rubric,
  cap 512) on the 5,000 document questions of `eval_data/mm_docqa_5000_bal_1m`, paired per question, pooled over
  finetune seeds 42 and 43 (10,000 question-seed pairs), compression identical at 107.10 slots per page / 8 tokens
  per slot: **one pass 66.66% → two passes 68.74% (+2.08 pt [+1.37, +2.83], 844 won / 636 lost, p < 0.001) → four
  passes 69.55% (+2.89 pt [+2.13, +3.65], 895 / 606, p < 0.001)**. Owner's bar: pooled ≥ +1.0 pt with both seeds
  positive — two passes +2.64 / +1.52, four passes +3.04 / +2.74. Files
  `expQ/passes/gate2_pooled_A_minus_D_10000.txt`, `gate2_pooled_B_minus_D_10000.txt`; jobs 208587 / 208588 and
  212623 / 212647 against controls 206673 / 206773.
- **THE THIRD AND FOURTH PASS ADD +0.81 pt OVER THE SECOND** — pooled .696 against .687, [+0.10, +1.52], 700 won /
  619 lost, McNemar p 0.028, both seeds positive (+0.40 and +1.22) (`gate2_pooled_B_minus_A_10000.txt`). **This
  comparison has no pass bar of its own in the law** (the +1.0-pt bar is written for an arm against the ONE-pass
  control; B − A is listed as "the extra-passes question", reported). It sits inside the campaign's 1.2-pt noise
  band, so under the law's "promising, then ONE repeat" clause it is PROMISING, not a fail — and the repeat it
  would need does not exist, because the held-out questions that would have served are now inside the deciding set.
  *Correction to wake 33's STATE.md, which called it "under the bar the campaign decides on": the verifier was
  right that no such bar is written for this pairing.* Plain reading: **most of what more page pretraining buys on
  documents is already bought by pass 2 — +2.08 of the +2.89 pt.**
- **GATE 2'S GUARDS FOR FOUR PASSES: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 212747 seed 42 =
  1.78 GPU-h, 212813 seed 43 = 1.80 GPU-h). Four passes minus the one-pass control, paired per question, seed 42 |
  seed 43: house documents **+3.5** [+1.3,+5.5] | **+3.5** [+1.5,+5.4] n 1,500 · photographs **−0.1**
  [−1.8,+1.7] | **+0.0** [−1.7,+1.7] n 1,500 · held-out documents **+6.0** [+1.4,+10.1] | **+7.1** [+3.0,+11.5]
  n 365 · charts **+2.6** [+0.0,+5.4] | **+4.0** [+1.2,+6.8] n 500 · single-passage text **+0.5** [−1.2,+2.1] |
  **+0.3** [−1.4,+1.9] n 1,500 · HotpotQA at 10 paragraphs **+3.3** [+1.5,+5.1] | **+2.5** [+0.7,+4.3] n 1,500.
  The law's guard needs BOTH a loss of at least 1 pt AND an interval wholly below 0 (`known_issues.md` row 132) and
  is read PER SEED: across the twelve readings the only negative is −0.1 pt with a straddling interval. Null
  self-pair +0.000 pt, 0 won / 0 lost, at both seeds.
- **THE LAST GUARD READ IS HEALTHY ON EVERY LINE** (`gate2_s43_guards_read_health_212813.txt`): 6 of 6 sets `rc=0`
  (log lines 1724, 3446, 3912, 4523, 6261, 7979), records 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 with 0 missing
  judge values and `unparseable` 0 on every file, **0 `exceeds`** and 0 traceback in 7,980 lines, longest answer
  1,615 characters with 0.07% of answers over 1,200 (bar 5%), one judge throughout (Qwen3-8B, rubric); the six
  eval-code md5s equal arm A's seed-43 guard read 208600 and arm B's seed-42 read 212747 line for line
  (`a0a2a212 · 900ddc3e · b46cb720 · ef3c2b35 · 02bc8748 · 2a1cc007`), set order identical, `FACTORS` differing
  only in `ckpt=ft_B_s43`.
- **REPORTED, DECIDING NOTHING — the same six sets pooled over the two seeds** (each seed against its own control,
  `gate2_pooled_guards_B_minus_D.txt`): house documents **+3.5** [+2.0,+4.9] n 3,000 · photographs **−0.0**
  [−1.2,+1.2] n 3,000 · held-out documents **+6.6** [+3.4,+9.7] n 730 · charts **+3.3** [+1.5,+5.2] n 1,000 ·
  single-passage text **+0.4** [−0.9,+1.6] n 3,000 · HotpotQA at 10 paragraphs **+2.9** [+1.5,+4.2] n 3,000.
- **REPORTED, DECIDING NOTHING — the six sets, four passes minus TWO passes**: seed 42 −0.7, −0.5, +0.8, −0.6,
  −0.5, −0.5 pt; seed 43 +0.7, +0.4, +4.9, +2.8, −1.3, +0.3 pt. Every interval crosses 0 except held-out documents
  at seed 43 (+4.9 pt [+0.5, +9.3], n 365). The third and fourth pass move nothing on these six sets either way.
- **TWO SUB-SOURCES INSIDE A GUARD SET READ BELOW 0; neither is a guard the law names and neither was predicted.**
  Against the one-pass control at seed 43, VizWiz inside photographs is **−3.8 pt** [−7.2, −0.6] n 500 while the
  whole set is +0.0; against two passes at seed 42, ChartQA inside held-out charts is **−7.9 pt** [−14.3, −1.6]
  n 63 while the whole set is −0.6. Twelve whole-set and roughly thirty sub-source readings are printed in these
  files, so one or two intervals below 0 by chance is expected. No test of them is claimed.
- **THE GAP TO THE UNCOMPRESSED DECODER, PER SEED, NEVER MIXED** (5,000 questions each): seed 42 one pass **15.2**
  → two **12.6** → four **12.2 pt**; seed 43 one pass **14.8** → two **13.3** → four **12.1 pt**. The owner's "good
  enough" bar is within 2 pt of the uncompressed decoder (.817): four passes still sit 12.1 pt under it — more
  page pretraining narrows the gap by about a fifth and does not close it.
- **THE OLD AND THE NEW QUESTIONS ARE REPORTED SEPARATELY, AS THE OWNER ASKS (2026-12-28); NO TEST COMPARES THE
  TWO SPLITS AND NONE IS CLAIMED** (`gate2_pooled_B_splits.txt`). Four passes against ONE pass: older questions
  (n 3,730) **+4.08 pt** [+2.76, +5.39], new questions (n 6,270) **+2.19 pt** [+1.26, +3.11], held-out documents
  (n 730) **+6.58 pt** [+3.46, +9.70] — all three positive, the two intervals overlapping. Against TWO passes:
  older +0.59 pt [−0.63, +1.81] (no move registered), new +0.94 pt [+0.07, +1.82], held-out +2.88 pt [−0.02,+5.78].
- **COMPRESSION IS HELD CONSTANT EVERYWHERE**: 2,141,991 slots over 20,000 pages = **107.10 slots per page** at 8
  tokens per slot, the same decimal in all six deciding files. None of the gain is bought with slots.
- **MORE PAGE PRETRAINING KEEPS PUTTING MORE INTO THE SLOTS** (job 211464, 2.16 GPU-h): share of a reference page's
  words rebuilt from the slots alone, 360 gold document pages, paired page by page — four passes **.822** against
  two passes **.794**, **+2.8 pt** [+1.0, +4.6], 188 better / 98 worse, sign p 1.1e-07; four against one **+7.3 pt**
  [+5.6, +9.2]. Numbers with both neighbours in order (n 330): 44.9 → 52.8 → **57.3%**. On 100 dense PDF pages no
  stage 2 ever trained on, four minus two passes is +0.4 pt [−2.7, +3.1] with a positive paired sign test (70 / 29,
  p 4.6e-05) and four minus one **+13.1 pt** [+8.4, +17.8]. Null self-pair +0.000.
- **AND THE SAME TWO EXTRA PASSES ANSWERED NO MORE OF THE PAGE BEFORE THE FINETUNE: +0.0 pt** (job 211629,
  1.82 GPU-h): the four-pass stage-2 model with no finetune scores **.6327 against arm A's .6327** on the 1,500
  document questions, 115 won / 115 lost, p 1.000, [−1.9, +1.9]; against one pass +2.9 pt [+0.7, +5.0] — the same
  +2.9 pt two passes already had.
- **FOUR READINGS PUT SIDE BY SIDE, NOT TESTED AGAINST EACH OTHER** (different model pairs, different metrics, so
  no paired test exists): the two extra passes add **+2.8 pt** of page words rebuilt and **+4.5 pt** of numbers
  kept in order, while answers move **+0.0 pt** before the finetune and **+0.81 pt** after it. Read as a
  juxtaposition it says rebuilding more of a page is not the same as answering more about it; the project's one
  precedent runs the other way (campaign `firstshot` led by +2.3 pt before its finetune and ended at −0.9 / 0.0 pt
  after it, job 204653, `EXPERIMENTS.md:2572`).
- **BOTH TRAININGS WERE HEALTHY ON EVERY LINE.** Two passes, job 206620 (63.8 GPU-h): 4,978 / 4,978 steps =
  318,578 rows = 2 passes. Four passes, job 208752 (64.05 GPU-h, one segment, restart 0): 4,978 / 4,978 steps =
  318,578 rows = overall pass 4 of 4, config check 2 differences / 0 unexpected, 0 NaN / inf / traceback / OOM.
  All four finetunes: **437 / 437 optimizer steps = 27,968 rows = final epoch exactly 1.0**, config check
  `3 difference(s), 0 unexpected`, 0 NaN, 43 grad norms none zero (jobs 208419, 208456, 211864, 211963).
- **GATE 1 AND GATE 0 CLOSED, BOTH ARMS.** Gate 0: numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1] (bar
  ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10) (206311, 206364).
  Gate 1 stops only when BOTH readings are inside ±1.2 pt; no arm came close, and the degradation guard
  (page recall ≤ −3 pt) never fired.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back each
  control model's stored 1,500-question file with 0 won / 0 lost at both seeds; known positive uncompressed minus
  control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by +0.4 pt [−0.6, +1.3].
- **EVERY FILE PAIRS WITH THE FILES IT IS COMPARED TO.** Training md5s of 208752 = 206620's; recall md5s of 211464
  = 208321's; no-finetune md5s of 211629 = 208640's and 201221's; finetunes 211864 / 211963 = 208419 / 208456's;
  deciding reads 212623 / 212647 = 206673 / 206773's; guard reads 212747 / 212813 = 208589 / 208600's. No control
  re-read was ever owed.
- **provisional: as a RECIPE, "run stage 2 for more than one pass" still needs ONE repeat.** The finetune is
  replicated (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run
  (seed 43): the two-pass run 206620 and the four-pass continuation 208752 against the one-pass run campaign
  `firstshot` left on disk. Price of the missing repeat: **≈ 64 GPU-h for a second-seed stage-2 run plus ≈ 22 for
  its two finetunes**. Nobody has run it; this campaign could not fund it.
- **THE SIBLINGS WERE TOLD**: news `na03600` and `nc4767d` (arm A, 2026-12-31) and `n0df134` (the full ladder, this
  wake). All 19 siblings are off.

**Open, and running**

None. The campaign has no job in the queue and nothing left to launch.

**Waiting on the owner**

- **ONE question, in `BLOCKED.md`: do we make a longer page pretraining the default recipe, and at two passes or
  four?** With the ladder table, the cost of each option (+32 GPU-h per chain for two passes, +96 for four), the
  two caveats (one stage-2 seed per side; arm B continues arm A, so its learning-rate schedule restarts) and ONE
  recommendation — **adopt two passes, labelled "candidate, one repeat owed"**: 72% of the gain for a third of the
  extra training time, trivially undone. The law requires this question (gate 2, "On acceptance": a passing chain
  is opt-in, reaching the owner as ONE question and never switched on by the wake). **It does not hold anything up
  — nothing is queued and the campaign stands down — and the answer belongs in the pisco chat, which owns adoption.**

## What the verifier asked for, and what this wake did

The 2027-01-02_1655 pass found **0 unsupported** claims and 2 provisional ones.

1. *"+0.81 pt is under the bar the campaign decides on"* — the verifier checked every number exactly and said the
   **bar** was the problem: the law writes the pooled +1.0-pt bar for the arm against the ONE-pass control and
   lists four-minus-two passes as "the extra-passes question" with no bar of its own; under the law's "promising,
   then one repeat" clause that pairing is PROMISING, not a fail. **Fixed this wake** in STATE.md, in
   `docs/passes_results.md` sections 6 and 8, and in the owner question: the +0.81 pt is now reported as a real but
   small increment inside the 1.2-pt noise band with no bar written for it, and the campaign's PASS is stated on
   the comparison the law names (arm minus the one-pass control).
2. *the missing second stage-2 seed* — **kept, still prefixed `provisional:`**; the law forbade funding it.
   It is the first caveat in the owner question.
   The verifier also noted a detail wake 33 had not written: ChartQA inside the seed-42 charts set is −7.9 pt with
   its interval below 0 against two passes (n 63). **Added** this wake, beside the one other sub-source below 0.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 212813 | **gate 2, guard read seed 43 — THE CAMPAIGN'S LAST CELL, READ AND PAIRED** | COMPLETED 0:0 | 01:47:45 | 6/6 sets rc=0, every row judged | verdict `best`, **1.80 GPU-h**; no guard loses |
| 212747 | gate 2, guard read seed 42 — READ AND PAIRED | COMPLETED 0:0 | 01:46:35 | 6/6 sets rc=0 | verdict `best`, 1.78 GPU-h; no guard loses |
| 212647 | gate 2, deciding read seed 43 | COMPLETED 0:0 | 01:25:40 | 5,000/5,000 judged, .6958 | verdict `best`, 1.43 GPU-h; +2.74 pt vs one pass, +1.22 vs two |
| 212623 | gate 2, deciding read seed 42 | COMPLETED 0:0 | 01:26:10 | 5,000/5,000 judged, .6952 | verdict `best`, 1.44 GPU-h; +3.04 pt vs one pass, +0.40 vs two |
| 211963 | B-ft, finetune seed 43 | COMPLETED 0:0 | 11:04:43 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, 11.08 GPU-h |
| 211864 | B-ft, finetune seed 42 | COMPLETED 0:0 | 11:16:30 | 437/437 steps = 27,968 rows = epoch 1.0 | verdict `best`, 11.27 GPU-h |
| 211774 | B-ft, 20-step finetune smoke | COMPLETED 0:0 | 00:37:42 | 20/20 steps | verdict `best`, 0.63 GPU-h |
| 211629 | B, gate 1(ii): no-finetune answer read | COMPLETED 0:0 | 01:49:17 | 3 sets × 1,500 questions | verdict `best`, 1.82 GPU-h; documents +0.0 pt vs two passes |
| 211464 | B, gate 1(i): page rebuild | COMPLETED 0:0 | 02:09:49 | 360 gold + 100 held-out dense pages | verdict `best`, 2.16 GPU-h; +2.8 pt vs two passes |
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
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled, no guard lost | none here — a candidate recipe in the owner's question |
| **B. four passes (continued)** | **DECIDED: gate 1 and gate 2 both passed**, +2.89 pt pooled vs one pass, +0.81 pt vs two, no guard lost at either seed | none here — in the owner's question |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages") | its own campaign; the page set still has to be built |
| follow-up: the missing stage-2 seed repeat | **NOT FUNDED HERE** (law) | ≈ 86 GPU-h; named in the owner's question |

## The submission order from here, and why
**Nothing. The campaign is over.** Its own stop rule (`CAMPAIGN.md`, "Stop rule") closes it when gate 2 is read at
both seeds for every launched arm: that happened at 18:47 today when job 212813 ended. The window runs to
2027-03-24 but no cell in the law is left, so the campaign was put on standby rather than left waking on an
idle timer. The owner's answer to `BLOCKED.md` opens the next campaign, it does not reopen this one.

## Decisions taken by the wake itself this time
- **The +0.81-pt four-minus-two-passes reading was re-described, not re-computed.** The verifier was right that the
  law writes no bar for that pairing; wake 33 had called it "under the bar the campaign decides on". It is now
  reported as a real but small increment (p 0.028, both seeds positive) inside the 1.2-pt noise band, PROMISING
  under the law's repeat clause, with the campaign's PASS stated on the comparison the law actually names.
- **The campaign was closed rather than left armed.** Budget left (≈ 9 GPU-h) and window (to March) would allow
  more, but the law lists no further cell and forbids this campaign to fund the stage-2 repeat; an armed idle
  campaign only burns wakes (the law's own close-out cites simworld's 234).
- **The owner question was written even though nothing is blocked**, because the law's "On acceptance" clause
  requires a passing chain to reach the owner as ONE question and forbids the wake to switch it on.
- **Every pairing was run with the arm file FIRST** (`known_issues.md` row 94), so each printed `diff` is already
  arm minus reference. The null self-pair on the seed-43 house documents returned +0.000 pt, 0 won / 0 lost, on
  the same code path.
- **The guard rule was read as two conditions and per seed** (`known_issues.md` rows 130 and 132); the pooled
  reading is printed beside it and said to decide nothing.
- **The two sub-sources below 0 were written down** rather than left out, with the count of readings that makes
  one or two expected by chance.
- **No new symptom appeared**, so `known_issues.md` is unchanged; `CAMPAIGN.md` is untouched.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 212813`: `COMPLETED 0:0 01:47:45 2027-01-02T16:59:59 → 18:47:44 homer-016`,
  `gres/gpu:a100-sxm4-80gb=1` → 1.80 GPU-h.
- `expQ/passes/gate2_s43_guards_read_health_212813.txt`: per-file records 1,500 / 1,500 / 500 / 365 / 1,500 /
  1,500, 0 missing judge values and `judge_unparseable` 0 on every file, judged scores .6093 / .7173 / .4000 /
  .6740 / .6807 / .6813, longest answer 1,615 characters, 0.07% over 1,200, one judge model and prompt.
- Log `expQ/longdoc/eval_seq_212813.out`: 6 × `rc=0`, 6 × `unparseable: 0`, 0 `exceeds`, 0 traceback in 7,980
  lines; the six md5s and the six-set order equal 208600's and 212747's.
- Disk 2.2 T free (floor 200 G). No job launched, so no `gpucap` reading was needed.

## Spend
- **200.6 GPU-h of 210 over 28 finished runs** (`expmon campaign report`, 2027-01-02 19:10, SLURM only).
  Final figure: nothing else will be launched. Margin left unspent: ≈ 9.4 h.
- 29 cells launched (`CAMP_MAX_CELLS` 26 is advisory; the law's own per-arm list already adds up to more).
- The two stage-2 trainings alone are 127.9 h = 64% of the campaign.

## Deviations this wake, stated plainly
- **0 submissions** (cap 1). No code written or edited (`CAMP_PATCH_LINES=0`); nothing owed `--after-commit`. No
  job killed, nothing written under another label's directory, no rule touched, `campaign.conf` untouched.
- All arithmetic ran on the frontend with `python3 -I` on JSON already on disk (`scripts/paired_judge.py` is
  stdlib-only by its own docstring, `known_issues.md` row 113). Seconds of CPU, no GPU, no dataset load, no pixi
  environment. The six pooled guard files were written under `expQ/passes/pool_guards/` (the campaign's own write
  root), none overwriting an existing file.
- Files written: this file, `NEXT`, `BLOCKED.md`, `RETRO.md`, five artifacts under `expQ/passes/`, six pooled
  JSONs under `expQ/passes/pool_guards/`, `docs/passes_results.md` (header and sections 6 and 8 REWRITTEN, not
  appended to; the duplicated read-health block was deleted), `display_passes.html`, and ledger entries.

## Blockers / needs the owner
**One question, and it blocks nothing** — `BLOCKED.md`: adopt a longer page pretraining as the default recipe, at
two passes or four? Recommendation inside: two passes, labelled "candidate, one repeat owed". The campaign stands
down; the answer belongs to the pisco chat, which owns adoption, and opens the next campaign.
