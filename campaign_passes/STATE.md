# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 21 · 2026-12-30 00:55 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the owner answered both questions, so the four-pass arm was launched

Woken on `gate,request`. The owner's `REQUEST` file held answers to **both** questions `BLOCKED.md` had open:

| His question | His answer, verbatim | What this wake did |
|---|---|---|
| 1. Four passes (arm B) — run it, and in which form? | *"run four passes, take your recommendation"* | launched the recommended form **B1** (two more passes continued from arm A's trained model) as a three-cell chain: 208750 config check → 208751 smoke → 208752 training |
| 2. The new-pages control — before or after arm B? | *"raise the budget to 210, wait for the new pages"* | recorded the budget **200 → 210 GPU-h** and the ordering (**arm B first, new pages after**) in `CAMPAIGN.md`; launched nothing toward the new-pages control |

`REQUEST` was executed and deleted; `BLOCKED.md` was deleted (no question is open; `expmon questions` now lists
none for this campaign). **3 submissions** were made — the per-wake cap of 1 is lifted while a `REQUEST` exists
(expmon's own rule, `~/.claude/expmon/sdk_tools.py`, now a row in `known_issues.md`). No code was written or edited
(`CAMP_PATCH_LINES=0`), no job was killed, nothing outside this campaign's paths was touched.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **TWO PASSES BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt**, pooled over two finetune seeds (10,000 question-seed pairs
  on `eval_data/mm_docqa_5000_bal_1m`, .687 against .667, [+1.37, +2.83], 844 won / 636 lost, McNemar p < 0.001;
  `expQ/passes/gate2_pooled_A_minus_D_10000.txt`, jobs 208587 / 208588 against 206673 / 206773), both seeds positive
  (**+2.64** and **+1.52**). The owner's bar of 2026-12-28 is pooled ≥ +1.0 pt with both seeds above 0; it also
  clears the +2.0-pt reading the law carried until that day. **The read-only verifier re-derived every number of
  this claim from the named files.**
- **WHAT THAT PASS LICENSES, STATED EXACTLY: a candidate stage-2 recipe that still needs ONE repeat — not an
  adopted default.** The finetune is replicated (seeds 42 and 43 on each side); the **page pretraining is not**:
  each side rests on ONE stage-2 run (seed 43) — the two-pass run 206620 against the one-pass run campaign
  `firstshot` left on disk (`known_issues.md` row 3). The verifier marked the earlier wording provisional because
  the owner-facing write-up did not carry this; **it now does** — `docs/passes_results.md` section "One replicate is
  missing, by design", with the price of the repeat (≈ 64 GPU-h for a second-seed stage 2, plus its two finetunes).
  Nobody has run it and this campaign does not fund it.
- **GATE 2'S GUARDS: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600). Of the twelve
  whole-set numbers eleven are positive; the single negative is photographs at seed 43, **−0.4 pt** [−2.3, +1.5]
  (n 1,500, 92 won / 98 lost, p 0.717). The rule needs a ≥ 1-pt loss with the CI wholly below 0, so it does not
  fire. Pooled: photographs **+0.000 pt** (180 won / 180 lost of n 3,000), single-passage text +1.2, HotpotQA at 10
  paragraphs +2.9, house documents +3.4, held-out documents +3.7, charts +2.2.
- **COMPRESSION IS HELD CONSTANT AT 107.10 SLOTS PER PAGE, 8 TOKENS PER SLOT**, identical to the decimal in all four
  deciding reads (`expQ/passes/armC_slots_per_page.txt` computes 2,141,991 slots over 20,000 pages from the two
  control reads; the arm side prints the same figure in `gate2_s42_read_health_208587.txt` /
  `gate2_s43_read_health_208588.txt`). None of the gain is bought with more slots.
- **GATE 1(ii), THE NO-FINETUNE READ — THE GAIN IS ALREADY THERE BEFORE THE FINETUNE: +2.9 pt ON DOCUMENTS**
  (job 208640, 1.52 GPU-h; `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`): documents `mm_docqa_1500_1m` **.633
  against .603** [+0.7, +5.0], 161 won / 117 lost, McNemar p 0.010; photographs +0.1 pt (p 0.941); single-passage
  text +0.1 pt (p 1.000). Per source: scanned pages +6.2 [+1.8, +10.4], slides +1.8, infographics +0.8.
- **THE PRE- AND POST-FINETUNE DIFFERENCES ARE NOT COMPARED BY ANY TEST** (different model pairs). What is stated:
  the head start **did not vanish** — campaign `firstshot` led by +2.3 pt before its finetune and ended at −0.9 /
  0.0 after it; here +2.9 pt before is followed by +2.08 pt pooled after.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321): share of the reference
  page's words rebuilt from the slots alone, 360 gold document pages, paired page by page, **.794 against .749**
  [+2.3, +6.7], 210 better / 88 worse, sign p 1.2e-12. On **100 dense PDF pages no stage 2 ever trained on**:
  **+12.7 pt** [+8.9, +16.6], 87 better / 13 worse — a page-rebuild reading that argues against the slots merely
  memorising the repeated pages but cannot rule out that the *answer* gain comes from them. Null control (the
  control's file against itself) **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (360 pages, reported, deciding nothing): numbers with both
  neighbours in order **44.9 → 52.8 = +7.9 pt** [+5.4, +10.4] (n 330); numbers rebuilt +3.5; numbers with their
  label words +6.7; capitalised names in order +6.2. Shuffle floors 7.1 / 7.7%.
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on the 5,000 questions (uncompressed .817 against
  .691 and .684). The owner's "good enough" bar is within 2 pt, so a second pass closes about a seventh of it.
- **THE OLD / NEW SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`gate2_pooled_splits.txt`): older
  questions (n 3,730) **+3.49 pt** [+2.23, +4.72], new questions (n 6,270) **+1.24 pt** [+0.30, +2.12].
- **ARM A IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no preemption): 4,978 of
  4,978 steps = **318,578 rows = 2 of 2 passes**, final epoch exactly 2.0; 0 NaN / inf in 527 logged points; 0 OOM;
  0 traceback; config check **1 difference, 0 unexpected**. Its two finetunes (208419, 208456) each ran 437 of 437
  steps = 27,968 rows = 1.0 epoch, config check 3 differences / 0 unexpected, 0 NaN.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back each
  control model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive
  uncompressed minus control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by only +0.4 pt
  [−0.6, +1.3] on this set, so the pooled +2.08 pt is five times the seed spread.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **ARM B'S CONFIG CHECK PASSES** (job 208750, COMPLETED 0:0 in 58 s on homer-011, partition `gpu-be`,
  `--gres=gpu:0` = **0 GPU-hours**): the continued four-pass recipe differs from the one-pass control's recipe
  (`expQ/firstshot/D/training_config.yaml`) in **exactly 2 fields, both allowed and both listed in the law** —
  `hf_training.num_train_epochs` 1 → 2 and `model_name_or_path` `archq3/pt_text_5M_spread/model` →
  `expQ/passes/A/model` — with **0 unexpected** differences (`expQ/passes/pt_passes_208750.out`).
- **ARM B PAIRS WITH ARM A ON CODE**: the seven training-code md5s printed by arm A's run (`pt_mm_4b.sh`,
  `pisco/train.py`, `pisco/model.py`, `pisco/mm_collator.py`, `pisco/mm_utils.py`,
  `scripts/passes/pt_passes.sbatch`, `scripts/rebuild/config_check.py`) are **identical today**
  (`0c35864a 6edaec6d 2a1cc007 5a8bb256 c3ddfd97 62303305 29ad1852`). No training file changed between the arms.

**Open, and running**

- **ARM B — FOUR PASSES, the continued form, ordered by the owner 2026-12-30.** A three-cell chain, each cell held
  until the one before it succeeds, so no GPU-hour is spent if an earlier check fails:
  - **208750 config check — DONE, PASSED**, 0 GPU-h (above).
  - **208751, the 20-step smoke** — RUNNING on homer-005 since 00:58. Plumbing only, decides nothing;
    ≈ 0.5 GPU-h; bar: 20 of 20 steps, 0 NaN, config check 3 differences (the two above plus `max_steps`) /
    0 unexpected.
  - **208752, the training** — PENDING on `afterok:208751`. `scripts/passes/pt_passes.sbatch cont 2`: the same
    159,353 first-shot stage-2 rows, same seed 43, started from `expQ/passes/A/model`, **two more passes = 4,978
    steps = 318,578 rows**, output `expQ/passes/B`. `--time 3-12:00:00` from arm A's measured 46.1 s/step ×
    4,978 × 1.25 = 79.7 h; ≈ 64 GPU-h expected; `--mem 120G`, `--requeue`, one A100 on `gpu` (`gpucap land a100 1`
    said yes with 13 free nodes and 6 of the 8 per-user GPU slots free).

**Waiting on the owner**

- **Nothing.** Both questions were answered this wake and both were executed.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208752 | **B, four passes (continued) — THE MAIN CELL** | PENDING (Dependency) | — | held on `afterok:208751` | ≈ 64 GPU-h, 4,978 steps = 318,578 rows = 2 more passes |
| 208751 | B, 20-step smoke | RUNNING | 2 min | — | ≈ 0.5 GPU-h, plumbing only |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences, 0 unexpected | verdict `best`, **0 GPU-h** |
| 208640 | gate 1(ii), no-finetune read (report) | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0`, all judged | verdict `best`, 1.52 GPU-h; documents **+2.9 pt** |
| 208600 | gate 2, guards, seed 43 | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0` | verdict `best`, 1.77 GPU-h; no set loses |
| 208589 | gate 2, guards, seed 42 | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0` | verdict `best`, 1.76 GPU-h; no set loses |
| 208588 | gate 2, deciding read, seed 43 | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt** |
| 208587 | gate 2, deciding read, seed 42 | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt** |
| 208456 | A-ft, finetune, seed 43 | COMPLETED 0:0 | 10:58:33 | 437/437 steps = 27,968 rows | verdict `best`, 10.98 GPU-h |
| 208419 | A-ft, finetune, seed 42 | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows | verdict `best`, 11.16 GPU-h |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps | verdict `best`, 0.59 GPU-h |
| 208321 | A, gate 1(i): page rebuild | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out pages | verdict `best`, 2.23 GPU-h |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 = 318,578 rows = 2 passes | verdict `best`, 63.8 GPU-h |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps | verdict `best`, 0.42 GPU-h |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored | verdict `best`, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s | 00:00:00 | — | verdict `closed`, 0 GPU-h |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs are the expmon daemon (204808, unlabelled), campaign `textonly`'s 208610 /
208611, campaign `bidi`'s 208747 and the Reranking project's 198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **ORDERED BY THE OWNER, chain launched**: config check passed, smoke running, training queued | when the smoke ends: health-list it, verdict it, confirm the training started; then gate 1 after training |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The submission order from here, and why
1. **Nothing until 208751 (the smoke) ends** — it holds 208752, so no GPU-hour of the training is spent before it
   passes. Next wake: health-list the smoke (20/20 steps, 0 NaN, config check 3 differences / 0 unexpected),
   verdict it, confirm 208752 left `(Dependency)`.
2. **Then the ~64-hour training runs unattended.** It is resumable in place (`pisco/train.py` reloads the last
   `checkpoint-N` in the same run dir) and the law pre-authorises up to 4 resume relaunches while `global_step`
   advances. Probe its curve at each wake (`expmon probe`), compare with arm A's at the same epoch.
3. **After training: gate 1 for arm B, against ARM A** (not against the one-pass control) — one recall job
   (`scripts/passes/recall_passes.sbatch`) and one no-finetune read (`scripts/longdoc/eval_seq.sbatch`,
   `MNT=512 PX=1003520`), ≈ 3.8 GPU-h. If **both** are inside ±1.2 pt the law stops the arm before its finetunes.
4. **Then gate 2**: two finetunes (seeds 42 and 43, ≈ 22 GPU-h) and four reads (≈ 6.4 GPU-h), bar unchanged —
   pooled ≥ +1.0 pt with both seeds positive, no guard losing.

## Decisions taken by the wake itself this time
- **The chain was submitted in one wake rather than one cell per wake.** The per-wake cap of 1 submission is lifted
  while an owner `REQUEST` exists (expmon's own `refuse_cap`), and a config check → smoke → training chain on
  `afterok` cannot spend a GPU-hour on a recipe that fails its check. Recorded as a `known_issues.md` row.
- **The budget raise was recorded, not taken.** `CAMPAIGN.md` now reads 210 GPU-h with the owner's words quoted and
  dated; `campaign.conf` was not touched (hard rule 3).
- **The arms table's row for B was narrowed to the continued form only** (a tightening): the fresh 4-pass form is
  marked NOT taken, and the row now carries the one extra difference and the 96 GPU-h figure.
- **How arm B's result must be written was fixed BEFORE the data**, as a `known_issues.md` row: a win at four
  passes is unambiguous; a null is written *"two more passes continued from the two-pass model did not move
  documents"*, never *"four passes do not help"* — the schedule restart makes a null ambiguous.
- **The verifier's two provisional claims were addressed**: the pass is restated as a candidate recipe needing one
  repeat, and the missing stage-2 replicate is now written into the owner-facing `docs/passes_results.md`, which is
  where the verifier looked for it and did not find it.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 208750`: `COMPLETED 0:0 00:00:58 homer-011`, partition `gpu-be`, `--gres=gpu:0` → 0 GPU-h.
- `expQ/passes/pt_passes_208750.out`: `[config_check] 2 difference(s), 0 unexpected -> OK`, both differences printed
  as `ALLOWED`.
- `md5sum` of the seven training files equals arm A's recorded block line for line.
- `gpucap land a100 1`: `VERDICT: yes — 13 free node(s)`; per-user GPU cap `gpu=8`, 2 in use.
- Disk 5.0 T free under the project (floor 200 G).

## Spend
- **102.7 GPU-h of 210 finished over 17 runs** (the 17th, 208750, cost 0). **In flight: ≈ 64.5 GPU-h** (smoke 0.5 +
  training 64). **19 cells of the law's ≈ 26.**
- Arm B needs ≈ 7 more cells after the training (recall, no-finetune read, 2 finetunes, 2 six-set reads, 2 deciding
  reads, possibly a finetune smoke), which takes the campaign to ≈ 26–27 cells. `CAMP_MAX_CELLS` is an advisory
  figure the brief prints, not an enforced cap, and the law's own per-arm list adds up to more than 26; flagged here
  so the overrun is deliberate and visible, not silent.
- Projected total if arm B runs to a gate-2 decision: 102.7 + 96 = **198.7 of 210**, leaving ≈ 11 h for one
  preemption (a resumed segment loses up to 3.4 GPU-h). If gate 1 stops arm B, only 67.6 of the 96 are spent.

## Deviations this wake, stated plainly
- **3 submissions** (cap 1, lifted by the open `REQUEST`): 208750, 208751, 208752. No code written or edited, no
  job killed, no `--after-commit` owed (the launcher is committed and unchanged, `git status scripts/passes/` is
  clean).
- Files written: `campaign_passes/CAMPAIGN.md` (owner's two decisions recorded; arm-B row narrowed),
  `campaign_passes/known_issues.md` (2 new rows), `docs/passes_results.md` (new section 7 and the replicate
  caveat), `display_passes.html`, this file and `NEXT`. Deleted: `campaign_passes/REQUEST` (executed) and
  `campaign_passes/BLOCKED.md` (both questions answered — `expmon questions` lists none for this campaign).
  Nothing under another label's dir.
- Posted to the sibling campaigns as news `n14c673`: the owner's order and that arm B is training.

## Blockers / needs the owner
**None.** No question is open. The campaign runs arm B unattended; the next owner-facing moment is arm B's gate-2
result, or a gate-1 stop, both of which the law decides without him.
