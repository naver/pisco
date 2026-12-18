# STATE — campaign qv   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**The campaign is DECIDED and CLOSED. Gate 2 FAILS. Nothing is switched on, nothing is left running.**
A stage 2 that also trains the decoder to answer detail questions about a page and to write the page's values does
*not* reach the document answer score the law asked for. It does change what the slots keep — measurably — but
that change does not survive to the answer score at both seeds.

**Settled**
- **GATE 2 FAILS — the campaign's decision** (jobs 201219 seed 42, 201220 seed 43, 3.8 GPU-h, verdicts closed).
  New finetune minus the matched control finetune, paired per question, Qwen3-8B rubric judge, answer cap 512,
  n 1,500: documents **+2.6 pt [+0.6, +4.6]** McNemar p .011 (131 won / 92 lost) at seed 42 and **+0.7 pt
  [−1.3, +2.6]** p .555 (121 / 111) at seed 43. The bar was **≥ +3 pt with the CI above 0 at BOTH seeds**: seed 42
  clears 0 but not +3, seed 43 is inside the 1.2-pt noise band. The seed spread, 1.9 pt, is larger than the
  0.6 / 0.9-pt finetune seed floor the law recorded for this metric. Written as the law requires: **no gain at
  this weight of the new tasks**, never "the tasks do not help".
- **No guard was damaged, at either seed** (same jobs): photographs −0.2 pt [−2.0, +1.6] / +1.1 pt [−0.7, +2.8];
  text (MRQA out-of-domain) +1.5 pt [−0.3, +3.2] / −0.7 pt [−2.4, +1.1]. The law's floor was a loss ≥ 1 pt with
  the CI wholly below 0: neither set, neither seed.
- **The "PARTIAL: chart gain, no document gain" reading does NOT apply** (same jobs): held-out charts
  **+0.4 pt [−2.2, +3.0]** (seed 42) and **−0.8 pt [−3.6, +2.0]** (seed 43), n 500 — nowhere near the +3 that
  reading needs. Held-out documents +3.0 pt [−1.4, +7.4] / +2.5 pt [−1.6, +6.3] (n 365, both CIs contain 0 — the
  law predicted this set is too small to confirm a 2-to-3-pt gain). HotpotQA at 10 paragraphs +3.1 pt [+1.2, +5.2]
  p .003 / +1.3 pt [−0.6, +3.3] p .206.
- **The seed-42 gain is NOT where the new tasks aimed** (job 201219, `scripts/qgen/gate2_split.py`, the digit split
  of `free_probes.py`): number answers **+2.5 pt [−0.3, +5.5]** (n 723) against word-only answers **+2.7 pt
  [−0.1, +5.4]** (n 777). The two new tasks were built to fix exact detail and numbers; the gain, such as it is,
  is flat across both kinds. By document source it is SlideVQA +4.2 [+1.4, +7.0] p .005, InfoVQA +3.8 [+0.2, +7.2]
  p .050, MP-DocVQA −0.2.
- **The gap to no compression is barely dented** (jobs 201219 / 201220, paired on the same 1,500 questions): new
  finetune minus the uncompressed decoder on documents **−15.7 pt [−18.1, −13.5]** (seed 42) and **−17.1 pt
  [−19.4, −14.7]** (seed 43), against the control's −18.3 pt. At 8 tokens per slot, 431 slots over 4 pages per
  question. The owner's good-enough bar (within 2 pt of uncompressed at ≤ 8 tokens per slot) is met on
  photographs (−1.8) and 15.7 pt away on documents.
- **The new stage 2's one clear effect is on PHOTOGRAPHS, and the finetune erases it** (jobs 201168 + 201221,
  2.7 GPU-h, verdicts best; reported, gates nothing). Read with no finetune at all, new stage 2 minus control
  stage 2, n 1,500 each: photographs **+6.0 pt [+4.0, +8.1]** p < .001 (172 won / 82 lost), documents +0.7 pt
  [−1.5, +2.9] p .589, text +1.4 pt [−0.6, +3.3] p .186. After the finetune, photographs are −0.2 / +1.1 — a tie.
  This is the largest and only unambiguous difference the campaign measured.
- **This stage 2 does NOT make the finetune redundant** (same two jobs): the finetune adds **+5.7 pt
  [+3.6, +7.7]** on documents to the new stage 2 (.610 → .667) and **+3.7 pt [+1.7, +5.9]** to the control
  (.603 → .641).
- **Arm F trained clean at both seeds** (jobs 201166, 201167, 21.9 GPU-h, verdicts best): COMPLETED 0:0 in
  10:55:14 / 10:59:43, 437/437 steps = 28,000 rows = one pass each, 0 NaN / 0 inf in 63 logged loss points each,
  0 OOM, 0 traceback, config check 3 differences / 0 unexpected in both.
- **Both gate-2 reads are healthy and pair exactly** (jobs 201219 / 201220): COMPLETED 0:0, 6 of 6 sets rc=0,
  `judge_unparseable` 0 on all six sets, 0 `exceeds` in the logs, 0.1% of answers over 1,200 characters (the cap is
  not biting). All six eval-code md5s identical to the control reads 199747 / 199748 (`eval_mm_4b.sh` b46cb720,
  `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007, `eval_mnt.sbatch`
  900ddc3e, `eval_seq.sbatch` a0a2a212), re-checked this wake.
- **Gate 2's blocking known positive is recovered** (0 GPU-h): the uncompressed decoder beats the control finetune
  `ft_D_s42` on the same 1,500 document questions by **+18.3 pt [+15.9, +20.5]** (319 / 44, p < .001); the law
  required ≥ +10 before any eval was paid for.
- **GATE 1 PASSED: the two new tasks did not cost the slots their general content** (job 200735, 2.1 GPU-h,
  verdict best). Page word recall, new − control, paired per page: **−1.8 pt [−4.1, +0.6]** on the 360 gold pages
  (145 better / 170 worse, sign p .18) and **+2.2 pt [−1.8, +6.4]** on the 100 held-out dense PDF pages (44/54,
  p .36). The guard needed ≤ −3 pt with the CI wholly below 0 to stop the finetunes; it did not fire.
- **WIRING CHECK PASSED: both new tasks were really learned** (jobs 200734 + 200736, 1.0 GPU-h). *Questions*, on
  the 2,400 generated detail questions (SEEN data for the new model, an untrained task for the control —
  favourable by construction, closes nothing): judge **+3.1 pt [+1.6, +4.7]**, exact match **+11.5 pt
  [+9.8, +13.2]**, n 2,400 paired, p < .001 both. *Values*: number recall **+1.8 pt** on gold pages (152 up /
  89 down, sign p 5.9e-05) and **+4.7 pt** on dense pages (53/29, p .011).
- **The detail was paid for in ordinary words** (job 200735, and `docs/qv_results.md` section 1): other-word recall
  on gold pages −2.4 pt [−4.7, +0.0] (126/173, sign p .008). At a fixed slot budget the new tasks moved *what* the
  slots keep; they did not add capacity. (The name-like-word figure quoted by wake 4, −1.2 pt, lives only in
  `docs/qv_results.md` and is not in the grid — the verifier was right to downgrade it; it is not relied on here.)
- **Number recall is a usable paired metric** (CPU jobs 200032 + 200036, 0 GPU-h): on the 100 dense pages the
  slotcheck overfit model was trained on, .607 → .922 = **+31.5 pt [+26.8, +36.3]**, 87 up / 6 down, p 1.65e-19.
- **Arm QV, the stage 2 itself, trained clean** (job 199964, 33.8 GPU-h, verdict best): 2,489/2,489 steps =
  159,289 pages = one pass, 0 NaN / 0 inf in 248 logged loss points, config check 5 differences / 0 unexpected
  (only the collator and its four new settings). Task mix as ordered: `qa` 24.7% of rows + 3.6% fallbacks.
- `provisional:` **head-room measured before the arm** (CPU job 200031, 0 GPU-h, n 360 gold pages): the control
  finetune gets 90 of 360 wrong with the gold answer present in the reference; 51 of the 90 have the answer in the
  page rebuild, 39 do not; judge .749 when the answer is rebuilt (n 203) vs .418 when it is not (n 67). Still
  provisional for the two reasons the verifier kept: the join is cross-checkpoint, and the split has no
  known-positive control.

**Open, and running**
- Nothing. No job of this campaign is in the queue; every arm has a verdict.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | eta | note)
- 201219 | gate 2, seed 42 | COMPLETED 0:0 | 1:51:44 | 6 sets (1,500/1,500/365/500/1,500/1,500 rows) | — | verdict closed: documents +2.6 pt, below the +3 bar
- 201220 | gate 2, seed 43 | COMPLETED 0:0 | 1:54:54 | same six sets | — | verdict closed: documents +0.7 pt — GATE 2 FAILS
- 201221 | stage 2 without the finetune, control side | COMPLETED 0:0 | 1:36:21 | 3 × 1,500 questions | — | verdict best, five-row table closed
- 201168 | stage 2 without the finetune, new model | COMPLETED 0:0 | 1:07:26 | 3 × 1,500 questions | — | verdict best
- 201166 / 201167 | F, finetunes seeds 42 / 43 | COMPLETED 0:0 | 10:55:14 / 10:59:43 | 437/437 steps = 28,000 rows = 1 epoch each | — | verdicts best, health PASS
- 199964 | QV stage 2 | COMPLETED 0:0 | 33:48 | 2,489/2,489 steps = 1 epoch | — | verdict best, health PASS
- 200735 | gate 1 recall | COMPLETED 0:0 | 2:04 | 360 + 100 pages | — | verdict best, gate 1 passes
- 200736 / 200734 | wiring check, new / control | COMPLETED 0:0 | 28:12 / 32:39 | 2,400 questions each | — | verdicts best / closed
- 200031 / 200032 / 200036 | ceiling + number known positive (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdicts best

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 199964 — launched under `--exp qv` by the pisco chat before wake 1; adopted at wake 1, finished at wake 3.
- Not this campaign's and not touched: 195708 (the expmon daemon), 198427 (another project).

## Open arms and the next decision for each
| arm | state | next decision |
|---|---|---|
| **QV** — stage 2 with detail questions (0.2) + values (0.1) | CLOSED. Trained healthy, gate 1 and the wiring check passed | none. Its one clear effect (photographs +6 pt before finetuning) is recorded and does not survive the finetune |
| **F** — two finetunes from QV, seeds 42 and 43 | CLOSED. **GATE 2 FAILS**: documents +2.6 / +0.7 pt against the bar of +3 at both seeds | none. Not PROMISING either: the law's repeat rule needs the sign test p < .05 in EVERY seed (seed 43 p .555), so the one allowed repeat does NOT open and no new eval set is requested |
| **stage 2 without the finetune** | CLOSED. Both sides read, five-row table in `docs/qv_results.md` section 7 | none |
| **held-out detail questions** (≤ 3 GPU-h, reported) | NOT RUN, and will not be | it needs 4 more cells against CAMP_MAX_CELLS=14 with 13 used; raising a cap is forbidden. Its value is low now that gate 2 is decided and held-out documents / charts were already read (+3.0 / +2.5 and +0.4 / −0.8, all CIs containing 0) |
| **pairing against the production finetunes** | NOT POSSIBLE at 0 GPU-h | `ft_P_s4{2,3}` were read at answer cap 32, every read here at cap 512 — a confound, not a pairing. Reported as unavailable with its cost (~3 GPU-h, 4 cells); never quoted across caps |

## Health evidence this wake (numbers, not adjectives)
- All three jobs of the wait: COMPLETED 0:0 — 201219 1:51:44 homer-010, 201220 1:54:54 homer-018, 201221 1:36:21
  homer-020. `expmon check`: no ✗ belonging to this campaign.
- Every eval set: rc=0, `judge_unparseable` 0, 0 `exceeds`, n as designed (1,500 / 365 / 500 as the set dictates,
  `[paired_judge] n: A … B … paired …` equal on both sides of every comparison above).
- Answers at the generation cap: 0.1% of predictions over 1,200 characters on both new finetunes, 0.0% on the
  controls — far under the law's 5% ceiling.
- The six eval-code md5s re-checked against the control reads 199747 / 199748 this wake: identical.

## Budget (law: 80 GPU-h for the campaign, owner checkpoint past 75)
Measured and final: arm QV **33.8** (of 40), arm F finetunes **21.9** (of 22), gate-2 reads **3.8** (of 6),
gate-1 recall **2.1** (of 2), wiring check **1.0** (of 1), stage-2 reads without the finetune **2.7** (of 4),
CPU reads 0. **Total 65.3 of 80 — the campaign closes 14.7 GPU-h under budget**, with the held-out
detail-question read (≤ 3) and the released control re-reads (5) never spent.
Cells: **13 of CAMP_MAX_CELLS=14** launched under `--exp qv`. No submission this wake.

## Code changed this wake (the tick commits it)
- `scripts/qgen/gate2_split.py` — NEW, 40 lines, inside the freely patchable `scripts/qgen/**`. Stdlib-only reader
  (no model, no dataset, runs in seconds on the login node, like `paired_judge.py`): applies the digit/words split
  of `free_probes.py` to any pair of judge-scored eval files and prints the cap share, slots per question and
  pages per question. Written because `free_probes.py` hard-codes one checkpoint and the generated-question probe
  set, and the law asks for that split on the gate-2 house set. It reads files only; it decides nothing by itself.
- `docs/qv_results.md` — rewritten (not appended): the status block, section 6 (gate 2 in full, both seeds, with
  the digit split, the per-source rows, the absolute scores and the gap to no compression) and section 7 (the
  completed five-row no-finetune table), plus the closing note on how a gate-2 miss is to be read.
- `campaign_qv/known_issues.md` — two new rows: pairing promised across *different settings* of the same sets, and
  a one-seed gain that the repeat rule does not cover.

## Deliverable (the law: `docs/qv_results.md` + `expmon display --exp qv`)
- `docs/qv_results.md` is final: 7 sections, every table naming its metric, unit, n and direction, each with the
  uncompressed decoder on the same questions, the gap to it, and 8 tokens per slot. Sections 6 and 7 are new.
- `display_qv.html` refreshed after the verdicts. Note for whoever reads it: its **results table is empty** —
  `expmon results` prints no row for this campaign, because every number here comes from a *paired* comparison of
  two eval files rather than from one run's own metric line. The Runs table carries the grid and the verdicts, and
  the real tables are in `docs/qv_results.md`.

## Deviation from the law to record (no rule relaxed)
- **The production-finetune pairing the law names as a 0-GPU-h read could not be made.** The law says their reads
  "exist at the same sets"; they do, but at answer cap 32 while every read of this campaign uses cap 512. Pairing
  across caps is exactly the confound the law's own rule forbids, so the row is reported as unavailable with its
  cost rather than guessed. This is a correction to the law's premise, kept and marked, not deleted.
- The eval launcher writes its own log to `expQ/longdoc/eval_seq_%j.out` (hard-coded `#SBATCH --output`), so the
  three jobs read this wake have their LOGS outside `expQ/qgen/**` while all their RESULTS are under
  `expQ/qgen/**`. Changing `-o/-e` would have made the launch differ from the control's, which is what the pairing
  rule protects. Same choice as wakes 3 and 4.
- The law's gate-1 line lists new-type pages (`firstshot_recall_pages`) as "reported beside it, deciding nothing".
  That third pass was never run. It was needed for no decision and is now moot.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. Gate 2 failed cleanly inside the law — a failed gate is a
result, not a blocker, and the law's "On acceptance" clause has nothing to accept. The one allowed repeat does not
open (the rule needs p < .05 in every seed; seed 43 is p .555), so there is no owner question about building a new
evaluation set. Anything further — a heavier weight for the two tasks, or splitting them apart — is a NEW arm and
needs an owner checkpoint by the law, from the pisco chat.
