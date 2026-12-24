# Widening the question-training set — campaign textarm

**What this is.** PISCO compresses each page or passage into a few "slots" (`<MEM>` vectors, 8 text tokens
per slot) and the decoder answers from the slots only. The last training stage, the *question finetune*,
currently holds 20,000 document-page rows and 8,000 photograph rows — **no text, table, web page, screen,
diagram or slide row**. This campaign asks what the default question-training set should hold from now on.
Three parts, from the owner (2026-12-24): **(a)** do more text question rows buy more than the first 4,000
did? **(b)** do rows on the page types the set has none of raise anything? **(c)** the text arm changed two
things at once — 4,000 text rows *and* the training text cut raised from 256 to 1,024 tokens — **which one
carries the gain?**

**Status 2026-12-24 (wake 2): gate 0 passed on its two deciding checks, nothing trained yet.** Arm R (part c)
is training at seed 42. Arm W's 12,000 text rows (part a) are built and are being given their teacher answers.
Arm B (part b) waits for the owner, and its rows are not built yet.

---

## 1. Gate 0 — is the measurement trustworthy and can the rows be built? (0 GPU-h of the 1.5 budgeted)

| check | n (pairs or rows) | number measured | bar | verdict |
|---|---|---|---|---|
| (a) the paired judge re-derives a known difference: text arm − default finetune, HotpotQA (10 paragraphs), judge accuracy (pt), seed 42 | 1,500 | **+9.7 pt** [+7.6, +11.7] | the recorded +9.7 ± 0.1 pt | **PASS** |
| (a) same, seed 43 | 1,500 | **+9.1 pt** [+6.9, +11.2] | the recorded +9.1 ± 0.1 pt | **PASS** |
| (a) a result file paired with itself, judge accuracy difference (pt) | 1,500 | **+0.000** [0.000, 0.000] | exactly 0.0 | **PASS** |
| (a) blocking known positive: uncompressed decoder − default finetune on documents, judge accuracy (pt) | 1,500 | **+18.3 pt** [+15.9, +20.5], p .000 | ≥ +10 pt | **PASS** |
| (b) text rows whose passage is cut by the 256-token training limit (share of rows, %) | 4,000 rows | **41.4%** (1,655 rows), 32.6% of their tokens lost | > 0% or arm R is dropped | **PASS — arm R runs** |
| (c) candidate rows read through the real finetune collator: rows with no training target | 40 sampled of an 80-row page-type **smoke** build + 40 of the 4,000 text rows | **0** | 0 | **partial** — the law asks 200 per set |
| (c) same: decoder prompts over the 1,024-token limit | same 40 + 40 | **0** (longest 570 page-type / 227 text) | 0 | **partial** |
| (c) same: slot-count consistency errors (compressor vs decoder `<MEM>`s) | same 40 + 40 | **0** | 0 | **partial** |
| (c) page-type training rows sharing a gold page with the held-out test set | 200-row **smoke** build (80 + 80 held out) | **0** | 0 | **partial** — the real 4,000-row build does not exist yet |
| (c) text rows whose question appears in any evaluation set (builder's own block list, 5 sets) | 12,000 rows | **0** | 0 | **PASS** |
| (d) label quality of the new page-type rows: uncompressed decoder's answer contains the stored answer (%) | 100 rows of the smoke build | **91.0%** (85–100% by source) | ≥ 70% | **PASS** |
| (d) same check on arm W's new text rows (law tightened at wake 1) | 100 rows, planned | running (job 204827) | ≥ 70% | **pending** |

*In plain words:* the yardstick works — it reproduces two differences we already knew, to the first decimal,
and gives exactly zero when a file is compared with itself. The training text cut is real, not a formality:
it truncates 4 of every 10 text rows today. The new page-type rows can be built, read by the trainer, and
their machine-written answers are right 91 times in 100 — but that was shown on a 200-row trial build, not on
the 4,000-row set arm B would train on, which nobody has built. Part (c) of gate 0 is therefore a working
plumbing check, not a finished audit: the 200-row samples the law asks for are being taken now on arm W's
text set (job 204828), and the page-type set must be re-checked at full size, with the page-hash duplicate
check against the evaluation sets, before arm B trains.

**One prediction already corrected.** The law predicted the 256-token cut "never touches" HotpotQA rows.
It does touch 341 of its 2,000 rows (17.9% of bridge, 13.0% of comparison questions) — but those rows lose
only 2.9% of their words, against 59–71% for the SearchQA / TriviaQA / NewsQA rows (97–99% of which are cut).
The prediction's direction stands; its "never" does not.

Evidence: `expQ/textarm/gate0/instrument.txt` (a); jobs 204721 (b), 204722 / 204723 / 204733 / 204780 (c, all
on trial-size builds), 204811 (c, the 12,000-row text build), 204734 (d), at commits 08cd209 / 1317c1b.
An earlier label check read 67.5% on 40 rows (job 204724): that build gave every question three distractor
pages **of the same page type**, so the uncompressed decoder answered from the wrong page. Commit 08cd209
switched the distractors to the other types and the rebuilt set was re-checked at the full 100 rows (91.0%).

---

## 2. The baseline both new arms are measured against (already trained, read 2026-12-24)

The text arm **T-full** (28,000 page + photo rows **plus** 4,000 text rows, text cut 1,024) against the
**default finetune ft_D** (the same 28,000 rows, text cut 256). Same start model, same schedule, 1 epoch each.

| arm | seed | question set | n pairs | judge accuracy ↑ (%, full system) | baseline = default finetune ↑ (%) | difference (pt, 95% CI, McNemar p, won / lost) | uncompressed decoder ↑ (%, same questions) | gap to uncompressed (pt) ↓, 2-pt bar | compression rate (tokens per slot / slots per page) | mean answer length (characters) | answers over 1,200 characters ↓ (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T-full | 42 | documents (4 pages) | 1,500 | 65.8 | 64.1 | +1.7 [−0.1, +3.7] p .080 (115 / 89) | 82.4 | **16.6** | 8 / 107.7 | 16.4 | 0.00 |
| T-full | 43 | documents (4 pages) | 1,500 | 66.8 | 64.6 | **+2.2** [+0.5, +3.9] p .017 (107 / 74) | 82.4 | **15.6** | 8 / 107.7 | 16.1 | 0.00 |
| T-full | 42 | photographs | 1,500 | 68.1 | 69.1 | −1.1 [−2.7, +0.6] p .233 (71 / 87) | 70.7 | 2.6 | 8 / 52.9 | 35.8 | 0.00 |
| T-full | 43 | photographs | 1,500 | 67.8 | 68.1 | −0.3 [−1.9, +1.2] p .735 (67 / 72) | 70.7 | 2.9 | 8 / 52.9 | 39.3 | 0.07 |
| T-full | 42 | MRQA out-of-domain (4 passages) | 1,500 | 73.5 | 71.2 | **+2.3** [+0.6, +3.9] p .014 (107 / 73) | 80.7 | 7.2 | 8 / 53.3 | 37.6 | 0.00 |
| T-full | 43 | MRQA out-of-domain (4 passages) | 1,500 | 72.5 | 71.5 | +1.0 [−0.7, +2.7] p .284 (93 / 78) | 80.7 | 8.2 | 8 / 53.3 | 41.2 | 0.07 |
| T-full | 42 | HotpotQA (10 paragraphs) | 1,500 | 67.5 | 57.8 | **+9.7** [+7.6, +11.7] p .000 (204 / 59) | 81.2 | 13.7 | 8 / 53.3 | 51.1 | 0.07 |
| T-full | 43 | HotpotQA (10 paragraphs) | 1,500 | 67.6 | 58.5 | **+9.1** [+6.9, +11.2] p .000 (202 / 65) | 81.2 | 13.6 | 8 / 53.3 | 49.5 | 0.00 |
| T-full | 42 | held-out documents (reported, decides nothing) | 365 | 64.4 | 60.0 | +4.4 [+0.3, +8.2] p .040 (35 / 19) | — | — | 8 / 107.7 | 12.3 | 0.00 |
| T-full | 43 | held-out documents (reported, decides nothing) | 365 | 62.5 | 60.3 | +2.2 [−1.4, +5.8] p .291 (26 / 18) | — | — | 8 / 107.7 | 11.2 | 0.00 |
| T-full | 42 | held-out charts (reported, decides nothing) | 500 | 38.0 | 36.6 | +1.4 [−0.8, +3.8] p .296 (20 / 13) | — | — | 8 / 107.7 | 17.9 | 0.00 |
| T-full | 43 | held-out charts (reported, decides nothing) | 500 | 38.4 | 36.0 | +2.4 [−0.4, +5.2] p .119 (31 / 19) | — | — | 8 / 107.7 | 13.8 | 0.00 |

Judge: local Qwen3-8B, rubric prompt, greedy; answer cap 512 tokens; 1,003,520 pixels per page; 4 retrieved
documents (10 for HotpotQA). Reads: jobs 204646 / 204647 (COMPLETED, 1.2 GPU-h each, every row judged,
0 unparseable verdicts, 0 over-length prompts).

*In plain words:* adding 4,000 text questions and letting long passages through buys **+9 points on
multi-hop text questions at both seeds**, about +2 on documents, and costs nothing anywhere. The campaign
now asks whether that was the rows or the cut, and whether more of either buys more. On documents the
compressed system is still **15 to 17 points** below the same decoder reading the raw pages — far outside
the owner's 2-point "good enough" band.

---

## 3. The training sets each arm trains on

| arm | what changes | rows by source | steps (1 epoch) | GPU-h (measured or budgeted) | state |
|---|---|---|---|---|---|
| ft_D (default finetune, baseline) | — | 20,000 document pages + 8,000 photographs; text cut 256 | 437 | trained | on disk |
| T-full (text arm, baseline) | +4,000 text rows, text cut 1,024 | 20,000 pages + 8,000 photos + 4,000 text | 499 | 11.9 (measured) | on disk |
| **R** (part c) | text cut back to **256**, rows unchanged | 20,000 pages + 8,000 photos + 4,000 text | 499 | 11.9 × 2 seeds budgeted | **seed 42 training (job 204810, after smoke 204809)** |
| **W** (part a) | text rows **4,000 → 12,000** | 20,000 pages + 8,000 photos + 12,000 text | 625 | ≈ 14.9 × 2 seeds budgeted | **rows built** (job 204811: 6,000 HotpotQA + 1,200 each of SQuAD, NaturalQuestions, TriviaQA, SearchQA, NewsQA); teacher answers running (job 204826) |
| **B** (part b) | +4,000 rows on tables / web pages / screens / diagrams | 20,000 pages + 8,000 photos + 4,000 text + 4,000 page-type | 563 | ≈ 13.4 × 2 seeds budgeted | **waits for the owner** |
| SW / SB (same-size twins) | the winner's rows at 32,000 rows total | page rows cut to keep the total at 32,000 | 499 | budgeted | only if an arm passes |

*In plain words:* every arm is the text arm's recipe with exactly one change, trained from the same starting
model for one pass over its rows, so a difference can only come from that change.

---

## Pass bars, fixed before any arm ran

- **Part (c), arm R:** the **rows** carry the gain if R − ft_D ≥ +6 pt with its interval above 0 at both
  seeds while T-full − R stays inside ±2 pt; the **cut** carries it in the mirror case; anything else means
  both matter and no single cause is claimed.
- **Part (a), arm W:** ≥ +2 pt over T-full on MRQA **or** HotpotQA, interval above 0, at both seeds, and no
  set (documents, photographs, MRQA, HotpotQA) worse than −2 pt.
- **Part (b), arm B:** +3 pt on a held-out set of 600 questions on the four new page types, at both seeds,
  with the same four-set cost guard — and only if that set first reproduces the uncompressed decoder's
  known +10 pt lead and agrees in sign with a second version of the same pages whose questions come from the
  collections' own annotations.
- **If both (a) and (b) pass they go to the owner as two separate candidate sets:** no cell trains the extra
  text rows and the page-type rows together, so a combined set would be an untested recipe.
