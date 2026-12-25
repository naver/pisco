# Campaign textarm — widening the question finetune (results)

**Last rewritten 2026-12-25 13:50 (wake 6): gate 0 is now closed in full, including every check arm B owed. Rewritten whole each time a gate decides — never appended.**

## What this campaign asks, in plain words

PISCO's last training stage ("the question finetune", stage 3) teaches the model to answer questions about
compressed documents. Today that stage is fed **20,000 rows of document pages and 8,000 rows of photographs, and
nothing else** — no plain text, no tables, no web pages, no app screens, no diagrams, no slides
(`expQ/evalcheck/stage_data.json`, job 204690). One earlier change already added 4,000 text questions and bought
**+9.7 / +9.1 points** of accuracy on multi-hop text questions. The campaign asks three things:

| part | question | what decides it |
|---|---|---|
| (a) | more text rows — does 12,000 buy more than 4,000? | arm **W**, judge accuracy on two text question sets |
| (b) | questions on the page types the stage lacks (tables, web pages, app screens, diagrams) — do they raise anything? | arm **B**, judge accuracy on a 600-question held-out set of those page types |
| (c) | the text arm changed TWO things at once (4,000 rows **and** the text chunk limit 256 → 1,024) — which one carries the gain? | arm **R**, the rows without the limit change |

"Judge accuracy" = the share of questions a local Qwen3-8B judge marks answered, reading a rubric; 1 point (pt) =
1% of questions. Every number is **paired per question** against a named baseline, at **two training seeds**.

---

## Table 1 — Gate 0, feasibility (CLOSED IN FULL, PASS; 1.2 GPU-h of the 1.5 budgeted, every arm-B check included)

Gate 0 asks whether this campaign can measure anything at all, before it spends a GPU-hour on training.

| check | what it proves | n (questions or rows) | measured | bar | verdict | job |
|---|---|---|---|---|---|---|
| 0(a)-1 the instrument, known positive | the pairing tool re-derives a recorded difference: text arm − default finetune, multi-hop text questions, seed 42 | 1,500 pairs | **+9.7 pt** [+7.6, +11.7], p .000 | the recorded +9.7 ± 0.1 pt | **PASS** | CPU, `gate0/instrument.txt` |
| 0(a)-2 the same at the second seed | same, seed 43 | 1,500 pairs | **+9.1 pt** [+6.9, +11.2], p .000 | the recorded +9.1 ± 0.1 pt | **PASS** | CPU |
| 0(a)-3 the null | a file paired with itself must give exactly nothing | 1,500 pairs | **+0.000 pt** [0, 0], p 1.000 | exactly 0.0 | **PASS** | CPU |
| 0(a)-4 the blocking known positive | the uncompressed decoder must still beat the compressed one on documents | 1,500 pairs | **+18.3 pt** [+15.9, +20.5], p .000 | ≥ +10 pt | **PASS** | CPU |
| 0(b) is the text chunk limit live? | share of the 4,000 text training rows whose document is cut at 256 compressor tokens | 4,000 rows | **41.4%** cut (1,655 rows), losing **32.6%** of their tokens; at limit 1,024, **1 row** of 4,000 | > 0 rows, else arm R is dropped | **PASS — arm R stays** | 204721 |
| 0(c) can the rows be read by the real training collator? (arm W) | rows with no answer to train on / prompts over the 1,024-token budget | 200 sampled rows of 12,000 | **0** without a target, longest prompt **311** tokens, **0** over 1,024, 0 collator errors, 71.7 compressed slots per row | 0 and 0 | **PASS** | 204828 |
| 0(c) the same for arm B's new page-type rows | idem, trial build only | 200 sampled rows | **0** without a target, longest prompt **570** tokens, **0** over 1,024; 0 of its pages shared with a training page | 0 and 0 | **PASS (trial size only)** | 204723 / 204733 |
| 0(d) label quality, arm W | the stored training answer must contain the row's reference answer | **12,000** rows (the law asked 100) | **79.0%** | ≥ 70% | **PASS** | 204934 |
| 0(d) like-for-like control | the same check on the 4,000 text rows already in use | 4,000 rows | **79.6%** | — (control, no bar) | arm W's new rows are **0.6 pt** behind the rows in use | 204960 |
| 0(d) the law's own question: the **8,000 NEW rows alone** | the three files above pin it to an interval: 9,480 hits of 12,000 minus the shared 4,000's hits, which the 95.1% byte-identical labels hold inside ±197 | 8,000 rows | **76.2% to 81.2%** | ≥ 70% | **PASS at both ends** | CPU, `gate0/new_rows_bound.txt` |
| 0(d) label quality, arm B | idem, trial build | 100 rows | **91.0%** | ≥ 70% | **PASS (trial size only)** | 204734 |
| 0(c) on arm B's REAL draw | the four built sets read through the real training collator at the finetune's own settings | 200 sampled rows of each of the 4 sets = 800 rows | **0** without a target, longest prompt **585** tokens, **0** over 1,024, 0 collator errors, 319–336 slots per row | 0 and 0 | **PASS** | 204973 |
| 0(d) label quality, arm B's REAL draw | the uncompressed decoder answers sampled rows from the raw pages | 100 rows | **86.0%** (a floor: several misses are wording — "0" for "0 Followers") | ≥ 70% | **PASS** | 204974 |
| pages against every evaluation set, arm B | none of the new pages may sit in an evaluation set | 4,000 training + 600 deciding + 600 repeat + 450 style-check rows (22,600 page images) vs 8 evaluation sets | **0** images confirmed by pixels, **0** exact hashes, **0** training rows and **0** evaluation rows touched, in all 32 set pairs. The hash shortlist alone flags 399 / 31 / 73 / 24 pages against one set of screenshots — every one rejected at the pixel test (same template, different page). The tool's own control on this run finds 295 of 300 planted copies | 0 confirmed matches | **PASS** | 204972 (CPU, 0 GPU-h) |
| 0(d) plumbing, arm R | 20-step smoke of the finetune | 1,280 rows | config check 0 unexpected, loss .543 → .558, 0 NaN / 0 OOM / 0 traceback | all clean | **PASS** | 204809 |
| 0(d) plumbing, arm W | 20-step smoke of the finetune | 1,280 rows | config check 0 unexpected, loss .520 → .434, 0 NaN / 0 OOM / 0 traceback, held-out loss .650 | all clean | **PASS** | 204935 |

**Label quality per source, arm W's 12,000 rows against the 4,000 already in use** (share whose stored training
answer contains the reference answer, ↑ better; bar 70%):

| source of the question | new set, 12,000 rows (%) | set in use, 4,000 rows (%) | difference (pt) |
|---|---|---|---|
| SQuAD | 89.7 | 89.2 | +0.5 |
| HotpotQA, bridge questions | 83.2 | 83.8 | −0.6 |
| HotpotQA, comparison questions | 77.9 | 74.9 | +3.0 |
| SearchQA | 77.4 | 79.2 | −1.8 |
| TriviaQA-web | 75.6 | 77.2 | −1.6 |
| NaturalQuestions | 73.7 | 75.0 | −1.3 |
| NewsQA | 62.6 | 64.0 | −1.4 |
| **all sources** | **79.0** | **79.6** | **−0.6** |

**What gate 0 means.** The measuring instrument works: it reproduces two recorded differences to the decimal,
returns exactly zero on a file compared with itself, and still sees the large known gap between an uncompressed
decoder and a compressed one. The text chunk limit is not inert — at 256 tokens it cuts 4 rows in 10 — so part (c)
has something to measure and arm R is worth its 24 GPU-hours. The 8,000 new text rows are labelled as well as
the 4,000 already in use (79.0% against 79.6%, every source within 3 pt), so if more text rows turn out not to
help, that answer cannot be blamed on worse labels. And every page arm B would train on, and every page it would be
judged on, is absent from all eight evaluation sets — so a gain on the new page types could not be a leak. Gate 0 is
closed: nothing in it blocks any arm, and it cost 1.2 of the 1.5 GPU-hours set aside for it.

---

## Table 2 — Gates C / A / B (NO GATE DECIDED YET; the cells are training)

No arm has produced an answer number. What exists is the **baseline** every gate will be read against: the text
arm (`ft_Tfull`) against the default finetune (`ft_D`), on the sets read beside the deciding ones.

| set read | n pairs | text arm ↑ (judge accuracy, share of questions) | default finetune ↑ | difference (pt, 95% CI) seed 42 | difference (pt, 95% CI) seed 43 | role |
|---|---|---|---|---|---|---|
| multi-hop text questions, 10 paragraphs (`text_hotpotqa_1500`) | 1,500 | .675 / .676 | .578 / .585 | **+9.7** [+7.6, +11.7] | **+9.1** [+6.9, +11.2] | deciding set of gates A and C |
| documents (`mm_docqa_1500_1m`) | 1,500 | .658 / .668 | .641 / .646 | +1.7 [−0.1, +3.7] | +2.2 [+0.5, +3.9] | cost guard |
| photographs (`mm_naturalqa_1500`) | 1,500 | .681 / .678 | .691 / .681 | −1.1 [−2.7, +0.6] | −0.3 [−1.9, +1.2] | cost guard |
| held-out documents (`heldout_docs_1m`) | 365 | .644 / .625 | .600 / .603 | +4.4 [+0.3, +8.2] | +2.2 [−1.4, +5.8] | reported, decides nothing |
| held-out charts (`heldout_charts_1m`) | 500 | .380 / .384 | .366 / .360 | +1.4 [−0.8, +3.8] | +2.4 [−0.4, +5.2] | reported, decides nothing |

Regime of every row: Qwen3-8B rubric judge, greedy, answer cap 512 tokens, 1,003,520 pixels per page, top-4 pages
(top-10 paragraphs on the multi-hop set), compression **8 tokens per slot, 107.7 slots per document page**.
Uncompressed decoder on the same document questions: **.824** — the gap compression still has to close is **18.3 pt**
on documents, against the owner's "good enough" bar of 2 pt. Sources: `expQ/textarm/gate0/instrument.txt`,
`expQ/textarm/gate0/adopted_reads_paired.txt` (jobs 204646 / 204647).

**Bars fixed before the cells ran** (they are not chosen after seeing a number):
- **gate A** (arm W, more text rows): ≥ **+2 pt** over the text arm with the 95% interval above 0, at **both seeds**,
  on multi-hop text questions **or** the out-of-domain text set — and no set worse than −2 pt.
- **gate C** (arm R, which change carries the gain): the **rows** carry it if arm R beats the default finetune by
  ≥ +6 pt while the text arm is within ±2 pt of arm R; the **chunk limit** carries it in the mirror case; anything
  else means both matter.
- **gate B** (arm B, new page types): ≥ **+3 pt** with the interval above 0, at both seeds, on a 600-question
  held-out set of tables, web pages, app screens and diagrams — behind an owner checkpoint, nothing trained yet.
  The law also requires a **style check**: the same held-out pages with the page collections' OWN questions, so a gain
  cannot be the question generator's style. That second version is built (job 204963) and covers **450 of the 600**
  questions — diagrams 150, web pages 150, tables 150, **app screens 0**: the screen collection stores captions, not
  questions. App screens will therefore be judged on the generated questions alone.

---

## Table 3 — the finetune sets each arm trains on

| arm | rows by source | total rows | steps = 1 epoch | text chunk limit (compressor tokens) | GPU-h budgeted | state |
|---|---|---|---|---|---|---|
| **T-full** (the baseline, trained earlier) | 20,000 document pages + 8,000 photographs + 4,000 text | 32,000 | 499 | 1,024 | — (done) | baseline of gates A and B |
| **ft_D** (the default finetune, trained earlier) | 20,000 document pages + 8,000 photographs | 28,000 | 499 | 256 | — (done) | baseline of gate C |
| **R** — the rows at the old text cut (part c) | same 32,000 as T-full | 32,000 | 499 | **256** | 24 + 2 reads | seed 42 **88% of its epoch done** (step 439 of 499, 28,096 of 31,936 rows): job 204810 hit its 15 h wall, healthy throughout, and job 205796 resumes it from its 400-step checkpoint for the last 99 steps |
| **W** — more text rows (part a) | 20,000 document pages + 8,000 photographs + **12,000** text | **40,000** | 624 | 1,024 | 30 + 4 + 3 labels | seed 42 **94% of its epoch done** (step 586 of 624, 37,504 of 40,000 rows), ~50 min left; its six-set read is already queued behind it (job 205797) |
| **B** — the missing page types (part b) | 32,000 of T-full + **4,000** on tables / web pages / screens / diagrams | 36,000 | 563 | 1,024 | 27 + 4 + 3 labels | behind the owner checkpoint, not started |
| **S** — same-size twin of whichever arm passes | the winner's new rows, document-page rows removed to keep 32,000 | 32,000 | 499 | 1,024 | 24 + 4 | only if an arm passes |

**Spend so far: about 33 GPU-hours of the 120 budgeted** — the two baseline reads 2.4, gate 0 itself 1.2 (two
20-step smokes, one crashed check, two label checks), teacher labelling of the 12,000 text rows 1.53 (out of arm W's
own 3-hour label allowance), arm R seed 42 15.0 (its full 15 h wall, 88% of the epoch) and arm W seed 42 about 13.0
so far. Committed and not yet spent: arm R's last 99 steps about 2.6, arm W's last 38 steps about 0.8, arm W's
six-set read about 2.2. Every CPU check cost zero GPU time. **The projection is over budget and goes to the owner at
the arm-B checkpoint**: at these rates round 1 lands near 71 GPU-h against the 62 the law set aside, and round 2's 58
would take the campaign past 120.

---

## Operational note worth keeping

**The same recipe, on the same machine, runs at two different speeds — so never price a recipe from one measurement.**
Arm R's seed-42 cell (one job, one node, one data stream, never restarted) took **120 to 148 seconds per training step
over its first 320 steps and 86 to 94 seconds over its last 120**, ending at exactly the speed of the earlier baseline
finetune (86). Two earlier explanations are therefore withdrawn: it is not the machine (two of our jobs on one node
differed 1.67× in the same minutes) and it is not the recipe (one cell shows the whole range on its own). The most
likely cause is competition for the node's processors from other jobs — that account ran 3 to 5 small jobs of other
projects on the same node all night, and the monitor reported this job's GPU idle only during the slow phase — but
that is consistent with the data, not proven, and chasing it further costs GPU time the campaign would rather spend on
its question. A 20-step smoke's progress bar is no guide either: at its second step it read 137 s/step where the run
settled at 79, because that figure is a running average inflated by a 220-second first step.

**What follows operationally:** ask for wall-clock time from the *slowest* speed that arm's own full run has shown, not
its average and never a smoke. The downside of guessing low is small — a run that overruns restarts from its last
100-step checkpoint, losing at most about 100 steps — and the relaunch is sized for the steps that remain (arm R's
resume asked 6 hours for 99 steps, not 15 for 499).
