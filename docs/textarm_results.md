# Campaign textarm — widening the question finetune (results)

**Last rewritten 2026-12-26 01:55 (wake 11): gate C and gate A hold at seed 42 only (both seed-43 finetunes are
past half an epoch); arm B's precondition read is in — table 2d. **The owner answered the budget question on
2026-12-26: the 120 GPU-hour budget stands, arm B runs, arm S is dropped, the job counter is raised to 34.**
Rewritten whole each time a gate decides — never appended.**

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

## Table 1 — Gate 0, feasibility (PASS on every check run; CLOSED for arms R and W, 1.2 GPU-h of the 1.5 budgeted.
Arm B still owes two of them: the teacher labels for its 4,000 training rows, running now as job 206036, and its
20-step smoke, which waits for a free training slot — both are the last two rows of the table)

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
| 0(d) training labels, arm B | the teacher (uncompressed decoder) writes the training answer of every new page-type row, into `data/textarm_pagetype_ft_4k_teacher` | 4,000 rows | **running** (submitted 2026-12-25 20:25, `--time 2:00:00` from 1.09 s/row measured on job 204974) | the set builds, and its labels already pass 86.0% on a 100-row sample | **open** | 206036 |
| 0(d) plumbing, arm B | 20-step smoke of the finetune | 1,280 rows | **not run** — two finetunes are in flight, which is the campaign's limit, so no training slot is free | config check 0 unexpected, loss finite, 0 NaN, no OOM | **owed before arm B trains** | — |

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

## Table 2a — Gate C: which of the text arm's two changes carries its gain? (SEED 42 ONLY, seed 43 running)

The earlier "text arm" changed two things at once against the default finetune: it added 4,000 text question rows
**and** it raised the limit on how much of one text document is compressed, from 256 to 1,024 compressor tokens.
Arm R keeps the 4,000 rows and puts the limit back at 256, so the two changes can be read apart.

All rows: Qwen3-8B rubric judge, greedy, answer cap 512 tokens, paired per question, n 1,500, seed 42.

| set | what the comparison isolates | judge accuracy ↑ (%, share of questions answered) | difference (pt ↑, 95% CI) | McNemar p | won / lost | inside its gate bar? |
|---|---|---|---|---|---|---|
| multi-hop text, 10 paragraphs | **the 4,000 text rows alone** (arm R − default finetune, both at the 256 limit) | 66.3 vs 57.8 | **+8.5** [+6.5, +10.6] | .000 | 187 / 59 | **yes** — bar for "the rows carry it" is ≥ +6 pt with the interval above 0 |
| multi-hop text, 10 paragraphs | **the chunk limit alone** (text arm − arm R, both with the 4,000 rows) | 67.5 vs 66.3 | **+1.1** [−0.3, +2.6] | .168 | 76 / 59 | **yes** — bar is inside ±2 pt |
| multi-hop text, 10 paragraphs | both changes together (the recorded result, for the arithmetic) | 67.5 vs 57.8 | **+9.7** [+7.6, +11.7] | .000 | 204 / 59 | — |
| out-of-domain text (6 sources) | the 4,000 text rows alone | 72.6 vs 71.2 | +1.4 [−0.4, +3.1] | .137 | 101 / 80 | no bar met: the whole effect on this set is too small to split |
| out-of-domain text (6 sources) | the chunk limit alone | 73.5 vs 72.6 | +0.9 [−0.8, +2.5] | .329 | 82 / 69 | idem |
| out-of-domain text (6 sources) | both changes together | 73.5 vs 71.2 | +2.3 [+0.6, +3.9] | .014 | 107 / 73 | — |

**A second difference, listed as the law requires.** Arm R and the default finetune do not differ only in their
rows: 32,000 rows against 28,000 at the same batch means **499 optimizer steps against 437**, so arm R also trains
14% longer. The campaign cannot separate "the 4,000 text rows" from "4,000 more rows of any kind" with this pair —
that is exactly what arm S (the same-size twin) was budgeted to do, and it is the arm now proposed for dropping.

**Reading, at one seed and therefore provisional.** On multi-hop text questions the two pieces add up exactly
(+8.5 and +1.1 against a recorded +9.7), and **the rows carry 88% of the gain**. Raising the chunk limit from 256
to 1,024 buys +1.1 pt and its interval crosses zero. On the out-of-domain text set the whole effect is only
+2.3 pt, which splits into +1.4 (rows) and +0.9 (limit) — neither large enough to attribute. Seed 43 (job 205959)
must replicate this before gate C is called; the law makes no claim on one seed.

**A prediction written before the cells, now resolved.** The law predicted the rows would carry the multi-hop gain
*because the 256-token cut never touches those paragraphs* — the direction is right and the reason is wrong: the
cut does touch 341 of HotpotQA's 2,000 rows (gate 0(b), job 204721). It costs them only 2.9% of their tokens, and
that is what the +1.1 pt measures. The law also predicted the limit would carry the out-of-domain set's +1 to +2 pt;
measured, the limit carries +0.9 of its +2.3 and the rows +1.4, with neither separable.

**The practical consequence, if seed 43 agrees:** future finetunes should buy text **rows**. Raising the text chunk
limit is nearly free to leave at 256 — which also means a cheaper training step, since 41.4% of text rows are cut
there.

---

## Table 2b — Gate A: do 12,000 text rows buy more than 4,000? (SEED 42 ONLY, seed 43 running)

Arm W is the text arm with its text rows tripled, 4,000 → 12,000 (total 32,000 → 40,000 rows). Baseline: the text
arm at the same seed. n 1,500 paired per set except where stated; seed 42.

| set read | role | n pairs | arm W ↑ (%) | text arm baseline ↑ (%) | difference (pt ↑, 95% CI) | McNemar p | won / lost | difference to the default finetune (pt ↑) | uncompressed decoder ↑ (%) | gap to uncompressed (pt ↓, 2-pt bar) | mean answer length (characters) | answers over 1,200 characters ↓ (health, cap 512 tokens) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi-hop text, 10 paragraphs | **deciding** | 1,500 | **70.7** | 67.5 | **+3.3** [+1.3, +5.2] | **.001** | 138 / 89 | +12.9 | 81.2 | **10.5** | 44 | 0 |
| out-of-domain text (6 sources) | **deciding** | 1,500 | 74.6 | 73.5 | +1.1 [−0.7, +2.9] | .252 | 106 / 89 | +3.4 | 80.7 | **6.1** | 38 | 0 |
| documents | cost guard (bar ≥ −2 pt, or interval not wholly below 0) | 1,500 | 64.4 | 65.8 | −1.4 [−3.3, +0.3] | .156 | 89 / 110 | +0.3 | 82.4 | **18.0** | 15 | 0 |
| photographs | cost guard | 1,500 | 68.3 | 68.1 | +0.3 [−1.3, +1.8] | .800 | 72 / 68 | −0.8 | 70.7 | 2.4 | 34 | 0 |
| held-out documents | reported, decides nothing | 365 | 60.5 | 64.4 | −3.8 [−8.2, +0.3] | .087 | 22 / 36 | — | — | — | 11 | 0 |
| held-out charts | reported, decides nothing | 500 | 36.6 | 38.0 | −1.4 [−4.0, +1.4] | .392 | 21 / 28 | — | — | — | 20 | 0 |

Compression in every row: **8 tokens per slot**. Measured slots per question: 53.3 on the out-of-domain text set,
177.3 on the multi-hop set (10 paragraphs), 430.7 on documents = **107.7 slots per document page**. Arm R and arm W
are read at identical slot counts — the chunk limit is a training-time factor only.

**Reading, at one seed and therefore provisional.** Arm W **clears gate A's bar on multi-hop text questions**
(+3.3 pt, interval above 0, bar ≥ +2 pt) and the bar needs only one of the two text sets. The cost guard holds:
documents −1.4 pt and photographs +0.3 pt, neither below −2 pt, neither interval wholly below 0. Against the
*default* finetune — the recipe a new chain would actually replace — arm W is **+12.9 pt** on multi-hop text and
**flat** on documents (+0.3) and photographs (−0.8). The gain is entirely in **bridge** questions (+4.2 pt,
n 1,197); comparison questions are unchanged (−0.3 pt, n 303).

**One thing to watch:** held-out documents are 3.8 pt lower, the largest negative in the table. It decides nothing
by law (n 365, interval [−8.2, +0.3] crosses zero) but it is the only set where arm W might be paying for its text
rows. Seed 43 will say whether it repeats.

**Still 10.5 pt from uncompressed** on multi-hop text and **18.0 pt on documents**, against the owner's "good
enough" bar of 2 pt. More text rows narrow the text gap; they do not close it.

---

## Table 2c — the baseline every gate is read against, and the bars

The text arm (`ft_Tfull`) against the default finetune (`ft_D`), both seeds, on the sets read beside the deciding
ones — the adopted reads, jobs 204646 / 204647 (`expQ/textarm/gate0/adopted_reads_paired.txt`):

| set read | n pairs | text arm ↑ (%) s42 / s43 | default finetune ↑ (%) s42 / s43 | difference (pt ↑, 95% CI) s42 | difference (pt ↑, 95% CI) s43 | role |
|---|---|---|---|---|---|---|
| multi-hop text, 10 paragraphs | 1,500 | 67.5 / 67.6 | 57.8 / 58.5 | **+9.7** [+7.6, +11.7] | **+9.1** [+6.9, +11.2] | deciding set of gates A and C |
| documents | 1,500 | 65.8 / 66.8 | 64.1 / 64.6 | +1.7 [−0.1, +3.7] | +2.2 [+0.5, +3.9] | cost guard |
| photographs | 1,500 | 68.1 / 67.8 | 69.1 / 68.1 | −1.1 [−2.7, +0.6] | −0.3 [−1.9, +1.2] | cost guard |
| held-out documents | 365 | 64.4 / 62.5 | 60.0 / 60.3 | +4.4 [+0.3, +8.2] | +2.2 [−1.4, +5.8] | reported, decides nothing |
| held-out charts | 500 | 38.0 / 38.4 | 36.6 / 36.0 | +1.4 [−0.8, +3.8] | +2.4 [−0.4, +5.2] | reported, decides nothing |

**Bars fixed before the cells ran** (they are not chosen after seeing a number):
- **gate A** (arm W, more text rows): ≥ **+2 pt** over the text arm with the 95% interval above 0, at **both
  seeds**, on multi-hop text questions **or** the out-of-domain text set — and no set worse than −2 pt.
  *Seed 42 clears it on multi-hop text (+3.3 pt). Seed 43 running.*
- **gate C** (arm R, which change carries the gain): the **rows** carry it if arm R beats the default finetune by
  ≥ +6 pt with the interval above 0 while the text arm is within ±2 pt of arm R; the **chunk limit** carries it in
  the mirror case; anything else means both matter. *Seed 42 says the rows (+8.5 vs +1.1). Seed 43 running.*
- **gate B** (arm B, new page types): ≥ **+3 pt** with the interval above 0, at both seeds, on a 600-question
  held-out set of tables, web pages, app screens and diagrams. The owner authorised arm B on 2026-12-26 and its
  seed-42 finetune is queued; **this bar is the one open question** — at 600 questions it is inside the noise
  (table 2e), and a replacement is with the owner.
  *Its precondition is now measured and PASSES at both seeds on both versions of the set (table 2d).*
  The law also requires a **style check**: the same held-out pages with the page collections' OWN questions, so a
  gain cannot be the question generator's style. That second version is built (job 204963) and covers **450 of the
  600** questions — diagrams 150, web pages 150, tables 150, **app screens 0**: the screen collection stores
  captions, not questions. App screens would be judged on the generated questions alone.

---

## Table 2d — Arm B's precondition: can the new page-type set detect a training gain at all? (PASS, 1.07 GPU-h)

Before spending 34 GPU-hours training arm B, the law asks one question of its deciding set: **does an uncompressed
decoder, reading the same pages as raw images, beat the compressed model on these questions by at least 10 points?**
If it does not, the set has no room for a training gain to show and arm B is not trained. Three reads of the same
two sets, same settings (answer cap 512 tokens, 1,003,520 pixels per page, 4 pages per question, Qwen3-8B rubric
judge): the text arm at seed 42, at seed 43, and the uncompressed decoder.

| set | n pairs | text arm ↑ (%) seed 42 | text arm ↑ (%) seed 43 | uncompressed decoder ↑ (%) | headroom = uncompressed − text arm (pt ↑, 95% CI) seed 42 | the same, seed 43 | bar | verdict |
|---|---|---|---|---|---|---|---|---|
| held-out page types, generated questions (**the deciding set**) | 600 | 69.2 | 66.2 | **91.7** | **+22.5** [+18.8, +26.3], p .000 | **+25.5** [+21.8, +29.3], p .000 | ≥ +10 pt at both seeds | **PASS** |
| the same 600 pages, the collections' own questions (**the style check**) | 450 | 63.6 | 63.8 | **78.2** | **+14.7** [+10.2, +18.9], p .000 | **+14.4** [+10.2, +18.7], p .000 | ≥ +10 pt at both seeds | **PASS** |

**Where the headroom is, by page type** (generated questions, n per type; uncompressed decoder minus the text arm,
seed 42 / seed 43, in points):

| page type | n | text arm ↑ (%) s42 / s43 | uncompressed ↑ (%) | headroom (pt) s42 / s43 | room for a training gain? |
|---|---|---|---|---|---|
| tables — financial reports (FinQA) | 33 | 45.5 / 48.5 | 93.9 | **+48.5 / +45.5** | the most of any type |
| tables — hierarchical (HiTab) | 86 | 45.3 / 34.9 | 90.7 | **+45.3 / +55.8** | idem |
| tables — finance + text (TAT-QA) | 31 | 48.4 / 51.6 | 93.5 | **+45.2 / +41.9** | idem |
| web pages (VisualMRC) | 150 | 65.3 / 63.3 | 88.7 | **+23.3 / +25.3** | yes |
| diagrams (AI2D) | 150 | 71.3 / 70.0 | 90.7 | **+19.3 / +20.7** | yes |
| app screens (Screen2Words) | 150 | 94.0 / 90.0 | 95.3 | **+1.3 / +5.3** | **almost none — already saturated** |

**What this means, in plain words.** The set can measure what arm B is meant to move: compressing these pages
costs 22 to 26 points of accuracy, and the second version of the set — the same pages asked with the page
collections' own questions instead of generated ones — recovers the same positive (+14 points), so the gap is not
an artefact of how the questions were written. **Tables are where compression hurts most**: the model answers
fewer than half the table questions it answers when it reads the page raw. App screens are the opposite — the
compressed model already scores 90 to 94% there, so those 150 questions can contribute almost nothing to a gain
and the law's +3 pt bar effectively rests on tables, web pages and diagrams. One caveat on the style-check
version: on financial-report tables the *uncompressed* decoder itself only reaches 27.3%, so those 33 questions
measure little for anyone.

Health of all three reads: every row judged (600/600 and 450/450 each), `judge_unparseable` 0, no `exceeds` in any
log, 0 of 3,150 answers over 1,200 characters. Jobs 205960 / 205961 / 205962, 0.40 + 0.39 + 0.28 = **1.07 GPU-h**
of the 1.5 the recommendation asked for. Numbers re-derivable from `expQ/textarm/gate_b/precondition.txt`.

---

## Table 2e — Are the bars themselves sound? (bar audit, owner REQUEST 2026-12-26; no GPU-hours)

The owner's instruction, 2026-12-25: *"the bar threshold is often too high: you need to have a look at the
literature whenever possible to fix it."* Every bar of this law that is not yet judged, against what published work
gains for that kind of change, what this project has measured at two seeds, and the noise at the number's own n.

| bar, as written | questions per seed | 95% interval half-width of a difference (pt) | published gain for this kind of change (paper, where) | measured here at two seeds (pt, documents unless stated) | verdict of the audit |
|---|---|---|---|---|---|
| **gate B** — +3 pt with the interval above 0 at **both** seeds, held-out page-type set | 600 | **±2.8 measured** model-vs-model, and the **same recipe at two seeds differs by +3.0 pt [+0.2, +5.8]** on this set (49 won / 31 lost, McNemar p .057, job 206329, 0 GPU-h); ±3.7 compressed-vs-uncompressed | LayoutLLM 2404.05225 **+1.96** on DocVQA (layout-aware SFT, its ablation table); DocR1 **+4.5 / +7.3** on TATDoc / MultiChartQA but with an RL reward and a format change; DocSkill 2610.36759 4.5–11.2 for removing whole agent skills — all single runs, no seed replicate, no paired interval | rebuild (fp32 stage-2 weights) **+3.3 / +2.1**; qv (questions + values) **+2.6 / +0.7**; this campaign's text arm vs the default finetune **+1.7 / +2.2**; firstshot (a whole new 160k-row stage 2) **−0.9 / 0.0**. No training change in this project has cleared +3 pt at both seeds | **BAR TOO HIGH — pure seed noise reproduces it.** The written +3.0 and the interval clause's +2.9 are the same number twice, at each of two seeds: a true +3 passes ≈ 25% of the time, a true +4 ≈ 55%, a true +5 ≈ 80%. One owner question, recommendation = the owner's own 2026-12-24 mark (pooled two seeds ≥ +2 pt, both positive), 0 GPU-h |
| **gate A** — +2 pt with the interval above 0 at both seeds, multi-hop text **or** out-of-domain text | 1,500 | ±2.0 (multi-hop), ±1.1 to ±1.7 (out-of-domain) | RAFT 2403.10131 **+9.7** on HotpotQA (25.62 → 35.28) from a label-format change; compression recipe knobs 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152) | the first 4,000 text rows bought **+9.7 / +9.1** on multi-hop text; tripling them gives **+3.3** at seed 42 | **SOUND, unchanged.** The bar is at the interval half-width and far below what the change gains; seed 42 already cleared it |
| **gate C** — rows carry it at ≥ +6 pt with the interval above 0 while the other difference stays inside ±2 pt | 1,500 | ±2.0 | an attribution rule between two measured differences, not a pass mark | seed 42 separated them cleanly, **+8.5** vs **+1.1** | **SOUND, unchanged.** +6 and ±2 are three half-widths apart |

Also audited, nothing asked: the four cost guards are guards with an interval clause (a strict −2 pt on photographs
could never be met — their finetune seed floor is 1.5 / 3.3 pt); gate 0's 70% label bar is judged and passed (79.0 /
79.6 / 86.0%); arm B's 20-step test has pass conditions, not a score bar; the campaign's headline target (+3 pt on
documents at both seeds) decides nothing here, because no gate reads documents as a deciding set.

Noise sources: per-seed standard error 1.0 pt at 1,500 questions and 0.77 pooled (`docs/eval_power_proposal.md`
§1); **1.5 pt per seed measured at 600 questions** on gate B's own set this wake (job 206329,
`expQ/textarm/cpu_206329.out`), i.e. 1.2 pt pooled over two seeds. The compressed-vs-uncompressed figures on the
same set are re-derivable from `expQ/textarm/gate_b/precondition.txt` (jobs 205960 / 205961 / 205962).

One structural point worth keeping, because it is not about this campaign: a pass mark of the form *"the point
estimate clears +X at both seeds"* passes a change truly worth exactly +X about **one time in four at any test
size** — each seed's estimate falls below its own true value half the time. Making the test bigger does not fix it;
pooling the two seeds, or setting the bar below the effect being hunted, does.

---

## Table 3 — the finetune sets each arm trains on

| arm | rows by source | total rows | steps = 1 epoch | text chunk limit (compressor tokens) | GPU-h budgeted | state 2026-12-26 01:50 |
|---|---|---|---|---|---|---|
| **T-full** (the text arm, trained earlier) | 20,000 document pages + 8,000 photographs + 4,000 text | 32,000 | 499 | 1,024 | — (done) | baseline of gates A and B |
| **ft_D** (the default finetune, trained earlier) | 20,000 document pages + 8,000 photographs | 28,000 | 437 | 256 | — (done) | baseline of gate C |
| **R** — the rows at the old text cut (part c) | same 32,000 as T-full | 32,000 | 499 | **256** | 26 | **seed 42 done** (31,936 rows = 1 epoch, 18.3 GPU-h over two jobs, read in table 2a); **seed 43 running** (job 205959, 212 of 499 steps = 13,568 of 31,936 rows, ends ≈ 12:20 on 2026-12-26; its read 205969 is chained behind it) |
| **W** — more text rows (part a) | 20,000 document pages + 8,000 photographs + **12,000** text | **40,000** | 624 | 1,024 | 34 | **seed 42 done** (39,936 rows = 1 epoch, 13.8 GPU-h, read in table 2b); **seed 43 running** (job 205957, 344 of 624 steps = 22,016 of 40,000 rows, ends ≈ 07:25 on 2026-12-26; its six-set read is chained as 205958) |
| **B** — the missing page types (part b) | 32,000 of T-full + **4,000** on tables / web pages / screens / diagrams (1,000 each) | 36,000 | 563 | 1,024 | 34 | **AUTHORISED by the owner, 2026-12-26** — every check passes, its precondition passes (table 2d), and its 4,000 teacher training answers are written (job 206036, 0.61 GPU-h). Its 20-step start-up test is queued (job 206202), held until a training slot frees at ~07:40, and **seed 42's full finetune is already chained behind it** (job 206259, `--dependency afterok:206202`, 563 steps, `--time` 29 h): a failed start-up test blocks it. Seed 43 waits for seed 42's read, as the law's seed order requires |
| **S** — same-size twin of whichever arm passes | the winner's new rows, document-page rows removed to keep 32,000 | 32,000 | 499 | 1,024 | 28 | **DROPPED by the owner, 2026-12-26** — its question (is a gain the new rows' content, or merely more rows?) is parked, not answered |

**Spend: about 41.9 GPU-hours of the 120 budgeted, with another 34 running.** Done: baseline reads 2.4, gate 0
1.2 (which already contains the two 20-step smokes, 1.1 — an earlier version of this line counted them twice and
read 42.4), teacher labelling for arm W 1.5, arm R seed 42 18.3 (15.0 + a 3.3 h resume), arm W seed 42 13.8, the
two seed-42 reads 3.0, arm B's precondition read 1.1, arm B's teacher labelling 0.6 (job 206036: it asked 2 h and
used 37 min). Running: arm R seed 43 ≈ 17.6 (212 of 499 steps at 01:46), arm W seed 43 ≈ 13.0 (344 of 624), arm W's
seed-43 read ≈ 2, arm R's seed-43 read ≈ 1, arm B's 20-step start-up test ≈ 0.5, arm B seed 42's finetune ≈ 13.5 (queued
behind that test, 563 steps). **Still to come: arm B seed 43 ≈ 13.5 and the two arm-B reads ≈ 3, so the campaign
projects to about 106 GPU-hours of the 120** (about 138 had arm S run too, which is why it was dropped).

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
