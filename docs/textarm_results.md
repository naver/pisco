# Campaign textarm — widening the question finetune (results)

**Last rewritten 2026-12-28 02:50 (wake 20) — THE CAMPAIGN IS FINISHED. The last read is in and table 4 carries
the answer the owner asked for: on the 5,000 questions that decide documents in this project, tripling the question
finetune's text rows (4,000 → 12,000; 32,000 → 40,000 rows in all) costs 0.45 points of judge accuracy pooled over
two training seeds, interval −1.1 to +0.3 points — one seed −0.9, the other level. Infographics, the source the
owner asked to see apart, are NOT where the cost sits: −0.21 points, the smallest of the three page types; the
−3.0-point reading from the smaller 1,500-question set does not reproduce. Against +2.9 points pooled on multi-hop
text, the document cost is about a sixth of the gain and does not separate from noise. Nothing is waiting for the
owner; only he switches the set on.** The two questions he answered on 2026-12-27 23:09 ("do as recommended") stay
recorded below: (1) **Gate B's pass mark** is now the one he adopted on 2026-12-24 for documents: the two seeds
**pooled at least +2 points, both seeds positive** (table 2e). Gate B's verdict is unchanged — it fails the style
check, which no bar touches. (2) **Arm W's row set — 12,000 text rows, 40,000 in all — is ADOPTED as the default
finetune set of the next training chains**, conditional on the read that is now done (table 4).

**Wake 17 (2026-12-27 16:40). GATE B IS DECIDED AT BOTH SEEDS AND IT DOES NOT PASS — table 2f:
adding 4,000 question rows on tables, web pages, app screens and diagrams raises the held-out page-type set by
+2.0 points at one seed and +4.2 at the other (+3.1 pooled, interval +0.9 to +5.2), but on the SAME 600 pages with
the page collections' OWN questions it raises nothing at either seed (+0.7 and −0.4, +0.1 pooled). The law
(`CAMPAIGN.md:51`) requires the two versions of the set to agree in sign at both seeds; at seed 43 they do not, so
gate B fails — and it fails identically under both candidate pass marks, so the open owner question about that
mark (table 2e) no longer changes the verdict.** The cost guards all pass: these rows cost nothing anywhere.
Gate C is decided at both seeds (table 2a: the 4,000 text rows carry the text arm's gain) and gate A is decided at
both seeds and passes (table 2b). **All three gates are now read at both seeds and the campaign's science is
finished.**

Rewritten whole each time a gate moves — never appended.

## What this campaign asks, in plain words

PISCO's last training stage ("the question finetune", stage 3) teaches the model to answer questions about
compressed documents. Today that stage is fed **20,000 rows of document pages and 8,000 rows of photographs, and
nothing else** — no plain text, no tables, no web pages, no app screens, no diagrams, no slides
(`expQ/evalcheck/stage_data.json`, job 204690). One earlier change already added 4,000 text questions and bought
**+9.7 / +9.1 points** of accuracy on multi-hop text questions. The campaign asks three things:

| part | question | what decides it | where it stands |
|---|---|---|---|
| (a) | more text rows — does 12,000 buy more than 4,000? | arm **W**, judge accuracy on two text question sets | **ANSWERED: yes on text, nothing on documents** (table 2b) |
| (b) | questions on the page types the stage lacks (tables, web pages, app screens, diagrams) — do they raise anything? | arm **B**, judge accuracy on a 600-question held-out set of those page types | **ANSWERED AT BOTH SEEDS: only on questions written by the same generator as the training rows (+3.1 pt pooled); nothing on the collections' own questions about the same pages (+0.1 pt pooled). Gate B fails its style check** (table 2f) |
| (c) | the text arm changed TWO things at once (4,000 rows **and** the text chunk limit 256 → 1,024) — which one carries the gain? | arm **R**, the rows without the limit change | **ANSWERED AT BOTH SEEDS: the rows carry it** (table 2a) |

"Judge accuracy" = the share of questions a local Qwen3-8B judge marks answered, reading a rubric; 1 point (pt) =
1% of questions. Every number is **paired per question** against a named baseline, at **two training seeds**.

---

## Table 1 — Gate 0, feasibility (PASS on every check run; CLOSED for all three arms, 1.8 GPU-h of the 1.5 budgeted)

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
| 0(d) training labels, arm B | the teacher (uncompressed decoder) writes the training answer of every new page-type row, into `data/textarm_pagetype_ft_4k_teacher` | 4,000 rows | **4,000 of 4,000 written**, one column of each, 00:36:51 = **0.61 GPU-h** (it asked 2 h) | the set builds, and its labels already pass 86.0% on a 100-row sample | **PASS** | 206036 |
| 0(d) plumbing, arm B | 20-step smoke of the finetune | 1,280 rows | config check **7 difference(s), 0 unexpected** (the 7th is the smoke's own `max_steps`), loss .518 → .480, grad norm .21–.29, 0 NaN / 0 OOM / 0 traceback, **83.6 s/step** at step 20 | config check 0 unexpected, loss finite, 0 NaN, no OOM | **PASS — arm B may train** | 206202 |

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
closed for all three arms: nothing in it blocks any arm.

---

## Table 2a — Gate C: which of the text arm's two changes carries its gain? **DECIDED AT BOTH SEEDS — THE ROWS CARRY IT**

The earlier "text arm" changed two things at once against the default finetune: it added 4,000 text question rows
**and** it raised the limit on how much of one text document is compressed, from 256 to 1,024 compressor tokens.
Arm R keeps the 4,000 rows and puts the limit back at 256, so the two changes can be read apart.

All rows: Qwen3-8B rubric judge, greedy, answer cap 512 tokens, paired per question, n 1,500 per seed (3,000 for
the pooled column). Compression rate throughout: 8 tokens per slot, 53.3 slots per text passage.

| set | what the comparison isolates | seed | judge accuracy ↑ (%, share of questions answered) | baseline ↑ (%) | difference (pt ↑, 95% CI) | McNemar p | won / lost | pooled over both seeds (pt ↑, 95% CI, n 3,000) | inside its gate bar? |
|---|---|---|---|---|---|---|---|---|---|
| multi-hop text, 10 paragraphs | **the 4,000 text rows alone** (arm R − default finetune, both at the 256 limit) | 42 | 66.3 | 57.8 | **+8.5** [+6.5, +10.6] | .000 | 187 / 59 | **+8.5** [+7.0, +10.0] p .000, 384 / 129 | **YES** — bar for "the rows carry it" is ≥ +6 pt with the interval above 0 at both seeds |
| multi-hop text, 10 paragraphs | idem | 43 | 66.9 | 58.5 | **+8.5** [+6.5, +10.5] | .000 | 197 / 70 | ″ | **YES** |
| multi-hop text, 10 paragraphs | **the chunk limit alone** (text arm − arm R, both with the 4,000 rows) | 42 | 67.5 | 66.3 | **+1.1** [−0.3, +2.6] | .168 | 76 / 59 | **+0.9** [−0.2, +2.0] p .134, 164 / 137 | **YES** — bar is inside ±2 pt at both seeds |
| multi-hop text, 10 paragraphs | idem | 43 | 67.6 | 66.9 | **+0.7** [−1.1, +2.2] | .485 | 88 / 78 | ″ | **YES** |
| multi-hop text, 10 paragraphs | both changes together (the recorded result, for the arithmetic) | 42 / 43 | 67.5 / 67.6 | 57.8 / 58.5 | +9.7 / +9.1 | .000 | 204 / 59 and 202 / 65 | — | — |
| out-of-domain text (6 sources) | the 4,000 text rows alone | 42 | 72.6 | 71.2 | +1.4 [−0.4, +3.1] | .137 | 101 / 80 | +1.3 [+0.0, +2.5] p .048, 204 / 165 | no bar met: the whole effect on this set is too small to split |
| out-of-domain text (6 sources) | idem | 43 | 72.7 | 71.5 | +1.2 [−0.7, +3.0] | .215 | 103 / 85 | ″ | idem |
| out-of-domain text (6 sources) | the chunk limit alone | 42 | 73.5 | 72.6 | +0.9 [−0.8, +2.5] | .329 | 82 / 69 | +0.3 [−0.9, +1.5] p .612, 162 / 152 | idem |
| out-of-domain text (6 sources) | idem | 43 | 72.5 | 72.7 | −0.2 [−1.9, +1.5] | .876 | 80 / 83 | ″ | idem |
| out-of-domain text (6 sources) | both changes together | 42 / 43 | 73.5 / 72.5 | 71.2 / 71.5 | +2.3 / +1.0 | .014 / .284 | — | — | — |

**Where the multi-hop gain sits inside the set:** it is a bridge-question effect. The rows buy **+9.9 pt (seed 42) /
+11.1 pt (seed 43)** on the 1,197 bridge questions (two documents must be joined) and **+3.0 / −2.0 pt** on the 303
comparison questions; pooled, bridge **+10.5 pt** [+8.9, +12.2] against comparison **+0.5 pt** [−2.0, +3.0]. The
chunk limit moves neither (bridge +1.2 pt pooled, comparison −0.3).

**Mean answer length, reported beside as the law requires.** Arm R writes **40.4 characters** on multi-hop text and
35.3 on out-of-domain text; the default finetune writes **24.2 / 24.2** and the text arm 49.5 / 41.2. So arm R's
+8.5 pt comes with longer answers than its baseline — the number is reported beside that fact, not corrected for it.
(The judge reads a rubric, not length; and the same judge gave arm W a gain while arm W wrote *shorter* answers than
its baseline, so length does not simply track the score.)

**A second difference, listed as the law requires.** Arm R and the default finetune do not differ only in their
rows: 32,000 rows against 28,000 at the same batch means **499 optimizer steps against 437**, so arm R also trains
14% longer. The campaign cannot separate "the 4,000 text rows" from "4,000 more rows of any kind" with this pair —
that is exactly what arm S (the same-size twin) was budgeted to do, and the owner dropped arm S on 2026-12-26, so
that follow-up is parked, not answered.

**Reading, at both seeds.** On multi-hop text the two pieces add up (+8.5 and +1.1 against the recorded +9.7 at
seed 42; +8.5 and +0.7 against +9.1 at seed 43), and **the rows carry 88% / 93% of the gain**. Both of the law's
pre-written conditions hold at both seeds, so gate C is decided: **the 4,000 text rows carry the text arm's gain;
raising the text chunk limit from 256 to 1,024 carries nothing this evaluation can see.** On the out-of-domain text
set the whole effect is only +2.3 / +1.0 pt and neither piece is separable from noise.

**A prediction written before the cells, now fully resolved.** The law predicted the rows would carry the multi-hop
gain *because the 256-token cut never touches those paragraphs* — the direction is right, the reason is wrong: the
cut does touch 341 of the multi-hop set's 2,000 training rows (gate 0(b), job 204721). The law also predicted the
limit would carry the out-of-domain set's +1 to +2 pt; measured, it carries +0.9 (seed 42) and −0.2 (seed 43).

**The most useful thing this gate found, in plain words: cutting most of a text document away costs almost no
answers.** 41.4% of the 4,000 text training rows are cut at the 256-token limit, and the out-of-domain sources lose
**59 to 71% of their tokens** there (gate 0(b)). Giving all of that text back — the 1,024 limit — buys **+0.9 pt
pooled** on multi-hop text and **+0.3 pt pooled** out of domain. So the limit is far from inert on the *input* and
near-inert on the *answers*.

**The practical consequence:** future finetunes should buy text **rows**. Leaving the text chunk limit at 256 is
nearly free, and it makes each training step cheaper, since 41.4% of text rows are shortened there.

---

## Table 2b — Gate A: do 12,000 text rows buy more than 4,000? **DECIDED AT BOTH SEEDS — PASS**

Arm W is the text arm with its text rows tripled, 4,000 → 12,000 (total 32,000 → 40,000 rows). Baseline: the text
arm (`ft_Tfull`) at the **same** seed. Qwen3-8B rubric judge, greedy, answer cap 512 tokens, paired per question.
Jobs 205797 (seed 42) and 205958 (seed 43); artefacts `expQ/textarm/gate_a/armW_s4{2,3}_vs_Tfull.txt`,
`armW_pooled_vs_Tfull.txt`, `armW_s4{2,3}_vs_ftD.txt`.

| set read | role | n pairs per seed | arm W ↑ (%) s42 / s43 | text-arm baseline ↑ (%) s42 / s43 | difference (pt ↑, 95% CI) s42 | difference (pt ↑, 95% CI) s43 | McNemar p s42 / s43 | won / lost s42 / s43 | **two seeds pooled** (pt ↑, 95% CI; n 3,000; reported, no bar in this law) | difference to the default finetune `ft_D` (pt ↑) s42 / s43 | uncompressed decoder ↑ (%) | gap to uncompressed (pt ↓, 2-pt bar) s42 / s43 | mean answer length (characters) s42 / s43 | answers over 1,200 characters ↓ (health, cap 512 tokens) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi-hop text, 10 paragraphs | **deciding** | 1,500 | **70.7 / 70.1** | 67.5 / 67.6 | **+3.3** [+1.3, +5.2] | **+2.5** [+0.9, +4.3] | .001 / .005 | 138 / 89 · 106 / 68 | **+2.9** [+1.6, +4.2], p .000, 244 / 157 | **+12.9 / +11.7** | 81.2 | 10.5 / 11.1 | 44.4 / 45.9 | 0 / 1 |
| out-of-domain text (6 sources) | **deciding** | 1,500 | 74.6 / 74.6 | 73.5 / 72.5 | +1.1 [−0.7, +2.9] | **+2.1** [+0.6, +3.6] | .252 / .006 | 106 / 89 · 79 / 47 | **+1.6** [+0.5, +2.8], p .007, 185 / 136 | +3.4 / +3.1 | 80.7 | 6.1 / 6.1 | 37.6 / 37.2 | 0 / 0 |
| documents | cost guard (bar ≥ −2 pt, **or** interval not wholly below 0) | 1,500 | 64.4 / 65.2 | 65.8 / 66.8 | −1.4 [−3.3, +0.3] | −1.6 [−3.5, +0.4] | .156 / .104 | 89 / 110 · 88 / 112 | **−1.5** [−2.8, **−0.2**], p .027, 177 / 222 | +0.3 / +0.6 | 82.4 | 18.0 / 17.2 | 15.1 / 15.2 | 0 / 0 |
| photographs | cost guard | 1,500 | 68.3 / 69.3 | 68.1 / 67.8 | +0.3 [−1.3, +1.8] | +1.5 [+0.0, +3.0] | .800 / .078 | 72 / 68 · 82 / 60 | +0.9 [−0.2, +1.9], p .136 | −0.8 / +1.1 | 70.7 | 2.4 / 1.4 | 33.8 / 34.7 | 0 / 1 |
| held-out documents | reported, decides nothing | 365 | 60.5 / 63.8 | 64.4 / 62.5 | −3.8 [−8.2, +0.3] | +1.4 [−2.7, +5.5] | .087 / .597 | 22 / 36 · 31 / 26 | — | — | — | — | 11.5 / 11.8 | 0 / 0 |
| held-out charts | reported, decides nothing | 500 | 36.6 / 37.0 | 38.0 / 38.4 | −1.4 [−4.0, +1.4] | −1.4 [−4.0, +1.2] | .392 / .371 | 21 / 28 · 19 / 26 | — | — | — | — | 19.7 / 12.8 | 0 / 0 |

Compression in every row: **8 tokens per slot**. Measured slots per question: 53.3 on the out-of-domain text set,
177.3 on the multi-hop set (10 paragraphs), 430.7 on documents = **107.7 slots per document page**. Arm R and arm W
are read at identical slot counts — the chunk limit is a training-time factor only.

**VERDICT: GATE A PASSES.** Its bar is ≥ +2 pt with the 95% interval above 0 at **both** seeds, on multi-hop text
**or** out-of-domain text. Multi-hop text clears it at both seeds (+3.3 and +2.5, both intervals above 0); the
out-of-domain set clears it at seed 43 (+2.1) and misses at seed 42 (+1.1), which the law's "or" does not need.
Pooled over the two seeds it is +2.9 pt on multi-hop text and +1.6 out-of-domain, both seeds positive on both sets —
so it would also pass the owner's 2026-12-24 mark (pooled ≥ +2 pt with both seeds positive) on multi-hop text.

**The cost, reported and not hidden.** The per-seed cost guard holds as written: documents −1.4 and −1.6 pt, neither
below −2 pt, neither interval wholly below 0. But **pooled over 3,000 question-seed pairs the document cost is
−1.5 pt with its interval wholly below 0** [−2.8, −0.2], p .027 — a small, consistent, real loss, and **all of it is
in infographics** (−3.0 pt [−5.4, −0.6], n 1,000; scanned documents −0.5 and slides −1.0 are inside the noise). The
campaign's own prediction said the extra rows would "cost nothing on documents"; that half is now marked WRONG in the
law. Photographs cost nothing (+0.3 / +1.5, pooled +0.9).

**Against the recipe a new chain would actually replace** — the default finetune `ft_D`, not the text arm — arm W is
**+12.9 / +11.7 pt** on multi-hop text, **+3.4 / +3.1** out-of-domain, and **flat** on documents (+0.3 / +0.6) and
photographs (−0.8 / +1.1), at both seeds.

**So: more text rows buy text, not documents.** Arm W does NOT meet this campaign's headline target of ≥ +3 pt over
`ft_D` on documents at both seeds (`CAMPAIGN.md:13`) — it is flat there. What it does deliver is the best text
accuracy this project has measured from a finetune-set change, at no cost on photographs and about 1.5 pt of
documents pooled — of which infographics are the only source losing more than its own noise (−3.0 pt).

**Where the gain sits.** At seed 42 the whole multi-hop gain is in **bridge** questions (+4.2 pt, n 1,197) with
comparison questions unchanged (−0.3, n 303); at seed 43 both move (+2.6 bridge, +2.3 comparison). Pooled: bridge
**+3.4 pt** [+1.9, +4.8] p .000, comparison +1.0 [−1.8, +3.6]. On the out-of-domain set the pooled gain is spread
thin and only DuoRC reaches significance (+4.0 pt [+0.6, +7.4]).

**Not a length artefact.** Arm W writes **shorter** answers than its baseline on every set at seed 43 (45.9 vs 49.5
characters on multi-hop text, 37.2 vs 41.2 out-of-domain, 15.2 vs 16.1 on documents, 34.7 vs 39.3 on photographs),
so the judge is not rewarding longer text. Health of both reads: every row judged, `judge_unparseable` 0, no
`exceeds` in either log, 2 of 13,730 answers over 1,200 characters, 0 empty predictions.

**The watch item from seed 42 did not repeat.** Held-out documents were 3.8 pt lower at seed 42 — the largest
negative then; at seed 43 they are +1.4 pt. With n 365 and intervals four points wide either way, that set says
nothing, as the law already stated.

**Still 10.8 pt from uncompressed** on multi-hop text (pooled) and **17.6 pt on documents**, against the owner's
"good enough" bar of 2 pt. More text rows narrow the text gap; they do not close it.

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
  **DECIDED 2026-12-26: PASS at both seeds on multi-hop text (+3.3 / +2.5), cost guard held** (table 2b).
- **gate C** (arm R, which change carries the gain): the **rows** carry it if arm R beats the default finetune by
  ≥ +6 pt with the interval above 0 while the text arm is within ±2 pt of arm R; the **chunk limit** carries it in
  the mirror case; anything else means both matter.
  **DECIDED 2026-12-26: the ROWS carry it, at both seeds** (+8.5 vs +1.1 at seed 42, +8.5 vs +0.7 at seed 43,
  table 2a).
- **gate B** (arm B, new page types): ≥ **+3 pt** with the interval above 0, at both seeds, on a 600-question
  held-out set of tables, web pages, app screens and diagrams. The owner authorised arm B on 2026-12-26, its
  start-up test passed and its seed-42 finetune is training; **this bar is the one open question** — at 600
  questions it is inside the noise (table 2e), and a replacement is with the owner.
  *Its precondition is measured and PASSES at both seeds on both versions of the set (table 2d).*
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
| **gate A** — +2 pt with the interval above 0 at both seeds, multi-hop text **or** out-of-domain text | 1,500 | ±2.0 (multi-hop), ±1.1 to ±1.7 (out-of-domain) | RAFT 2403.10131 **+9.7** on HotpotQA (25.62 → 35.28) from a label-format change; compression recipe knobs 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152) | the first 4,000 text rows bought **+9.7 / +9.1** on multi-hop text; tripling them gives **+3.3 / +2.5** | **SOUND, unchanged — and now CLEARED at both seeds.** The bar sat at the interval half-width and far below what the change gains |
| **gate C** — rows carry it at ≥ +6 pt with the interval above 0 while the other difference stays inside ±2 pt | 1,500 | ±2.0 | an attribution rule between two measured differences, not a pass mark | seed 42 separated them cleanly, **+8.5** vs **+1.1** | **SOUND, unchanged.** +6 and ±2 are three half-widths apart |

Also audited, nothing asked: the four cost guards are guards with an interval clause (a strict −2 pt on photographs
could never be met — their finetune seed floor is 1.5 / 3.3 pt); gate 0's 70% label bar is judged and passed (79.0 /
79.6 / 86.0%); arm B's 20-step test has pass conditions, not a score bar; the campaign's headline target (+3 pt on
documents at both seeds) decides nothing here, because no gate reads documents as a deciding set — **arm W misses it
(flat on documents), and the campaign says so in table 2b rather than quietly dropping it.**

Noise sources: per-seed standard error 1.0 pt at 1,500 questions and 0.77 pooled (`docs/eval_power_proposal.md`
§1); **1.5 pt per seed measured at 600 questions** on gate B's own set (job 206329,
`expQ/textarm/cpu_206329.out`), i.e. 1.2 pt pooled over two seeds. The compressed-vs-uncompressed figures on the
same set are re-derivable from `expQ/textarm/gate_b/precondition.txt` (jobs 205960 / 205961 / 205962).

One structural point worth keeping, because it is not about this campaign: a pass mark of the form *"the point
estimate clears +X at both seeds"* passes a change truly worth exactly +X about **one time in four at any test
size** — each seed's estimate falls below its own true value half the time. Making the test bigger does not fix it;
pooling the two seeds, or setting the bar below the effect being hunted, does. Gate A is the counter-example that
makes the point: it passed at both seeds because its bar (+2) sits below the effect it hunts (+3), not because its
test is large.

**ANSWERED BY THE OWNER, 2026-12-27 23:09:** he took the audit's recommendation. **Gate B's pass mark is now the
two seeds pooled at least +2 points with both seeds positive** — the mark he adopted on 2026-12-24 for the
5,000-question document test — and it is written into `CAMPAIGN.md`. It costs 0 GPU-hours: the pooled number was
already a required column here. **It changes no verdict.** Gate B's deciding set clears the new mark (+3.1 pooled,
+2.0 and +4.2 at the two seeds, both positive) and gate B still fails, because it fails the style check, which is
independent of any bar (table 2f).

---

## Table 2f — Gate B: do 4,000 questions on tables, web pages, app screens and diagrams raise anything? **DECIDED AT BOTH SEEDS — FAILS ITS STYLE CHECK**

Arm B = the text arm's 32,000 rows **plus 4,000 question rows** on the four page types the question finetune has
none of (1,000 each on tables, web pages, app screens, diagrams), 36,000 rows, 562 optimizer steps = 1 epoch,
started from the same stage-2 model, same learning rate, same precision, same seed as its baseline. Its baseline is
the text arm at the same seed. Jobs **206259** + **206772** (seed 42) and **206915** + **206916** (seed 43). Every
number paired per question, Qwen3-8B rubric judge, answer cap 512 tokens, 1,003,520 pixels per page. Pooled = the two
seeds' question-seed pairs paired as one set (ids namespaced per seed), the form the owner's 2026-12-24 mark is written in.

| set | what it is | n pairs per seed | difference at seed 42 (pt ↑, 95% CI, McNemar p, won / lost) | difference at seed 43 (same) | pooled over both seeds (pt ↑, 95% CI, p, n pairs) | role |
|---|---|---|---|---|---|---|
| **held-out page types, generated questions** | 600 questions on 600 pages kept out of every training row, written by the same generator as arm B's training rows | 600 | **+2.0** [−1.2, +5.0], p .271, 56 / 44 (71.2 vs 69.2%) | **+4.2** [+1.5, +7.0], p .006, 51 / 26 (70.3 vs 66.2%) | **+3.1** [+0.9, +5.2], p .007, n 1,200 (70.8 vs 67.7%) | **the deciding set** |
| **the same 600 pages, the collections' own questions** | 450 questions written by the page collections themselves, not generated | 450 | **+0.7** [−2.7, +3.8], p .788, 29 / 26 (64.2 vs 63.6%) | **−0.4** [−4.2, +3.3], p .901, 31 / 33 (63.3 vs 63.8%) | **+0.1** [−2.2, +2.4], p 1.000, n 900 (63.8 vs 63.7%) | **style check — must agree in sign at both seeds** |
| documents | `eval_data/mm_docqa_1500_1m` | 1,500 | −0.4 [−2.3, +1.6], p .730 | −0.7 [−2.5, +1.2], p .481 | −0.6 [−1.8, +0.7], p .430, n 3,000 | cost guard — passes |
| photographs | `eval_data/mm_naturalqa_1500` | 1,500 | −0.3 [−1.7, +1.2], p .794 | +0.7 [−0.9, +2.3], p .406 | +0.2 [−0.9, +1.4], p .719, n 3,000 | cost guard — passes |
| out-of-domain text | `eval_data/text_mrqa_ood_1500`, 6 sources | 1,500 | −0.6 [−2.5, +1.3], p .573 | +1.6 [+0.1, +3.1], p .052 | +0.5 [−0.6, +1.7], p .448, n 3,000 | cost guard — passes |
| multi-hop text | `eval_data/text_hotpotqa_1500`, 10 paragraphs | 1,500 | +0.7 [−1.3, +2.8], p .521 | −0.1 [−1.9, +1.5], p .935 | +0.3 [−1.0, +1.5], p .687, n 3,000 | cost guard — passes |

**The verdict, and why it does not depend on which pass mark the owner picks.** The law states gate B as two
conditions, not one (`CAMPAIGN.md:51`): *"gate B passes only if the two versions agree in sign at both seeds and
the generated-question version clears the bar."*

| condition | reading | verdict |
|---|---|---|
| the two versions agree in sign at **both** seeds | seed 42: +2.0 and +0.7, both positive ✓. Seed 43: +4.2 and **−0.4** ✗ | **FAILS** |
| the generated-question version clears the bar — *the law's written bar:* +3 pt with the interval above 0 at both seeds | seed 42 is +2.0 with the interval covering 0 | fails |
| the generated-question version clears the bar — *the owner's 2026-12-24 mark:* the two seeds pooled ≥ +2 pt, both seeds positive | pooled +3.1 pt [+0.9, +5.2], seeds +2.0 and +4.2, both positive | passes |

So under the written bar gate B fails twice over, and under the recommended bar it still fails on the style check.
**The pass-mark question in table 2e is now moot for this verdict** — it is left open because only the owner closes
a question, not because the answer would change anything here.

**What the style check was for, and what it caught.** Arm B's training rows and its deciding set come from one
generated question file, so a gain on that set alone could be the generator's question-and-answer *style* rather
than knowledge of the page types. The law therefore built the same 600 pages a second time with the page
collections' own annotation questions. The result is the clean version of that worry: on generated questions the
model gains **+3.1 pt pooled over 1,200 pairs with the interval above 0**; on human-written questions about the
**same pages** it gains **+0.1 pt over 900 pairs**. Stated carefully, the annotation version's intervals cover 0 at
both seeds, so the two versions are not shown to *contradict* each other — the honest reading is that the
annotation version shows **no gain**, and the law's sign clause fails because its seed-43 estimate lands just
below zero.

**Where the movement is, by page type** (pooled over both seeds, reported, deciding nothing on its own). The last
column is the same page type read on the collections' own questions — the comparison that matters here:

| page type | n pairs (pooled) | generated questions: difference (pt) | the SAME pages, the collections' own questions (pt) |
|---|---|---|---|
| tables — hierarchical (HiTab) | 172 | **+11.0** [+2.9, +18.0], p .007 | +1.7 [−4.7, +8.1] |
| web pages (VisualMRC) | 300 | +3.3 [−1.3, +7.7] | −2.0 [−6.7, +2.7] |
| app screens (Screen2Words) | 300 | +2.0 [−0.7, +4.7] | *(the collections have no question set for this type)* |
| diagrams (AI2D) | 300 | +1.7 [−2.7, +6.0] | +0.0 [−2.7, +3.0] |
| tables — financial reports (FinQA) | 66 | +4.5 [−6.1, +15.2] | +3.0 [+0.0, +7.6] (both models near 6–9%, a floor) |
| tables — finance + text (TAT-QA) | 62 | −9.7 [−19.4, +0.0] | +3.2 [−8.1, +14.5] |

The one page type that moves outside its own noise on generated questions — hierarchical tables, +11.0 pt — moves
+1.7 pt on human-written questions about those same tables. That is the whole finding in one line.

**What this means, in plain words.** Adding questions about page types the finetune had never seen teaches the
model to answer *that question generator's* questions about those pages, and not the questions people wrote about
them. It costs nothing anywhere else, and it is not a length artefact (arm B writes 12.4 / 25.9 characters per
answer against the baseline's 12.4 / 29.2 at seed 43, 12.8 / 25.9 against 12.4 / 29.8 at seed 42). Part (b)
therefore closes as: **these rows are not worth adopting as a default on this evidence.** A repeat on the second
held-out block of 600 pages (`data/textarm_pagetype_ft_4k_holdout2`, which the law names as arm B's repeat set)
would **not** resolve it: that block comes from the same generated question file, so it tests the same style again.
What would resolve it is page-type training rows whose questions come from the collections' own annotations — a
different builder, and a question for the owner, not a re-read.

**One number carried from seed 42, now answered:** inside out-of-domain text the RelationExtraction subset fell
−6.0 pt [−10.4, −2.0], p .008 at seed 42, the only one of 24 per-source rows outside its noise. At seed 43 the same
subset reads **+1.2 pt** [−2.0, +4.4]. It did not repeat — it was the one subset in 24 that chance produces.

**Health of the seed-43 cells.** Finetune 206915: COMPLETED 0:0 in 13:26:55 = 13.45 GPU-h, 562/562 steps = 35,968
of 36,000 rows = 1 epoch at 85.9 s/step, config check `6 difference(s), 0 unexpected -> OK`
(`ft_ta_206915.out:104`), 0 NaN / 0 out-of-memory / 0 traceback, last-10 training loss .3695 beside the text arm's
.3676 at this seed (health only — a different row stream), held-out eval loss .3831. Read 206916: COMPLETED 0:0 in
02:06:21 = 2.11 GPU-h, all six sets `rc=0`, every row judged (600 / 450 / 1,500 × 4 = 7,050 answers),
`judge_unparseable` 0 six times, no `exceeds` in the log, 0 empty answers, 1 of 7,050 over 1,200 characters (0.01%,
bar 5%); the six frozen eval-code checksums equal the campaign's reference set. Numbers re-derivable from
`expQ/textarm/gate_b/armB_s42_pairings.txt`, `armB_s43_pairings.txt` and `armB_pooled_vs_Tfull.txt`.

---

## Table 3 — the finetune sets each arm trains on

| arm | rows by source | total rows | steps = 1 epoch | text chunk limit (compressor tokens) | GPU-h budgeted | state 2026-12-27 00:40 |
|---|---|---|---|---|---|---|
| **T-full** (the text arm, trained earlier) | 20,000 document pages + 8,000 photographs + 4,000 text | 32,000 | 499 | 1,024 | — (done) | baseline of gates A and B |
| **ft_D** (the default finetune, trained earlier) | 20,000 document pages + 8,000 photographs | 28,000 | 437 | 256 | — (done) | baseline of gate C |
| **R** — the rows at the old text cut (part c) | same 32,000 as T-full | 32,000 | 499 | **256** | 26 | **DONE AT BOTH SEEDS, GATE C DECIDED** (31,936 rows = 1 epoch per seed; 18.3 GPU-h over two jobs at seed 42, 18.1 at seed 43; reads 205804 / 205969 = 1.8 GPU-h; table 2a) |
| **W** — more text rows (part a) | 20,000 document pages + 8,000 photographs + **12,000** text | **40,000** | 624 | 1,024 | 34 | **DONE AT BOTH SEEDS, GATE A PASSES** (39,936 rows = 1 epoch per seed; 13.8 + 13.4 = 27.2 GPU-h; reads 205797 / 205958 = 4.0 GPU-h; table 2b) |
| **B** — the missing page types (part b) | 32,000 of T-full + **4,000** on tables / web pages / screens / diagrams (1,000 each) | 36,000 | **562** (the law's "563" was the arithmetic before the last partial batch is dropped) | 1,024 | 34 | **DONE AT BOTH SEEDS, GATE B FAILS ITS STYLE CHECK** (35,968 rows = 1 epoch per seed; 13.37 + 13.45 = 26.8 GPU-h; reads 206772 / 206916 = 4.2 GPU-h; table 2f) |
| **S** — same-size twin of whichever arm passes | the winner's new rows, document-page rows removed to keep 32,000 | 32,000 | 499 | 1,024 | 28 | **DROPPED by the owner, 2026-12-26** — its question (is a gain the new rows' content, or merely more rows?) is parked, not answered |

**Spend: 107.0 GPU-hours of the 120 budgeted, and nothing is left running.** Baseline reads 2.4, gate 0 1.8 (the
three 20-step smokes included), teacher labelling for arm W 1.5, arm R seed 42 18.3 (15.0 + a 3.3 h resume) and
seed 43 18.1, arm W seed 42 13.8 and seed 43 13.4, the three arm-W reads 4.0, arm R's two reads 1.8, arm B's
precondition read 1.1, arm B's teacher labelling 0.6, arm B seed 42 13.4 with its six-set read 2.1, **arm B seed 43
13.45 with its six-set read 2.11**. The campaign came in **13 GPU-hours under budget** (it would have been about
139 had arm S run, which is why the owner dropped it). **Cells: the 34 the owner allowed are exactly consumed and
every one ended with a verdict; the four reads of table 4 are cells 35 to 38, authorised by his REQUEST of
2026-12-27 23:09** (the recommendation he accepted said in writing that it needs cells beyond the 34).
All three gates are read at both seeds, so the stop rule
(`CAMPAIGN.md:100`) is met. **One read follows it, ordered by the owner on 2026-12-27 — table 4.**

---

## Table 4 — the adoption read: arm W's document cost on the 5,000-question test (ALL FOUR CELLS READ, DECIDED 2026-12-28)

**Why.** The owner adopted arm W's row set on 2026-12-27 and asked for one check before it is switched on. Arm W's
only cost is on documents, and that cost had been read on a 1,500-question set whose pooled standard error is 0.77
points — about the size of the cost itself. The set that now decides documents in this project
(`docs/big_document_test.md`, owner 2026-12-24) carries **5,000 questions** and a pooled standard error of **0.43
points**, so it measures the same cost roughly **four times more precisely** (in variance). Nothing is trained.

| what is read | model | questions | job | state | judge accuracy ↑ (%, whole system) | infographics ↑ (%) | scanned documents ↑ (%) | slides ↑ (%) | mean answer length (characters) |
|---|---|---|---|---|---|---|---|---|---|
| arm W (12,000 text rows), seed 42 | `expQ/textarm/ft_W_s42/model` | 5,000 | **207814** | read, healthy | 66.46 | 50.33 | 73.77 | 75.28 | 16.9 |
| arm W (12,000 text rows), seed 43 | `expQ/textarm/ft_W_s43/model` | 5,000 | **207815** | read, healthy | 67.40 | 51.17 | 74.67 | 76.36 | 16.8 |
| control, the text arm T-full (4,000 text rows), seed 42 | `expQ/firstshot/ft_Tfull_s42/model` | 5,000 | **207817** | read, healthy | 67.40 | 51.35 | 74.43 | 76.42 | 17.2 |
| control, the text arm T-full (4,000 text rows), seed 43 | `expQ/firstshot/ft_Tfull_s43/model` | 5,000 | **207861** | read, healthy | 67.36 | 50.57 | 74.85 | 76.66 | 17.6 |

**The paired difference, arm W minus its control at the same seed** (files
`expQ/textarm/adopt/armW_s42_vs_Tfull_5000.txt`, `armW_s43_vs_Tfull_5000.txt`, `armW_pooled_vs_Tfull_5000.txt`):

| source | seed | n pairs | arm W ↑ (%) | control T-full ↑ (%) | difference (pt) | 95% CI (pt) | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|---|
| **all 5,000 questions** | 42 | 5,000 | 66.46 | 67.40 | **−0.94** | [−2.0, +0.0] | .070 | 300 / 347 |
| **all 5,000 questions** | 43 | 5,000 | 67.40 | 67.36 | **+0.04** | [−1.0, +1.1] | .969 | 324 / 322 |
| **all 5,000 questions** | **both, pooled** | **10,000** | **66.93** | **67.38** | **−0.45** | **[−1.1, +0.3]** | **.221** | **624 / 669** |
| infographics (InfographicVQA) | 42 | 1,667 | 50.33 | 51.35 | −1.02 | [−2.9, +1.0] | .331 | 127 / 144 |
| infographics (InfographicVQA) | 43 | 1,667 | 51.17 | 50.57 | +0.60 | [−1.3, +2.6] | .591 | 145 / 135 |
| **infographics, pooled** | **both** | **3,334** | **50.75** | **50.96** | **−0.21** | **[−1.5, +1.1]** | **.798** | **272 / 279** |
| scanned documents (MP-DocVQA) | 42 | 1,666 | 73.77 | 74.43 | −0.66 | [−2.4, +1.1] | .501 | 105 / 116 |
| scanned documents (MP-DocVQA) | 43 | 1,666 | 74.67 | 74.85 | −0.18 | [−1.9, +1.5] | .891 | 104 / 107 |
| **scanned documents, pooled** | **both** | **3,332** | **74.22** | **74.64** | **−0.42** | **[−1.6, +0.7]** | **.532** | **209 / 223** |
| slides (SlideVQA) | 42 | 1,667 | 75.28 | 76.42 | −1.14 | [−2.5, +0.2] | .148 | 68 / 87 |
| slides (SlideVQA) | 43 | 1,667 | 76.36 | 76.66 | −0.30 | [−1.7, +1.1] | .748 | 75 / 80 |
| **slides, pooled** | **both** | **3,334** | **75.82** | **76.54** | **−0.72** | **[−1.8, +0.3]** | **.191** | **143 / 167** |

**The answer the owner asked for, in plain words.** Tripling the text rows of the question finetune (4,000 → 12,000
text rows, 32,000 → 40,000 rows in all) costs **0.45 points of judge accuracy on documents**, pooled over the two
training seeds on the 5,000 questions that decide documents in this project. The interval runs from −1.1 to +0.3
points, so **a cost of more than about 1 point is ruled out and a cost of zero is not**: one seed reads −0.9 points
and the other reads exactly level (+0.04). Against the gain the same two models buy on text — **+2.9 points pooled
on multi-hop text questions** (table 2b) — the document cost is roughly a sixth of it and does not separate from
noise.

**Infographics are NOT where the cost sits — the earlier reading does not reproduce.** The 1,500-question read had
infographics losing −3.0 points [−5.4, −0.6], the only source outside its own noise, which is why the owner ordered
this larger read with that source stated apart. On 5,000 questions at two seeds infographics lose **−0.21 points**,
the *smallest* of the three page types (scanned documents −0.42, slides −0.72), and no page type's interval
excludes 0. The −3.0 reading was one of three per-source intervals with no multiplicity control on a set with a
0.77-point standard error; it was chance.

**What is NOT measured here.** Only documents. The text gain and the photograph / held-out guards were read on the
1,500-question sets (tables 2b and 2c) and are unchanged. No cell trained arm W's text rows together with arm B's
page-type rows, so a combined set remains an untested recipe.

**Set:** `eval_data/mm_docqa_5000_bal_1m`, balanced 1,667 questions per source (infographics / scanned documents /
slides), 4 pages per question. **Regime:** judge accuracy, Qwen3-8B rubric judge, answer cap 512, pixel budget
1,003,520, `TOPK=4`; **compression 8 tokens per slot and 107.10 slots per page** (2,141,991 slots over 20,000 pages,
measured on this exact set by the sibling campaign `passes`, `expQ/passes/armC_slots_per_page.txt`) — argv for argv
that campaign's reads of the same set (jobs 206673 / 206773), and the six frozen eval-code checksums
(`eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007`,
`mm_collator 5a8bb256`, `eval_rate.sbatch 45f94e82`) are equal in all four logs, so the files pair.
**Gap to the uncompressed decoder on this set:** the uncompressed decoder reads **81.7%** here
(`docs/big_document_test.md`), so arm W sits **14.8 points** under it and its control 14.3 — both far outside the
owner's 2-point "good enough" bar, as every compressed model on this set is today.

**Health, all four reads:** 5,000 of 5,000 rows judged in each, `unparseable: 0` in each, `rc=0` in each,
0 matches for `exceeds` / `Traceback` / `OOM` in any log, 0 empty answers, 2 answers of 20,000 above 1,200
characters (0.01%, bar 5%), mean answer 16.8 to 17.6 characters. Each cell COMPLETED 0:0 in 01:26 to 01:27 on
homer-012 = 1.44 GPU-hours; **5.8 GPU-hours for the four**, and the campaign ends at **112.8 of its 120**.

**The decision stays the owner's.** This campaign states the cost and switches nothing on: arm W's 40,000-row set
is adopted on his word of 2026-12-27, and the condition he attached to it — read the document cost on the
5,000-question test, infographics apart — is now met and reported.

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

Arm B's own full cell is the clean counter-case and is kept here beside it: job 206259 held **84.5 to 86.7 seconds
per step in every one of its fourteen 40-step blocks**, start to finish, with the only spikes being the
five checkpoint writes — so the swing is not a property of this recipe family, it simply happens or does not.

**What follows operationally:** ask for wall-clock time from the *slowest* speed that arm's own full run has shown, not
its average and never a smoke. The downside of guessing low is small — a run that overruns restarts from its last
100-step checkpoint, losing at most about 100 steps — and the relaunch is sized for the steps that remain (arm R's
resume asked 6 hours for 99 steps, not 15 for 499).

**Pooling two seeds is arithmetic nobody automates.** The deliverable's pooled column and the owner's 2026-12-24 pass
mark are both stated in pooled form, but the frozen pairing tool reads two files and keys every record by its
question id — so the two seeds' result files must be concatenated with the id namespaced per seed
(`…#s42` / `…#s43`) before it will count 3,000 pairs instead of silently collapsing them back to 1,500. The pooled
files of this campaign are `expQ/textarm/gate_a/pool_{W,Tfull}_<set>.json`,
`expQ/textarm/gate_c/pool_{R,ftD}_<set>.json` and `expQ/textarm/gate_b/pool_{B,Tfull}_<set>.json`. Reported as a
gap in the tooling (gripe `58298520`, +1'd 2026-12-27): pooling two seeds is a required column of this deliverable and is
hand-built arithmetic in all three gates.
