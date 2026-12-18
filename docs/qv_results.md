# Campaign qv — a stage 2 that also answers detail questions and writes a page's values

**Question.** Today's compress-then-answer model turns each page into about 100 `<MEM>` slots. Does a stage-2
training that *also* teaches the decoder to answer generated detail questions about a page and to write the page's
values (a chart's data as a table, the lines of a page that hold a number) from those slots make the slots keep more
exact detail — and does that reach a higher answer score on documents?

**Status 2026-12-18 18:30 (wake 4).** The one training arm **finished** (job 199964: 159,289 pages, one pass, no
NaN) and both guard reads **pass**: the slots did not lose their general content (gate 1) and the two new tasks
were really learned (the wiring check). The two finetunes that decide the campaign are now **trained and healthy**
(jobs 201166 seed 42, 201167 seed 43: 28,000 rows each, one pass, 0 NaN, config check 0 unexpected). Their six
evaluation sets are running (jobs 201219, 201220, about 2 h each). **The headline question is still undecided** —
the document answer score arrives with those reads, section 6.

All judge numbers are **Qwen3-8B rubric judge accuracy, share of questions answered acceptably, higher is better**.
All recall numbers are **page word recall: the share of the uncompressed model's transcription of a page that the
model rebuilds from that page's `<MEM>` slots alone, higher is better**. Compression is **8 tokens per slot**
throughout. "New model" = the stage 2 with the two new tasks (QV); "control" = the same stage 2 without them
(`expQ/firstshot/D`, campaign firstshot).

## 1. Gate 1 — do the new tasks cost the slots their general content? **No.** (job 200735, 2.1 GPU-h)

Page word recall, the two models' rebuilds of the same pages, paired page by page.

| Page set | n (pages) | Control page word recall (%) | New model page word recall (%) | New − control (pt, 95% CI) | Pages better / worse | Sign test p |
|---|---|---|---|---|---|---|
| Gold pages of the house document set (120 per source) | 360 | 74.9 | 73.1 | **−1.8 [−4.1, +0.6]** | 145 / 170 | 0.18 |
| Held-out dense PDF pages | 100 | 69.9 | 72.2 | +2.2 [−1.8, +6.4] | 44 / 54 | 0.36 |

Per document source (same 360 gold pages): InfoVQA 60.5 → 57.6 (−2.9 [−7.8, +1.9]), MP-DocVQA 79.3 → 77.3
(−2.0 [−6.2, +2.0]), SlideVQA 84.8 → 84.4 (−0.5 [−3.7, +2.8]).

**The guard needed a loss of 3 points or more with the whole 95% interval below zero to stop the finetunes.** It is
−1.8 points with an interval that crosses zero, so the finetunes went ahead. Pages whose gold answer appears in the
rebuild: 213 of 360 for the new model, 208 for the control — unchanged.

## 2. Did the two new tasks take at all? **Yes, both.** (the wiring check, jobs 200734 / 200736, 1.0 GPU-h)

**Value task** — read from the same rebuilds as gate 1, split by word class.

| Word class (gold pages of the house document set) | n (paired pages) | Control recall (%) | New model recall (%) | New − control (pt, 95% CI) | Pages better / worse | Sign test p |
|---|---|---|---|---|---|---|
| Words holding a digit | 336 | 69.6 | 71.4 | **+1.8 [−1.2, +4.8]** | 152 / 89 | 5.9e-05 |
| Name-like words | 356 | 76.5 | 75.3 | −1.2 [−3.7, +1.4] | 97 / 144 | 0.003 |
| Other words | 360 | 77.2 | 74.8 | −2.4 [−4.7, +0.0] | 126 / 173 | 0.008 |

| Word class (held-out dense PDF pages) | n (paired pages) | Control recall (%) | New model recall (%) | New − control (pt, 95% CI) | Pages better / worse | Sign test p |
|---|---|---|---|---|---|---|
| Words holding a digit | 99 | 63.0 | 67.7 | **+4.7 [−0.2, +9.4]** | 53 / 29 | 0.011 |
| Name-like words | 100 | 68.5 | 71.6 | +3.2 [−1.1, +7.7] | 47 / 49 | 0.92 |
| Other words | 100 | 70.9 | 72.9 | +2.1 [−1.9, +6.2] | 39 / 56 | 0.10 |

The gap this campaign set out to close — numbers recalled worse than ordinary words — shrinks on both sets:
**−6.4 [−8.7, −4.2] → −2.7 [−5.1, −0.5]** points on the gold pages, **−8.0 [−11.6, −4.2] → −5.5 [−9.4, −1.8]** on
the dense pages. On the gold pages the new model paid for it with ordinary words (−2.4 pt): at a fixed slot budget
the training moved what the slots keep rather than adding to it.

**Question task** — both models answer the same 2,400 generated detail questions, one page each.

| Metric (2,400 generated detail questions, one page per question) | Control stage 2 | New stage 2 | New − control (pt, 95% CI) | Questions won / lost | McNemar p |
|---|---|---|---|---|---|
| Judge accuracy (%, acceptable answer) | 77.6 | 80.7 | **+3.1 [+1.6, +4.7]** | 222 / 147 | < 0.001 |
| Exact match (%, answer string identical) | 52.7 | 64.2 | **+11.5 [+9.8, +13.2]** | 387 / 111 | < 0.001 |

By page type, judge accuracy, new − control: Wikipedia screenshots +7.2 [+2.8, +12.0], photographs +3.5, charts
+2.8, scanned PDF pages +1.8, new page types +2.2, navigation frames +1.3 (only the screenshots clear their own
interval). The wide exact-match gain next to the small judge gain says the new model learnt the *form* of these
answers, which is expected: **this read is favourable to the new model by construction** — it trained on these very
questions, the control never saw the task. It proves the wiring, says nothing about generalisation, and closes
nothing.

## 3. How much head-room is there? (the ceiling read, CPU job 200031, 0 GPU-h)

Read on the 360 gold pages that have a transcription record. The answers are the control finetune `ft_D_s42`'s; the
page rebuild is its **stage-2** start model's (the finetune's own slots were never transcribed).

| What is counted | n (questions) | Share of the 360 |
|---|---|---|
| Answered wrongly, gold answer present in the uncompressed reference transcription | 90 | 25.0% |
| … of those, the answer **is** in the page rebuild → the slots hold it, the answer step fails it | 51 | 14.2% |
| … of those, the answer is **not** in the rebuild → it did not survive compression | 39 | 10.8% |

| Model state | Judge accuracy (%, documents, n) |
|---|---|
| Answer present in the page rebuild | 74.9 (n 203) |
| Answer absent from the page rebuild | 41.8 (n 67) |

**Reading (provisional).** Keeping *more* of the page can repair at most about 11 points of this set; the larger
half of the loss (about 14 points) sits on pages whose slots already contain the answer. The new stage 2 acts on
both halves — the value task on what the slots keep, the question task on how the decoder uses them.
**Why provisional:** (1) the join is cross-checkpoint (answers from the finetune, rebuild from its stage-2 start
model); (2) the split has no known-positive control. It is at least stable across rebuilding checkpoints: the
production stage-2 model gives 49 rebuilt / 41 lost on the same 90 questions against 51 / 39.

## 4. Can "number recall" say anything? (the known-positive check, CPU jobs 200032 and 200036, 0 GPU-h)

Before using number recall above, it had to register a difference known to be real: the slotcheck overfit model,
trained on 100 dense pages until it had memorised them.

| Model (same 100 dense PDF pages) | n (pages) | Number recall (%) | Name-word recall (%) | Other-word recall (%) | Number − other (pt, 95% CI) |
|---|---|---|---|---|---|
| Start model, before the overfit | 100 | 60.7 | 66.8 | 71.5 | −11.0 [−15.5, −6.6] |
| After the overfit (pages memorised) | 100 | 92.2 | 90.2 | 92.5 | −0.6 [−2.5, +1.1] |

Paired per page (job 200036), the form used in section 2:

| Word class | n (paired pages) | Overfit − start (pt, 95% CI) | Pages up / down | Sign test p |
|---|---|---|---|---|
| Numbers | 98 | +31.5 [+26.8, +36.3] | 87 / 6 | 1.65e-19 |
| Name-like words | 100 | +23.3 [+19.7, +27.2] | 91 / 4 | 1.68e-22 |
| Other words | 100 | +21.0 [+17.5, +24.8] | 97 / 2 | 1.56e-26 |

The metric moves 31.5 points on almost every page when the page really is held, and the number-vs-ordinary-word gap
goes to zero. So that gap is something training can remove, not a floor of the measurement.

## 5. The training itself (arm QV, job 199964, 33.8 GPU-h)

One pass over 159,289 pages (2,489 steps, batch 8 × accumulation 8, learning rate 3e-5), 33 h 48 m on one A100,
exit 0. No NaN or infinity in 248 logged loss points, no out-of-memory, no traceback. Config check against the
control stage 2: 5 differences, 0 unexpected — only the collator and its four new settings. Task mix as ordered:
detail questions 20% of the draw, values 10%, the five old tasks sharing the other 70%; measured 24.7% of rows drawn
as a question or value page plus 3.6% redrawn because the page has no question. Rebuild quality on held-out pages
over the pass: Rouge-L 0.632 → 0.751. **Its loss is not comparable with the control's** (different tasks) — reported,
decides nothing.

## 6. Gate 2 — document answers, the two finetunes vs the control finetunes (reads running)

The two finetunes trained to the end and are healthy (both one pass of 28,000 rows, 437 of 437 steps, 10 h 55 m /
10 h 59 m on one A100, exit 0, no NaN in 63 logged loss points, no out-of-memory, no traceback; configuration check
against the control finetune: 3 differences, 0 unexpected — the start model and the two dtype settings that follow
from it). Training loss over the last ten logged points sits beside the control's (0.386 vs 0.385 at seed 42,
0.395 vs 0.389 at seed 43) and held-out loss likewise (0.300 vs 0.297; 0.371 vs 0.330) — health only, it decides
nothing.

Their answer reads were launched this wake (jobs 201219 seed 42, 201220 seed 43), six sets each, in the exact
launch of the control's own reads. **The bar: documents +3 points or more, paired over 1,500 questions, at both
seeds, with no guard set (photographs, text) losing a point with its whole interval below zero.**

The pairing's blocking known positive is already recovered on files that exist: the uncompressed decoder beats the
control finetune `ft_D_s42` on the same 1,500 document questions by **+18.3 points [+15.9, +20.5]** (319 questions
won / 44 lost, McNemar p < 0.001); the law required at least +10.

| Reference line (judge accuracy, %, higher is better) | Documents (n 1,500) | Photographs (n 1,500) | Text, MRQA out-of-domain (n 1,500) | HotpotQA, 10 paragraphs (n 1,500) | Held-out documents (n 365) | Held-out charts (n 500) |
|---|---|---|---|---|---|---|
| Control finetune `ft_D_s42` (8 tokens per slot) | 64.1 | 69.1 | 71.2 | 57.8 | 60.0 | 36.6 |
| Uncompressed decoder, same questions (no compression) | 82.4 | 70.7 | 80.7 | 81.2 | 79.2 | 54.2 |
| Gap, control − uncompressed (pt) | −18.3 | −1.6 | −9.5 | −23.4 | −19.2 | −17.6 |

The owner's good-enough bar (2026-12-14) is within 2 points of uncompressed on documents at 8 tokens per slot or
fewer: on photographs it is already met, on documents it is 18 points away.

## 7. Does the finetune still add anything after this stage 2? (reported, decides nothing)

The new stage 2 trains detail questions in the finetune's own prompt format, so the finetune may add little. The
new stage-2 model was read **with no finetune at all**, through arm F's own eval launcher and settings (job 201168,
1.1 GPU-h, 3 sets × 1,500 questions, every row judged, 0 unparseable).

| Judge accuracy (%, higher is better), same questions | Documents (n 1,500) | Photographs (n 1,500) | Text, MRQA out-of-domain (n 1,500) |
|---|---|---|---|
| New stage 2, **no finetune** (job 201168) | 61.0 | 67.5 | 69.4 |
| Control finetune `ft_D_s42` (stage 2 + 28,000-row finetune) | 64.1 | 69.1 | 71.2 |
| Difference, no-finetune − control finetune (pt, 95% CI) | **−3.1 [−5.3, −0.8]** | −1.7 [−3.6, +0.3] | −1.8 [−3.7, +0.1] |
| Questions won / lost, McNemar p | 114 / 160, p 0.006 | 102 / 127, p 0.11 | 91 / 118, p 0.07 |

Read as: after this stage 2, a model that has never seen the finetuning set is already within 2 to 3 points of a
finetuned model on all three sets. This is **not yet attributable to the two new tasks** — the control stage 2 has
to be read the same way to tell whether it is the new tasks or simply this stage-2 recipe. That read is running
(job 201221, same launcher, same three sets); the five-row table (new stage 2, control stage 2, new finetune,
control finetune, uncompressed decoder) is completed next wake.

## Known limits of this arm (measured before it started, they apply to every reading above)

- Value targets reach 4.8% of training rows, not the 10% the share suggests (only 73,216 of 149,353 images have one);
  chart tables are 0.5% of rows. Detail questions reach 19.6%.
- In the loss, questions are 4.6% and values 6.2% of the cross-entropy term.
- A miss at gate 2 reads "no gain at this weight of the new tasks", never "the tasks do not help".
