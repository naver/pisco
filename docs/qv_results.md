# Campaign qv — a stage 2 that also answers detail questions and writes a page's values

**Question.** Today's compress-then-answer model turns each page into about 100 `<MEM>` slots. Does a stage-2
training that *also* teaches the decoder to answer generated detail questions about a page and to write the page's
values (a chart's data as a table, the lines of a page that hold a number) from those slots make the slots keep more
exact detail — and does that reach a higher answer score on documents?

**Status 2026-12-17 20:00 (wake 2).** The one training arm is running and healthy (job 199964, 74% of its single
pass over 159,289 pages, no NaN; it should finish early on 2026-12-18). **Nothing is decided.** The two reads below
cost 0 GPU-hours and were computed from files already on disk. Three reads are queued behind the training: page
recall on the two gate-1 sets, and the "did the new tasks take at all" probe for the new model and for the control.

All judge numbers are **Qwen3-8B rubric judge accuracy, share of questions answered acceptably, higher is better**.
All recall numbers are **page word recall: the share of the uncompressed model's transcription of a page that the
model rebuilds from that page's `<MEM>` slots alone, higher is better**. Compression is **8 tokens per slot** unless
another rate is named.

## 1. How much head-room is there? (the ceiling read, CPU job 200031, 0 GPU-h)

Read on the 360 gold pages of the house document set that have a transcription record (120 per source). The answers
are the control finetune `ft_D_s42`'s; the page rebuild is the **stage-2** model `expQ/firstshot/D/model`'s (the
finetune's own slots were never transcribed, so the rebuild is a stand-in for them — see the caveat below).

| What is counted | n (questions) | Share of the 360 |
|---|---|---|
| Answered wrongly, gold answer present in the uncompressed reference transcription | 90 | 25.0% |
| … of those, the answer **is** in the page rebuild → the slots hold it, the answer step fails it | 51 | 14.2% |
| … of those, the answer is **not** in the rebuild → it did not survive compression | 39 | 10.8% |

| Model state | Judge accuracy (%, documents, n) |
|---|---|
| Answer present in the page rebuild | 74.9 (n 203) |
| Answer absent from the page rebuild | 41.8 (n 67) |

**Reading (provisional).** Keeping *more* of the page can repair at most about 11 points of the 360-question set;
the larger half of the loss (about 14 points) sits on pages whose slots already contain the answer. A stage 2 that
teaches the decoder to *use* the slots (the detail-question task) and to *write out* values (the value task) acts on
both halves, but the second half is where most of the room is. This read bounds one of the arm's two routes; it does
not predict its result.

**Caveat (why "provisional").** Two things are missing. (1) The join is cross-checkpoint: the answers come from the
finetune, the rebuild from the stage-2 model it started from. (2) The split has no known-positive control. It is at
least stable across rebuilding checkpoints: redoing it with the production stage-2 model (`expQ/rebuild/P/model`)
on the same 90 questions gives 49 rebuilt / 41 lost against 51 / 39 — a 2-question difference.

## 2. Can "number recall" say anything? (the known-positive check, CPU jobs 200032 and 200036, 0 GPU-h)

Number recall — the share of a page's digit-bearing words that the rebuild recovers — is the metric the value task
should move. Before using it, it has to register a difference that is known to be real: the slotcheck overfit model,
trained on 100 dense pages until it had memorised them.

| Model (same 100 dense PDF pages) | n (pages) | Number recall (%) | Name-word recall (%) | Other-word recall (%) | Number − other (pt, 95% CI) |
|---|---|---|---|---|---|
| Start model, before the overfit | 100 | 60.7 | 66.8 | 71.5 | −11.0 [−15.5, −6.6] |
| After the overfit (page memorised) | 100 | 92.2 | 90.2 | 92.5 | −0.6 [−2.5, +1.1] |

Paired per page (job 200036), which is the form gate 1 will use:

| Word class | n (paired pages) | Overfit − start (pt, 95% CI) | Pages up / down | Sign test p |
|---|---|---|---|---|
| Numbers | 98 | +31.5 [+26.8, +36.3] | 87 / 6 | 1.65e-19 |
| Name-like words | 100 | +23.3 [+19.7, +27.2] | 91 / 4 | 1.68e-22 |
| Other words | 100 | +21.0 [+17.5, +24.8] | 97 / 2 | 1.56e-26 |

**Reading.** The metric moves by 31.5 points, on almost every page, when the page really is held, and the gap between
numbers and ordinary words — the thing this campaign is trying to close — goes to zero. So the number deficit is
something training can remove, not a floor of the measurement. Number recall may carry a reported claim in this
campaign; it still decides nothing on its own — the decision stays with the document answer score. The control is a
model trained on those very pages, so it shows the metric *can* move, not that this arm will move it.

## 3. Gate 1 — page recall, new stage 2 vs control stage 2

Not read yet. Queued behind the training (job 200735, starts the moment the training ends): the new model's page
rebuild on the 360 eval gold pages and on 100 held-out dense PDF pages, paired against the control stage-2 model's
rebuilds already on disk. Checked this wake: the nine code files that produce a rebuild are byte-identical to the
version the control's rebuild was produced with, so the two sides pair.

The guard: the finetunes go ahead unless the new model loses 3 points or more of page word recall on the eval gold
pages with its whole 95% interval below zero.

## 4. Did the two new tasks take at all? (the wiring check, jobs 200734 and 200736)

Not read yet (one is running, one is queued behind the training). Both models answer 2,400 generated detail
questions, one page each. **This read is favourable to the new model by construction** — it trained on these
questions, the control never saw the task — so it tells us the tasks were learned, nothing about generalisation.
It closes nothing. It exists to catch a mis-wired arm before 22 GPU-hours of finetuning.

## 5. Gate 2 — document answers, the two finetunes vs the control finetunes

Not read yet. The bar: documents **+3 points or more**, paired over 1,500 questions, at both seeds, with no guard set
(photos, text) losing a point. Every table will carry the uncompressed decoder on the same questions and the gap to
it (owner's bar, 2026-12-14: within 2 points of uncompressed at 8 tokens per slot or fewer).

## Known limits of this arm (measured before it started, they apply to every reading above)

- Value targets reach 4.8% of training rows, not the 10% the share suggests (only 73,216 of 149,353 images have one);
  chart tables are 0.5% of rows. Detail questions reach 19.6%.
- In the loss, questions are 4.6% and values 6.2% of the cross-entropy term.
- A miss at gate 2 reads "no gain at this weight of the new tasks", never "the tasks do not help".
