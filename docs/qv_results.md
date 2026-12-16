# Campaign qv — a stage 2 that also answers detail questions and writes a page's values

**Question.** Today's compress-then-answer model turns each page into about 100 `<MEM>` slots. Does a stage-2
training that *also* teaches the decoder to answer generated detail questions about a page and to write the page's
values (a chart's data as a table, the lines of a page that hold a number) from those slots make the slots keep more
exact detail — and does that reach a higher answer score on documents?

**Status 2026-12-16 19:30 (wake 1).** The one training arm is running (job 199964, 1% of one pass over 159,289 pages).
Nothing is decided. The two reads below cost 0 GPU-hours and were computed from files already on disk.

All judge numbers are **Qwen3-8B rubric judge accuracy, share of questions answered acceptably, higher is better**.
All recall numbers are **page word recall: the share of the uncompressed model's transcription of a page that the
model rebuilds from that page's `<MEM>` slots alone, higher is better**. Compression is **8 tokens per slot** unless
another rate is named.

## 1. How much head-room is there? (the ceiling read, CPU job 200031, 0 GPU-h)

Read on the 360 gold pages of the house document set that have a transcription record (120 per source), with the
current control finetune `ft_D_s42`.

| What is counted | n (questions) | Share of the 360 |
|---|---|---|
| Answered wrongly, gold answer present in the uncompressed reference transcription | 90 | 25.0% |
| … of those, the answer **is** in the model's own rebuild of the page → the slots hold it, the answer step fails it | 51 | 14.2% |
| … of those, the answer is **not** in the rebuild → it did not survive compression | 39 | 10.8% |

| Model state | Judge accuracy (%, documents, n) |
|---|---|
| Answer present in the page rebuild | 74.9 (n 203) |
| Answer absent from the page rebuild | 41.8 (n 67) |

**Reading.** Keeping *more* of the page can repair at most 10.8 points of the 360-question set; the larger half of the
loss (14.2 points) sits on pages whose slots already contain the answer. A stage 2 that teaches the decoder to *use*
the slots (the detail-question task) and to *write out* values (the value task) acts on both halves, but the second
half is where most of the room is. This read does not predict the arm's result; it bounds one of its two routes.

## 2. Can "number recall" say anything? (the known-positive check, CPU job 200032, 0 GPU-h)

Number recall — the share of a page's digit-bearing words that the rebuild recovers — is the metric the value task
should move. Before using it, it has to register a difference that is known to be real: the slotcheck overfit model,
trained on 100 dense pages until it had memorised them.

| Model (same 100 dense PDF pages) | n (pages) | Number recall (%) | Name-word recall (%) | Other-word recall (%) | Number − other (pt, 95% CI) |
|---|---|---|---|---|---|
| Start model, before the overfit | 100 | 60.7 | 66.8 | 71.5 | −11.0 [−15.5, −6.6] |
| After the overfit (page memorised) | 100 | 92.2 | 90.2 | 92.5 | −0.6 [−2.5, +1.1] |

**Reading.** The metric moves by 31.5 points when the page really is held, and the gap between numbers and ordinary
words — the thing this campaign is trying to close — goes to zero. So the number deficit is something training can
remove, not a floor of the measurement. Number recall may now carry a reported claim in this campaign (paired per
page, with a CI and a sign test); it still decides nothing on its own — the decision stays with the document answer
score.

## 3. Gate 1 — page recall, new stage 2 vs control stage 2

Not read yet (runs when job 199964 finishes).

## 4. Gate 2 — document answers, the two finetunes vs the control finetunes

Not read yet. The bar: documents **+3 points or more**, paired over 1,500 questions, at both seeds, with no guard set
(photos, text) losing a point. Every table will carry the uncompressed decoder on the same questions and the gap to
it (owner's bar, 2026-12-14: within 2 points of uncompressed at 8 tokens per slot or fewer).
