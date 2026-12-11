# The question as `<MEM>` slots — campaign qmem

Rewritten (never appended) whenever a gate decides. Law: `campaign_qmem/CAMPAIGN.md`. Live state: `campaign_qmem/STATE.md`.

**The question (owner, 2026-12-10).** Can the question reach the decoder as `<MEM>` slots of its own — compressed
alone, the documents still compressed WITHOUT it — at no loss of judge accuracy against today's plain-text question,
and at what question rate (tokens per slot)? Only the chat template and the answer instruction stay plain text.

**Where it stands (2026-12-11 14:40) — answer: NO at rate 8.** After one finetune epoch with the question as slots
(8 tokens per slot, about 2 slots per question), seed 42 loses **6.7 pt on documents** (95% CI −9.0 to −4.5) against
the same recipe with the question in plain text, and loses on every guard too (photos −5.3, text −6.7, mixed −4.2).
The bar was "no loss": the CI's lower bound above −3 pt. By the law, a lower bound under −4 pt closes the trained arm on
seed 42 alone, so seed 43 is not trained. The same trained model, given the question back in plain text, ties the
control (documents +0.7 pt), so the finetune did not damage the plain path: the 7 pt are the cost of reading the
question from slots. Training won back 13 of the 19.5 pt an untrained decoder loses. Still open, for the owner: whether
to try a finer question rate (the rate round, outside the 40 GPU-hour budget).

Judge accuracy everywhere = Qwen3-8B rubric judge (`scripts/judge_mm_docqa.py`), in [0, 1], ↑ better, pt = .01;
answer cap 512 tokens; differences paired per question by `scripts/paired_judge.py` (bootstrap 95% CI, McNemar).

## Gate G0 — feasibility (job 195934, PASS; decides nothing about accuracy)

20 rows per set, built through `MultimodalFineTuningCollator` with `compress_query` off and on; start checkpoint the
seed-42 control `expQ/rebuild/ft_P_s42/model`; document rate 8 tokens per slot; `PX=1003520`.

| set | rows | (a) document slots unchanged ↑ | (b) train prompt = eval prompt ↑ | question tokens (median) | question slots at rate 4 / 8 / 16 / 32 (median) | document slots per row | slot growth at rate 8 ↓ | 20× question → × slots (bar ≥ 10) ↑ |
|---|---|---|---|---|---|---|---|---|
| finetune documents rows (`mm_ft_docpages_20k_1m_teacher`) | 20 | 20/20 | 20/20 | 12.0 | 4 / 2 / 1 / 1 | 480.1 | +0.43% | 15.5 |
| documents (`mm_docqa_1500_1m`) | 20 | 20/20 | 20/20 | 11.5 | 3.5 / 2 / 1 / 1 | 434.0 | +0.50% | 13.0 |
| photos (`mm_naturalqa_1500`) | 20 | 20/20 | 20/20 | 14.5 | 4 / 2.5 / 1.5 / 1 | 49.7 | **+7.1%** | 10.5 (the 256-token compressor cap cuts 20 × 14.5 tokens) |
| text (`text_mrqa_ood_1500`) | 20 | 20/20 | 20/20 | 11.0 | 3.5 / 2 / 1 / 1 | 56.8 | +3.5% | 15.5 |

Also: unit tests 67/67; one compressor forward on a mixed batch gives only finite vectors; longest decoder prompt
583 tokens (limit 1,024); photo finetune rows leave the one-row padding path with the question as slots (100/100 →
0/100), so a photo GAIN is never credited to the question's form. Pairing check (job 195935): the control re-read on
the new code gives 100/100 identical predictions to campaign longread's file, so files on both sides of commit
251acd8 pair.

What it means: the design is separable and consistent; a question costs 2 slots at rate 8.

## Zero-shot cost — arm A (jobs 196054 / 196055; decides nothing)

The controls `ft_P_s42` / `ft_P_s43`, never trained on question slots, read with the question compressed (`QC=1`),
against the same models read with the question in plain text (campaign longread's cap-512 files). Uncompressed
decoder on the same questions: documents .824, photos .707, text .807.

| seed | set | n pairs | question as slots ↑ | plain question (control) ↑ | difference (95% CI) | McNemar slots-only / plain-only | slot growth | health |
|---|---|---|---|---|---|---|---|---|
| 42 | documents | 1,500 | .455 | .650 | **−19.5 pt** [−21.9, −17.1] | 48 / 341, p < .001 | +0.61% | OK |
| 42 | photos | 1,500 | .562 | .686 | −12.4 [−15.0, −9.7] | 108 / 294 | +5.64% | OK |
| 42 | text | 1,500 | .563 | .718 | −15.5 [−17.8, −13.1] | 67 / 299 | +3.83% | OK |
| 43 | documents | 1,500 | .439 | .646 | **−20.7 pt** [−23.1, −18.5] | 37 / 348, p < .001 | +0.61% | OK |
| 43 | photos | 1,500 | .555 | .679 | −12.5 [−15.0, −9.9] | 101 / 288 | +5.64% | OK |
| 43 | text | 1,500 | .549 | .719 | −17.0 [−19.3, −14.7] | 55 / 310 | +3.83% | OK |

Health per file: 1,500 rows judged, 0 unparseable, 0 prompt-length errors, 0 empty answers; ≤ 6 / 1,500 answers
reach 400 characters, so ≤ 0.4% can sit at the 512-token cap (bar 5%). Per source, every documents source loses
18.6-22.0 pt (infovqa −20.6 / −22.0, mpdocvqa −19.4 / −20.6, slidevqa −18.6 / −19.6). Photos: realworldqa −22 / −24, textvqa −11 / −10, vizwiz −4 / −4. Realworldqa questions carry
their own answer-format line; answers stay one or two characters with the question as slots, so the format line is
still obeyed and the loss is in understanding.

What it means: an untrained decoder does not use question slots in a QA prompt (the law's prediction, ≥ 10 pt loss,
held). This is the cost training must recover; it says nothing yet about the trained arm.

## Readback — probe R (job 196095; decides nothing, ranks the rates)

The start model `expQ/rebuild/P/model` compresses the question ALONE and is asked to write it back (autoencoding
format); 100 questions per set. Word recall = share of the question's words in the output; numbers = share of its
numbers; exact = output equals the question.

| question rate (tokens per slot) | question slots (median, documents) | documents word recall ↑ | documents numbers ↑ (35 rows) | documents exact ↑ | photos word recall ↑ | text word recall ↑ |
|---|---|---|---|---|---|---|
| 4 | 4 | .993 | 1.00 | .92 | .987 | 1.000 |
| 8 | 2 | .988 | 1.00 | .89 | .989 | .979 |
| 16 | 1 | .869 | .93 | .40 | .900 | .842 |
| 32 | 1 | .740 | .58 | .31 | .734 | .788 |

Health: **missed the law's bar** (plain-text control ≥ 95% on every set), so every number here is provisional and
decides nothing. 0 empty of 1,500 outputs. The plain-text control (the question given in clear, "repeat it") copies 100/100
documents and 100/100 text questions, but only 65/100 photos: every realworldqa question carries "Please answer
directly…" or answer options, and in clear text the model OBEYS that line instead of repeating. That is a limit of
the control prompt, not of the slots (on the other photo sources 65/67); a greedy relaunch would repeat it, so it was
not relaunched. The law's prediction (verbatim at 4 and 8,
words lost at 16-32): the shape held but not "verbatim" (exact copy .92 / .89), and it stays provisional with the cell.

What it means: rate 8 keeps the question's wording and numbers as well as rate 4, at half the slots; rates 16 and 32
lose words and numbers. Rate 8 is the right first rate to train.

## Gate 1 — 20-step finetune smoke (job 196096; plumbing, decides nothing)

`scripts/qmem/ft_qc.sbatch 42 8 20`: 1,280 rows (0.046 epoch). Config check 5 differences, 0 unexpected; resolved
`compress_query: true`; 0 NaN; 96.5 s per step.

| step (rows seen) | train loss, question as slots ↓ | train loss, control smoke 194988 ↓ | gap |
|---|---|---|---|
| 10 (640) | .809 | .515 | +.294 |
| 20 (1,280) | .724 | .519 | +.205 |
| held-out loss at the end | .565 | .428 | +.137 |

What it means: the plumbing works (4 of the gate's 5 bars); the 5th bar, "loss beside the control smoke", was MISSED.
The run starts where the zero-shot read says it should (higher loss) and the gap shrinks within 1,280 rows; the owner
saw these numbers and released the full run.

## Mid-run check — seed 42 (job 196239; decides nothing, gates the seed-43 start)

Same start model, same rows in the same order, same 64 held-out rows (split drawn before training from numpy seed 42
in `pisco/train.py`; not checked row by row). Control = `expQ/rebuild/ft_P_s42` (question in plain text).

| step (rows seen, epoch) | train loss, question as slots ↓ | train loss, control ↓ | gap ↓ |
|---|---|---|---|
| 10 (640, 0.02) | .881 | .575 | +.306 |
| 20 (1,280, 0.05) | .727 | .535 | +.192 |
| 50 (3,200, 0.11) | .566 | .428 | +.138 |
| 100 (6,400, 0.23) | .525 | .421 | +.104 |
| 110 / 120 / 130 / 140 (7,040-8,960, 0.25-0.32) | .507 / .534 / .534 / .486 | .394 / .432 / .430 / .373 | +.113 / +.102 / +.104 / +.113 |
| 200 / 300 / 400 (12,800 / 19,200 / 25,600, 0.46 / 0.69 / 0.92) | .503 / .535 / .511 | .410 / .426 / .447 | +.093 / +.108 / +.064 |
| last 10 logs (steps 340-430, 0.78-0.99) | .480 | .392 | +.087 |
| held-out loss at step 100 | .513 | .365 | **+.148** |

**Documents preview of the step-100 model** (job 196289, question as slots, n 1,500 paired; decides nothing — a
quarter-trained arm against FINISHED models, so it under-states the arm). Documents 8 tokens per slot (107.7 slots per
page), question 8 tokens per slot (median 2 slots); slot growth +0.61%.

| model read with the question as slots | documents judge accuracy ↑ | compared with | its judge accuracy ↑ | difference (95% CI) | McNemar this-only / other-only | answers ≥ 400 chars ↓ | health |
|---|---|---|---|---|---|---|---|
| seed 42 after 6,400 rows | .538 | control `ft_P_s42`, finished, plain question | .650 | **−11.2 pt** [−13.4, −8.9] | 80 / 248, p < .001 | 2 / 1,500 | OK |
| seed 42 after 6,400 rows | .538 | the control itself read with the question as slots (zero-shot, 196054) | .455 | **+8.3 pt** [+5.9, +10.7] | 228 / 103, p < .001 | 2 / 1,500 | OK |

Per source vs the control: infovqa .414 vs .522 (−10.8), mpdocvqa .604 vs .710 (−10.6), slidevqa .596 vs .718
(−12.2). Uncompressed decoder on the same questions .824. Health: 1,500 judged, 0 unparseable, 0 prompt-length
errors, 0 empty answers, `compress_query` true, slots = control + question.

What it meant: after 0.23 epoch the decoder had won back about 8 of the 19.5 pt the zero-shot read lost, and the
train-loss gap then stayed near .10 to the end of the epoch. The law's bar for starting seed 43 at step 100 (held-out
gap under .137) MISSED by .011; the owner chose (2026-12-11 03:32, 0 GPU-h) to train seed 43 only if seed 42 passed
gate 2 on its own. It did not (below), so seed 43 was never trained.

## Gate 2 — accuracy, seed 42 (jobs 196239 finetune + 196240 reads; FAIL → arm closed, seed 43 not trained)

Model `expQ/qmem/ft_qc_s42/model`: start `expQ/rebuild/P/model`, 28,000 rows = 1 epoch, the control's recipe plus
`+collator_kwargs.compress_query=true` (config check: 4 differences, 0 unexpected). Read with the question as slots
(`QC=1`) against the control `ft_P_s42` read with the question plain (campaign longread's cap-512 files; mixed set:
campaign qcomp's file). Compression: documents 8 tokens per slot = 107.7 slots per page; question 8 tokens per slot,
median 2 slots on documents. Seed floor = |control s42 − control s43| on that set at cap 512.

| set | n pairs | question as slots ↑ | control, plain question ↑ | difference (95% CI) | McNemar slots-only / plain-only, p | seed floor | uncompressed ↑ | slot growth | longest answer (chars; 512 tokens ≈ 1,500+) | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **documents** | 1,500 | .583 | .650 | **−6.7 pt** [−9.0, −4.5] | 110 / 210, p < .001 | 0.4 | .824 | +0.61% | 383 | OK | **FAIL** (bound < −3; < −4 closes the arm) |
| photos (guard) | 1,500 | .633 | .686 | −5.3 [−7.7, −2.9] | 131 / 211, p < .001 | 0.7 | .707 | +5.64% | 601 | OK | FAIL (bound < −3) |
| text (guard) | 1,500 | .651 | .718 | −6.7 [−9.0, −4.5] | 101 / 202, p < .001 | 0.1 | .807 | +3.83% | 542 | OK | FAIL (bound < −3) |
| mixed text + image (guard) | 500 | .622 | .664 | −4.2 [−8.2, −0.4] | 38 / 59, p = .04 | 1.8 | — | +0.40% | 938 | OK | FAIL (bound < −3) |

Per source, documents: infovqa .444 vs .522 (−7.8), mpdocvqa .664 vs .710 (−4.6), slidevqa .642 vs .718 (−7.6).
Photos: realworldqa −10.6, textvqa −5.0, vizwiz −0.4. Text: DROP −16.4, TextbookQA −12.8, BioASQ −4.0, DuoRC −5.6,
RelationExtraction −2.0, RACE +0.4. Mixed: infovqa −10.2, mpdocvqa −3.6, slidevqa +1.2.

Known-positive (blocking): the uncompressed decoder beats the control on documents by +17.4 pt [+15.1, +19.7]
(309 / 48), above the +10 bar, so the judge and pairing register a real difference. Health: every row judged,
0 unparseable, 0 prompt-length errors, 0 empty answers, `compress_query` true on the four files, slots = control +
question; no answer is near the 512-token cap (bounded by characters, longest 938; the tokenizer count was not run). Training
health (job 196239): 437/437 steps, 0 NaN, config check clean; the law's loss bar MISSED (last-10 train loss .480 vs
control .392). Not relaunched: the excess is the arm's own effect (the `QC=0` read below ties the control), so the
training-health part of this gate is provisional.

Beside the gate, deciding nothing:

| read | n pairs | judge accuracy ↑ | compared with | its judge accuracy ↑ | difference (95% CI) | McNemar, p |
|---|---|---|---|---|---|---|
| same model, question plain (`QC=0`), documents | 1,500 | .657 | control | .650 | +0.7 [−1.3, +2.6] | 112 / 102, p = .54 |
| same model, question plain (`QC=0`), text | 1,500 | .743 | control | .718 | +2.5 [+0.7, +4.2] | 108 / 71, p = .007 |
| same model: question as slots vs plain, documents | 1,500 | .583 | itself, plain | .657 | −7.3 [−9.4, −5.5] | 58 / 168, p < .001 |
| finished model vs its step-100 copy (6,400 rows), documents, both as slots | 1,500 | .583 | step 100 | .538 | +4.5 [+2.5, +6.5] | 157 / 89, p < .001 |
| finished model vs the untrained control read as slots (zero-shot), documents | 1,500 | .583 | zero-shot | .455 | +12.9 [+10.5, +15.1] | 269 / 76, p < .001 |

Where the loss sits (descriptive; a cut made after the result, no CI, no known-positive, decides nothing; the 4+ slots
and photo figures were counted in the gate-2 wake and are not recorded in the grid). Documents, by the question's own
slots: 1 slot (73 questions) −15.1 pt, 2 slots (764) −4.3, 3 slots (432) −8.1, 4+ slots (231) −8.9. Photos: questions
over 25 words (301, mostly realworldqa with answer options) −15.0, shorter ones −2.7 to −8.9. The loss is spread over
every length; no single question shape explains it.

Held-out loss, question as slots vs control at the same step (64 rows, one seed): step 100 .513 vs .365 (+.148),
200 .459 vs .360 (+.099), 300 .436 vs .374 (+.062), 400 .476 vs .365 (+.111), 437 .454 vs .369 (+.085). The
narrowing seen at step 300 did not hold; the gap ends at about the train-loss gap (+.087).

What it means for "the question as slots": at rate 8 and one finetune epoch, the decoder reads a question from slots
markedly worse than from text (−7 pt), on documents, photos, text and mixed alike. The question's words are in the
slots (provisional: readback .988 at rate 8, probe R, whose health check failed on photos), so the loss is in how the decoder uses them, not in what the compressor kept.
The law's prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") was wrong on
documents; text lost as much as documents.

## The rate

| question rate (tokens per slot) | question slots, documents (median) | readback, documents word recall ↑ | zero-shot documents ↑ (s42 / s43) | trained documents ↑ | verdict |
|---|---|---|---|---|---|
| 4 | 4 | .993 | — | — | not trained; the owner decides (rate round outside the budget) |
| 8 | 2 | .988 | .455 / .439 (control .650 / .646) | seed 42: .583 vs control .650 = −6.7 pt [−9.0, −4.5] | **FAIL** at seed 42; closed, seed 43 not trained |
| 16 | 1 | .869 | — | — | loses words |
| 32 | 1 | .740 | — | — | loses words and numbers |
