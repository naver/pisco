# The question as `<MEM>` slots — campaign qmem

Rewritten (never appended) whenever a gate decides. Law: `campaign_qmem/CAMPAIGN.md`. Live state: `campaign_qmem/STATE.md`.

**The question (owner, 2026-12-10).** Can the question reach the decoder as `<MEM>` slots of its own — compressed
alone, the documents still compressed WITHOUT it — at no loss of judge accuracy against today's plain-text question,
and at what question rate (tokens per slot)? Only the chat template and the answer instruction stay plain text.

**Final answer (campaign closed 2026-12-16): NO, not at no loss, after one finetune epoch, at any recipe tried (seed
42, one seed per recipe; each closed on seed 42 by the law).** Documents judge accuracy, question as slots − the same
recipe with the question in plain text (control .650), n 1,500 paired:

| recipe (one change at a time) | question compression rate (tokens per slot) | question slots (median, documents) | documents judge accuracy ↑ | difference vs plain-question control (95% CI) | gap to the uncompressed decoder (.824) ↓ | bar: lower bound above −3 pt |
|---|---|---|---|---|---|---|
| control: question in plain text | — | 0 | .650 | — | −17.4 pt | reference |
| untrained decoder (zero-shot) | 8 | 2 | .455 | −19.5 pt [−21.9, −17.1] | −36.9 pt | decides nothing |
| finetune, question as slots (gate 2) | 8 | 2 | .583 | −6.7 pt [−9.0, −4.5] | −24.1 pt | FAIL |
| same, 4× more question slots (gate 3) | 2 | 8 | .609 | −4.1 pt [−6.4, −2.1] | −21.5 pt | FAIL |
| same, the model first writes the question back in words, then answers (gate 4) | 2 | 8 | .618 | **−3.2 pt [−5.3, −1.3]** | −20.6 pt | FAIL |

Documents themselves stay at compression rate 8 (107.7 slots per page) in every row.

Every step helped a little (rate 8 → 2: +2.5 pt, a row not paired across the 2026-12-11 code update; restating:
+0.9 [−1.3, +3.1], same code, not significant) but none reached the bar. The loss sits mostly on infographics (infovqa −6.6 pt with restating; multi-page and slide documents −1.6 / −1.4).
The guards (photos, text, mixed) also lose 2-3 pt with restating, paired on a fresh control read. The question's words
are in the slots (a plain-question decoder given the slots' readback loses only 0.5 pt, Round 2 D2), and the
restating model writes them back word for word on 98.5% of documents questions — yet it still answers 3.2 pt worse.
So the remaining loss is not in losing the question's words; where it is was not isolated. Untried candidates,
for a later round if the owner wants one (each one change): distillation from the plain-question model, question-as-slots
rows in stage 2, the question's first words kept plain, a marker telling question slots from document slots (needs
`pisco/**` code).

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

Where the loss sits: see Round 2, probe D5 (per-cut paired differences with CIs).

Held-out loss, question as slots vs control at the same step (64 rows, one seed): step 100 .513 vs .365 (+.148),
200 .459 vs .360 (+.099), 300 .436 vs .374 (+.062), 400 .476 vs .365 (+.111), 437 .454 vs .369 (+.085). The
narrowing seen at step 300 did not hold; the gap ends at about the train-loss gap (+.087).

What it means for "the question as slots": at rate 8 and one finetune epoch, the decoder reads a question from slots
markedly worse than from text (−7 pt), on documents, photos, text and mixed alike. The question's words are in the
slots (provisional: readback .988 at rate 8, probe R, whose health check failed on photos), so the loss is in how the decoder uses them, not in what the compressor kept.
The law's prediction for the trained arm ("ties within ±1.5 pt on documents, loses most on text") was wrong on
documents; text lost as much as documents.

## Round 2 — why the question slots lose (owner 2026-12-11; inference only; complete 2026-12-12)

Every probe reads the arm-Q model (`expQ/qmem/ft_qc_s42/model`, question as slots) and the control (`ft_P_s42`,
question plain), answer cap 512, documents and text, paired per question. One launcher `scripts/qmem/round2.sbatch`,
three chained cells: plumbing smoke (job 196394, PASS) → build the probe sets (job 196395, done) → reads (job 196396:
D4 and 6 of the 9 reads, preempted on `gpu-be` at 2026-12-11 23:32, requeued by SLURM, the last 3 reads 05:03-06:12 on
2026-12-12, COMPLETED 0:0). A first chain (196361-196363) died in the smoke after 10 s on a bug in `round2_build.py`
(fixed 2026-12-11 17:3x); nothing ran. Round 2 cost ≈ 7.1 GPU-h (smoke 0.25, build 1.8, reads 5.0, identity 0.08).

| probe | question it answers | how | n | known positive (else it decides nothing) | cell |
|---|---|---|---|---|---|
| D1 | is the question used at all? | every row's question replaced by another row's of the same source (never one sharing a page), answers unchanged; arm Q with slots, control plain | 1,500 per set | the control drops ≥ 20 pt on documents | 196395 → 196396 |
| D2 | is the question's information lost at compression? | each question compressed alone at 8 tokens per slot by the start model, read back as text, given to the control as a plain question | 1,500 per set | law: the control on the true question = its recorded file (.650 documents); added (known_issues): the same at 32 tokens per slot (readback word recall .74) must drop the control (CI below 0) | 196395 → 196396 |
| D3 | did the finetune keep the question readable from slots? | readback at rate 8 by arm Q, the control and the start model, on the same 100 questions per set; plain "repeat the question" as health | 100 per set | law: the start model's recorded .988 word recall (probe R, documents, rate 8) reproduced in the same job; added: each model's plain repeat ≥ 95% exact | 196395 |
| D4 | does the question steer attention to the right page? | attention of the answer-start position on each page's slots (mean over full-attention layers): share on the gold page, and pick@1 (most-attended page is gold) | 1,500 documents | law: the control's pick@1 ≥ .40 (chance 25% with 4 pages + 15 pt); also read against per-row chance (gold pages / pages) | 196396 |
| learning curve | would more of the same training close the gap? | arm Q's step-400 checkpoint read with slots on documents, beside step 100 and the final | 1,500 | — | 196396 |
| D5 | where does the loss sit? | per-cut paired difference on the gate-2 files (no new cell; gold-page position comes with 196395) | 1,500 | — | done (descriptive) |

How each outcome points (written in the law before the cells): D2 ≈ control → the slots hold the question, the loss is in
READING them → change the training task; D2 near arm Q → information is lost at compression → change the compressor side
(rate 4, or question-like short texts in stage 2). A small D1 drop or a lower D4 pick@1 for arm Q → the decoder does not
use the question slots to find the page.

The 9 eval reads of job 196396 ran after the merge of the code-review fixes (commit 9ac6bf7, 2026-12-11 19:53;
`eval_mm_4b.sh` and `pisco/mm_collator.py` changed, the eval path only in error handling). They pair with the older
files (control, arm Q's gate-2 reads) because the identity cell passed: job 196494, the control on 100 documents rows
on the new code, 100 / 100 identical predictions, `<MEM>`s and prompt tokens vs its recorded file.

**Results** (`scripts/qmem/round2_report.py`, `expQ/qmem/round2/round2_report.json`; 95% bootstrap CI over questions,
McNemar discordant pairs new-only / reference-only; one seed, so every line is provisional). Health of all 9 reads
(`scripts/qmem/round2_health.py`, `expQ/qmem/round2/round2_health.json`, 9 / 9 PASS): 1,500 / 1,500 judged,
0 unparseable, question-as-slots flag as launched, 0 prompts over the decoder limit, 0 GPU errors; answers possibly at
the 512 cap ≤ 0.33% (≤ 5 of 1,500 predictions reach 512 characters, an upper bound; bar 5%); `<MEM>` totals row for row
= the control's document slots, plus, for a slots read, the same question slots arm Q's own file gives that question
(1,500 / 1,500 per read).

| probe | number | n (job) | what it says |
|---|---|---|---|
| D1 documents | judge accuracy ↑ with another row's question − with its own: control .063 vs .650 = **−58.7 pt** [−61.4, −56.0] (29 / 909); arm Q .046 vs .583 = **−53.7** [−56.6, −51.0] (27 / 833). Arm Q's drop − control's = +4.9 [+2.3, +7.5]. Known positive (control drops ≥ 20 pt) PASS | 1,500 (196396) | both models depend on the question almost entirely; arm Q does use its question slots. Its drop is 5 pt smaller only because it starts 6.7 pt lower |
| D1 text | control .109 vs .718 = **−60.9** [−63.6, −58.1] (46 / 960); arm Q .089 vs .651 = **−56.2** [−59.1, −53.5] (43 / 886). Arm Q's drop − control's = +4.7 [+1.9, +7.5] | 1,500 (196396) | same as documents: both models depend on the question; arm Q's smaller drop comes from its lower start |
| D2 documents | control given the question rebuilt as text from the START model's rate-8 slots − control on the true question: .645 vs .650 = **−0.5 pt** [−1.1, +0.1] (8 / 16, p .15). 87.2% of questions come back exactly (−0.1 pt there); the 192 altered ones −3.6 [−8.9, +1.0]. Graded known positive: from rate-32 slots .410 vs .650 = −24.0 [−26.4, −21.7] (altered rows −30.4) — PASS | 1,500 (196396) | **rate-8 slots of the start model hold the question**: a decoder that gets their content as text loses half a point at most |
| D2 text | same on text: .709 vs .718 = **−0.9 pt** [−1.7, −0.2] (10 / 24, p .02). 87.0% exact copies (1,305 rows, −0.2); the 195 altered ones −6.2 [−11.8, −0.5]. Graded known positive: rate 32 .532 vs .718 = −18.6 [−20.8, −16.5] — PASS | 1,500 (196396) | a measurable but small cost (inside the house "no effect" band of ±3 pt, below the 1.2 pt noise band), all of it on the 13% of questions the readback alters; 7 times smaller than arm Q's −6.7 on the same questions |
| learning curve | arm Q documents with slots − control: step 100 (6,400 rows) −11.2 [−13.4, −8.9]; step 400 (25,600 rows) **−7.1** [−9.5, −4.8]; final 437 (28,000 rows, 1 epoch) −6.7 [−9.0, −4.5]. Final − step 400 (same model) +0.5 [−0.7, +1.6] | 1,500 (196289, 196396, 196240) | the gap closed fast early; it is flat over the last 37 steps only (2,400 rows, 0.085 epoch) at the tail of a decaying learning rate, so this cannot rule out that a longer run would close more of it |
| D4 | pick@1 (most-attended page is gold) ↑: control .987 vs arm Q .985 = −0.2 pt [−0.8, +0.4] (9 / 12 discordant, p .66); gold-page attention share ↑ .779 vs .780. Known positive PASS: .987 vs chance .26, gold pages spread over positions 0-3 (357 / 395 / 412 / 411), so not a position artefact | 1,500 documents (196396) | the question slots steer attention to the right page as well as the plain question: the loss is NOT in finding the page. Arm Q puts less attention on the question (.108 vs .147) and more on the document slots (.485 vs .432) |
| D3 | readback at 8 tokens per slot, exact copy ↑ / word recall ↑. Documents: start model .87 / .990 (probe R .988: known positive reproduced), control .77 / .981, arm Q .21 / .911. Text: start .83 / .979, control .70 / .972, arm Q .44 / .946. Plain "repeat the question" ≥ .99 exact for every model | 100 per set (196395) | arm Q's finetune made its own question slots much harder to copy back than the control's (documents exact .21 vs .77); no CI yet |

**Reading (documents and text agree; one seed):** the question is kept in the start model's slots (D2), the decoder
uses it (D1), and it finds the right page with it (D4); what is left is how the decoder uses the question's exact
wording while it answers — consistent with D3 (arm Q's own slots copy back worse) and with D5 (largest losses where
exact words decide: DROP, TextbookQA), not proven by them. By the law's reading written before the cells, that points to
the training task (candidates i-iv), not to a finer question rate (candidate vi needed D2 to show loss; it does not).
**Limit:** D2 reads the START model's slots, as the law set it. Arm Q's finetune also trained its compressor, and its
own slots are read only through D3 (n 100, no CI), where arm Q copies the question back much worse (documents exact
.21 vs the control's .77). D3 cannot tell "arm Q's slots lost the wording" from "arm Q's decoder, finetuned on QA only,
no longer copies from question slots". So "the loss is in reading" is shown for the start model's slots and only
consistent with the data for arm Q's own.
**Learning curve:** most of the gap closed early (−11.2 at 0.23 epoch, −7.1 at 0.91, −6.7 at 1 epoch); the last 0.085
epoch at a decaying learning rate moved +0.5 [−0.7, +1.6], which cannot rule out that a longer run closes more.
At the owner checkpoint (2026-12-12, answered 2026-12-14) the ranked candidates were: about 6-7 question slots
(chosen, now arm Q2), restate-then-answer rows, distillation from the plain-question model, question-as-slots rows in
stage 2, the question's first words plain. The owner's three additions were: about 8 question slots (rate 2; project
Reranking's design, where a fixed 8 slots cost a text reranker −4.3 pt nDCG@10 zero-shot, job 192243, and −3.0 trained
on one set, against our −19.5 / −6.7 with about 2 slots), a reranking read of arm Q in that project's harness, and a
plain-text enrichment ceiling (question + a short LLM expansion, or + feedback text from the top page, read by the
control in plain text; caveat: D4 says the compressed question already finds the page, what it loses is detail).

**D5 — where the loss sits** (arm Q with slots − control plain; descriptive, a cut made after the result, decides
nothing; `scripts/qmem/round2_report.py` on job 196240's files, 95% bootstrap CI over questions, 2,000 resamples):

| set | cut | bucket (n) | arm Q ↑ | control ↑ | difference (95% CI) |
|---|---|---|---|---|---|
| documents | question slots | 1 (73) / 2 (764) / 3 (432) / 4+ (231) | .644 / .630 / .553 / .468 | .795 / .673 / .634 / .558 | −15.1 [−26.0, −6.8] / −4.3 [−7.6, −1.2] / −8.1 [−12.5, −3.5] / −9.1 [−15.2, −3.5] |
| documents | answer type | number (723) / words (774) | .533 / .629 | .588 / .707 | −5.5 [−8.9, −2.2] / −7.8 [−10.9, −4.5] |
| documents | source | infovqa / mpdocvqa / slidevqa (500 each) | .444 / .664 / .642 | .522 / .710 / .718 | −7.8 [−11.8, −3.8] / −4.6 [−8.6, −0.6] / −7.6 [−11.6, −4.0] |
| text | source | DROP / TextbookQA / DuoRC / BioASQ / RelationExtraction / RACE (250 each) | .452 / .716 / .524 / .844 / .812 / .556 | .616 / .844 / .580 / .884 / .832 / .552 | −16.4 [−22.8, −10.0] / −12.8 [−18.0, −7.6] / −5.6 [−12.0, +0.8] / −4.0 [−7.6, −0.4] / −2.0 [−6.4, +2.8] / +0.4 [−5.2, +6.4] |
| text | question slots | 1 (216) / 2 (1,047) / 3 (196) / 4+ (41) | .519 / .669 / .668 / .805 | .565 / .735 / .760 / .878 | −4.6 [−11.1, +1.9] / −6.7 [−9.5, −3.9] / −9.2 [−14.8, −3.1] / −7.3 [−17.1, +2.4] |

Reading (descriptive): the loss is everywhere, not in one question shape. On text it is largest where the exact
words of the question decide the answer: DROP (comparisons between named people, "who had more punt return yards,
McLemore or Walker?") and TextbookQA (definition cues, "anything that has mass and volume" → matter). RACE (questions
about one short story) loses nothing. On documents, 1-slot and long (3+ slot) questions lose most.

## Gate 3 — the question at compression rate 2, seed 42 (jobs 198502 smoke, 198503 finetune, 198805 reads; FAIL → closed, seed 43 not trained)

Model `expQ/qmem/ft_qc_s42_r2/model`: arm Q's recipe with ONE change, the question's compression rate 8 → 2
(`+collator_kwargs.query_compr_rate=2`; config check 5 differences, 0 unexpected). Trained after merge 9ac6bf7 (listed
difference, no effect on the batches). Read with the question as slots at rate 2 (`QC=1 QCR=2`) against the control
`ft_P_s42` read with the question plain. Documents stay at compression rate 8 = 107.7 slots per page.

| set | n pairs | question as slots, rate 2 ↑ | control, plain question ↑ | difference (95% CI) | McNemar slots-only / plain-only, p | seed floor | uncompressed ↑ | gap to uncompressed ↓ | question slots (median) | slot growth | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **documents** | 1,500 | .609 | .650 | **−4.1 pt** [−6.4, −2.1] | 102 / 164, p < .001 | 0.4 | .824 | −21.5 pt | 8 | +2.1% | OK | **FAIL** (bound < −4 closes the arm) |
| photos (guard) | 1,500 | .645 | .686 | −4.1 [−6.1, −1.9] | 110 / 171, p < .001 | 0.7 | .707 | −6.2 | 6 | +19.8% | OK | not paired at the gate (identity 76 / 100); same number against the fresh control read of job 199780 |
| text (guard) | 1,500 | .671 | .718 | −4.7 [−6.7, −2.5] | 96 / 166, p < .001 | 0.1 | .807 | −13.6 | 6 | +12.4% | OK | not paired at the gate (identity 98 / 100); same number against the fresh control read |
| mixed text + image (guard) | 500 | .642 | .664 | −2.2 [−5.6, +1.0] | 29 / 40, p = .23 | 1.8 | — | — | 8 | +1.4% | OK | not paired at the gate (identity 92 / 100); same number against the fresh control read |

Per source, documents: infovqa .446 vs .522 (−7.6 [−11.2, −4.0]), mpdocvqa .684 vs .710 (−2.6 [−6.8, +1.6]), slidevqa
.696 vs .718 (−2.2 [−5.4, +1.2]): infographics carry most of the loss. Answers are as long as the control's (mean 14.8
characters both), so the loss is not a change of answer style. Known positive: uncompressed − control on documents
+17.4 pt [+15.1, +19.7] (309 / 48), above the +10 bar. Health (`scripts/qmem/q2_read.py`, `expQ/qmem/q2/q2_read.json`):
6 / 6 reads PASS — every row judged, 0 unparseable, flag and rate as launched, 0 prompts over the decoder limit,
0 GPU errors, ≤ 0.2% of answers can reach the 512 cap (characters, upper bound), `<MEM>`s = control + question slots on
every row, and more question slots than at rate 8 on every row.

Training health (job 198503): 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config check clean, last-10 train loss
.437 ≤ the owner's .480 bar (control .392, arm Q .479).

| step (rows seen, epoch) | train loss, rate 2 ↓ | train loss, rate 8 (arm Q) ↓ | train loss, control ↓ | held-out loss rate 2 / rate 8 / control ↓ |
|---|---|---|---|---|
| 10 (640, 0.02) | .832 | .881 | .575 | — |
| 50 (3,200, 0.11) | .520 | .566 | .428 | — |
| 100 (6,400, 0.23) | .465 | .525 | .421 | .410 / .513 / .365 |
| 200 (12,800, 0.46) | .467 | .503 | .410 | .370 / .458 / .360 |
| 400 (25,600, 0.92) | .475 | .511 | .447 | .351 / .476 / .365 |
| 437 (28,000, 1.0) | last-10 .437 | last-10 .479 | last-10 .392 | .346 / .454 / .369 |

The rate-2 model's held-out loss ends BELOW the control's (.346 vs .369) while its judge accuracy is 4.1 pt lower:
teacher-forced loss on 64 finetune rows does not see what the judge sees here (unexplained, one seed, decides nothing).

Beside the gate, deciding nothing:

| read | n pairs | judge accuracy ↑ | compared with | its judge accuracy ↑ | difference (95% CI) | McNemar, p | paired across the code update? |
|---|---|---|---|---|---|---|---|
| rate 2 − rate 8 (arm Q, 196240), documents, both as slots | 1,500 | .609 | rate 8 | .583 | +2.5 [+0.3, +4.8] | 166 / 128, p = .031 | **no** (arm Q re-read 85 / 100) |
| rate 2 − rate 8, photos / text / mixed | 1,500 / 1,500 / 500 | .645 / .671 / .642 | rate 8 | .633 / .651 / .622 | +1.3 [−0.9, +3.5] / +2.1 [+0.1, +4.2] / +2.0 [−1.6, +5.8] | p .25 / .07 / .34 | **no** (text 96 / 100; photos, mixed not re-read) |
| same model, question plain (`QC=0`), documents | 1,500 | .645 | control | .650 | −0.5 [−2.5, +1.5] | 113 / 120, p = .69 | yes (196494, 100 / 100) |
| same model, question plain (`QC=0`), text | 1,500 | .700 | control | .718 | −1.8 [−3.7, +0.1] | 86 / 113, p = .07 | **no** (98 / 100) |
| step-100 copy (6,400 rows, 0.23 epoch; job 198804), documents, as slots | 1,500 | .601 | control | .650 | −4.9 [−7.3, −2.7] | 108 / 182, p < .001 | yes (196494) |
| finished − its step-100 copy, documents | 1,500 | .609 | step 100 | .601 | +0.8 [−1.2, +2.7] | 115 / 103, p = .46 | both after the update |
| zero-shot at rate 2: the control never trained on slots (arm A2, job 198504), documents / photos / text | 1,500 each | .475 / .577 / .586 | control | .650 / .686 / .718 | −17.5 [−19.7, −15.1] / −10.9 [−13.5, −8.3] / −13.2 [−15.4, −11.1] | p < .001 | documents yes; photos, text **no** |

**Pairing across the code update (merge 9ac6bf7, 2026-12-11).** The rate-2 reads ran after it; the control's photos /
text / mixed files and arm Q's reads ran before it. The law pairs a set across the update only if today's code re-reads
100 of its questions with 100 / 100 identical answers. Identity re-check, job 199242 (one job, homer-018, 100 questions
per set, no judge; `scripts/qmem/identity2.sbatch`): control with the question plain — photos **76 / 100**, text
**98 / 100**, mixed **92 / 100**; arm Q with question slots — documents **85 / 100**, text **96 / 100**. Every read had
the same `<MEM>` count and the same prompt length on all 100 rows, so the inputs did not change. Documents with the
question plain gave 100 / 100 twice (jobs 195935, 196494): the gate-3 documents row stands. Every other set was
reported **not paired** (law). **Later evidence (job 199780, 2026-12-16):** the control read again in full on today's
code (homer-010) gives predictions identical to its recorded files on 1,500 / 1,500 photos, 1,500 / 1,500 text and
500 / 500 mixed questions. So the update does not change the control's reads, and the identity cell's mismatches came
from that cell itself (it ran on homer-018, 100-row limit); the cause inside it stays untested. Differing answers there
were small wording changes ("60" vs "60%", a 4-item vs 5-item list) or long photo descriptions.

What it means for "the question as slots": compression rate 2 instead of 8 (four times more question slots) costs 4.1 pt
on documents instead of 6.7 (the paired rate-2 − rate-8 row is not licensed across the code update), and the model gets
there within a quarter epoch, then stops improving. Photos and text lose about as much (not paired); the plain path of
the same model is intact on documents (−0.5). The rate knob alone does not
reach "no loss" at one epoch.

## Gate 4 — restate-then-answer at compression rate 2, seed 42 (jobs 199516 data check, 199517 finetune, 199780 reads; FAIL → closed, campaign closed)

**Why (owner's choice, 2026-12-15).** Round 2 showed the slots still hold the question: the plain-question control,
given the question rebuilt as text from the start model's rate-8 slots, lost only 0.5 pt [−1.1, +0.1] on documents
(87% of questions came back word for word). The finetuned question-slot models lose more (−6.7 at rate 8, −4.1 at
rate 2), so the loss is in how the decoder uses the slots while answering. A model trained to write the question back
first gets a plain copy of it in its own output, then answers from that copy.

**The one change vs gate 3.** The training target becomes `Question: <the question>\nAnswer: <the original answer>`
instead of `<the original answer>`: same 28,000 rows in the same order, every other column byte-identical
(`data/qmem_restate_{docpages,natural}`, `scripts/qmem/restate_build.py`). Question at compression rate 2, documents at
rate 8 (107.7 slots per page), seed 42, start model, learning rate, batch, pixel budget and code: all as gate 3. At eval
the restatement is cut off (`scripts/qmem/restate_strip.py`) before the unchanged judge, which sees only the original
question and the answer. Photos / text / mixed pair against the control read fresh in the same job, same code and
machine (owner, 2026-12-15 20:10); documents pair against the recorded control file (identity 196494, 100 / 100).

| set | n pairs | restated ↑ / word for word ↑ | restate judge accuracy ↑ | control judge accuracy ↑ | difference (95% CI) | McNemar restate-only / control-only, p | seed floor | uncompressed ↑ | gap to uncompressed ↓ | vs rate 2 without restating (95% CI) | slot growth | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **documents** | 1,500 | 100.0% / 98.5% | .618 | .650 | **−3.2 pt** [−5.3, −1.3] | 89 / 137, p = .002 | 0.4 | .824 | −20.6 pt | +0.9 [−1.3, +3.1] | +2.1% | OK | **FAIL** (bound < −4: arm closed, campaign closes) |
| photos (guard) | 1,500 | 98.8% / 84.3% | .665 | .686 (fresh) | −2.1 [−3.9, −0.3] | 81 / 113, p = .026 | 0.7 | .707 | −4.2 | +1.9 [−0.3, +4.1] | +19.8% | OK | FAIL (bound < −3) |
| text (guard) | 1,500 | 100.0% / 98.9% | .689 | .718 (fresh) | −2.9 [−4.9, −0.7] | 109 / 152, p = .009 | 0.1 | .807 | −11.8 | +1.8 [−0.7, +4.1] | +12.4% | OK | FAIL (bound < −3) |
| mixed text + image (guard) | 500 | 100.0% / 98.4% | .644 | .664 (fresh) | −2.0 [−5.2, +1.2] | 29 / 39, p = .28 | 1.8 | — | — | +0.2 [−3.2, +3.8] | +1.4% | OK | FAIL (bound < −3) |

Per source, documents: infovqa .456 vs .522 (−6.6), mpdocvqa .694 vs .710 (−1.6), slidevqa .704 vs .718 (−1.4) —
the same shape as gate 3 (infographics carry the loss). Known positive: uncompressed − control on documents +17.4 pt
[+15.1, +19.7] (309 / 48), above the +10 bar. Read health (`scripts/qmem/restate_read.py`,
`expQ/qmem/ft_qr_s42/eval/restate_read.json`): 10 / 10 reads PASS — every row judged, 0 unparseable, flags as launched,
restatement cut on every arm read, ≤ 0.53% of raw generations reach 512 characters, `<MEM>` counts equal arm Q2's row
for row, 0 prompts over the decoder limit, 0 GPU errors. Answers after the cut average 13.8 characters (rate 2 without
restating: 14.8), so the restatement did not change the answer style. Training health (job 199517): 437 / 437 steps =
28,000 rows = 1 epoch in 12:00 h, 0 NaN, config check 0 unexpected, last-10 training loss .160 (bar ≤ .480; it includes
the easy restated tokens, so it is never compared with rate 2's .437), held-out loss .179 → .167.

Beside the gate, deciding nothing:

| read | n pairs | judge accuracy ↑ | compared with | its judge accuracy ↑ | difference (95% CI) | McNemar, p |
|---|---|---|---|---|---|---|
| documents, restated word for word / altered (cut after the result) | 1,478 / 22 | .618 / .591 | control | .652 / .545 | −3.3 / +4.5 (no CI; 22 rows) | — |
| step-100 copy (6,400 rows, 0.23 epoch), documents, as slots | 1,500 | .601 | control | .650 | −4.9 [−7.2, −2.9] | 93 / 167, p < .001 |
| same model, question plain (`QC=0`), documents | 1,500 | .639 | control | .650 | −1.1 [−3.1, +0.7] | 99 / 116, p = .28 |
| same model, question plain (`QC=0`), text | 1,500 | .684 | control (fresh) | .718 | −3.4 [−5.3, −1.4] | 85 / 136, p = .001 |
| fresh control − recorded control, photos / text / mixed | 1,500 / 1,500 / 500 | .686 / .718 / .664 | recorded | same | 0.0 (identical predictions on every row) | — |

**Prediction (written before the cells), marked:** restating learned (≥ 95% of rows, ≥ 85% word for word) — HELD
(100% / 98.5% on documents). Documents ≈ −2 pt with the lower bound near −4 — WRONG on the low side: −3.2 with the bound
at −5.3. "A miss of the −3 bar is more likely than a pass" — HELD. ≈ +2 pt over rate 2 without restating — WRONG:
+0.9, not significant.

What it means for "the question as slots": the model learns to write the question back almost perfectly from its 8
slots, and still answers 3.2 pt worse than with the question in plain text. Restating closes about a fifth of the
rate-2 gap at most (+0.9, CI includes 0). With the question plain, the same model keeps documents (−1.1, inside the
±3 no-effect band) but loses text (−3.4): training with restated targets costs a little on the plain path too. The
loss is therefore not "the words did not survive compression": with the words written out in the model's own output,
the answer is still worse. One seed; the cause is not isolated.

## The rate

| question compression rate | question slots, documents (median) | readback, documents word recall ↑ | zero-shot documents ↑ (s42 / s43) | trained documents ↑ (seed 42) | verdict |
|---|---|---|---|---|---|
| 2 | 8 (median 11.5 question tokens) | — | .475 (control .650; −17.5 pt) / — | .609 vs control .650 = −4.1 pt [−6.4, −2.1] | **FAIL** at seed 42; closed, seed 43 not trained |
| 2, restate-then-answer | 8 | written back by the trained model: 98.5% word for word, word recall .998 | — | .618 vs control .650 = −3.2 pt [−5.3, −1.3] | **FAIL** at seed 42; closed, campaign closed |
| 4 | 4 | .993 | — | — | not trained; the law ties it to D2 showing loss at rate 8, and D2 shows none (−0.5 / −0.9 pt), so it is not ranked |
| 8 | 2 | .988 | .455 / .439 (control .650 / .646) | seed 42: .583 vs control .650 = −6.7 pt [−9.0, −4.5] | **FAIL** at seed 42; closed, seed 43 not trained |
| 16 | 1 | .869 | — | — | loses words |
| 32 | 1 | .740 | — | — | loses words and numbers |
