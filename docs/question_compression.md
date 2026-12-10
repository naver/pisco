# The question as `<MEM>` slots — campaign qmem

Rewritten (never appended) whenever a gate decides. Law: `campaign_qmem/CAMPAIGN.md`. Live state: `campaign_qmem/STATE.md`.

**The question (owner, 2026-12-10).** Can the question reach the decoder as `<MEM>` slots of its own — compressed
alone, the documents still compressed WITHOUT it — at no loss of judge accuracy against today's plain-text question,
and at what question rate (tokens per slot)? Only the chat template and the answer instruction stay plain text.

**Where it stands (2026-12-11 03:35).** Everything before training is in, and the owner released the trained arm
(2026-12-10 23:59: "yes, train seed 42 at 8 tokens per slot"). At 8 tokens per slot the start model writes the
question back from its 2 slots with word recall .988 (provisional: the readback's plain-text control missed its own
bar on photos, below). A decoder never trained on question slots loses about 20 pt on documents when the question
arrives that way. The seed-42 finetune with the question as slots is training (job 196239, 28,000 rows = 1 epoch,
ends ≈ 11:50); its six reads follow it automatically (job 196240). At 6,400 rows its held-out loss is still .148
above the control's, just over the .137 the law allowed for starting seed 43 now. The owner chose to wait (2026-12-11
03:32): seed 43 starts only if seed 42 passes gate 2 on its own (below, "Mid-run check").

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
words lost at 16-32) held.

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

## Mid-run check — seed 42 at 6,400 rows (job 196239; decides nothing, gates the seed-43 start)

Same start model, same rows in the same order, same 64 held-out rows (split drawn before training from numpy seed 42
in `pisco/train.py`; not checked row by row). Control = `expQ/rebuild/ft_P_s42` (question in plain text).

| step (rows seen, epoch) | train loss, question as slots ↓ | train loss, control ↓ | gap |
|---|---|---|---|
| 10 (640, 0.02) | .881 | .575 | +.306 |
| 20 (1,280, 0.05) | .727 | .535 | +.192 |
| 50 (3,200, 0.11) | .566 | .428 | +.138 |
| 100 (6,400, 0.23) | .525 | .421 | +.104 |
| held-out loss at step 100 | .513 | .365 | **+.148** |

What it means: the decoder is learning to read the question from slots (train gap .306 → .104), but it closes
slowly after 3,200 rows, and on the held-out rows it still sits .148 above the plain-text question. The law's bar for
starting seed 43 at this point was a gap under .137 (the smoke's); it MISSED by .011. The owner's answer
(2026-12-11 03:32, 0 GPU-h): seed 43 is trained only if seed 42 passes gate 2 on its own; a documents lower bound
between −4 and −3 pt goes to the owner as the law's "promising" question first; below −4 pt the arm closes on seed 42
alone. A documents read of this step-100 model with the question as slots is running (job
196289; paired with the control's FINAL model, so it under-states the arm).

## Gate 2 — accuracy (not read yet: seed 42 training, job 196239; reads chained, job 196240)

One table per seed when the trained reads exist: set | n pairs | judge accuracy with the question as slots ↑ |
control ↑ | difference (95% CI; McNemar; p) | seed floor | uncompressed ↑ | compression rate | answers at the cap ↓ |
health | verdict. PASS = documents CI lower bound above −3 pt at both seeds and no guard below −3 pt.

## The rate

| question rate (tokens per slot) | question slots, documents (median) | readback, documents word recall ↑ | zero-shot documents ↑ (s42 / s43) | trained documents ↑ | verdict |
|---|---|---|---|---|---|
| 4 | 4 | .993 | — | — | not needed unless rate 8 fails |
| 8 | 2 | .988 | .455 / .439 (control .650 / .646) | training (seed 42) | first rate to train |
| 16 | 1 | .869 | — | — | loses words |
| 32 | 1 | .740 | — | — | loses words and numbers |
