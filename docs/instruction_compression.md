# Instruction compression — a fixed instruction on the compressor side (campaign instr)

Rewritten whenever a gate decides. Law: `campaign_instr/CAMPAIGN.md`. Live state: `campaign_instr/STATE.md`.

## The question
Does a **fixed instruction** given to the compressor — the same text for every page and every question, never the
question — make a page's `<MEM>` slots better for answering? The slots stay question-free, so a page is still
compressed once and reused for any question. How much of the question-aware (OSCAR) gain can it get?

The instruction goes where the question went in campaign qcomp: `"Query: <instruction>\n Document: "` before each page
on the compressor side. The decoder still gets the real question. Only the words change, never the frame.

| id | instruction (fixed string) | role |
|---|---|---|
| I0 | "A question will be asked about this document." | format control: same frame, no content |
| I1 | "Keep the key facts, numbers and names of this document." | generic |
| I2 | "Record every number, name and table cell exactly." | numbers first (numeric answers are the weak spot) |

## Answer so far (2026-12-12, documents, both seeds)
**No. A fixed instruction does not make the slots better on documents.** Read without training, on the models
trained with the question (OSCAR) and on the ordinary finetunes, no instruction gains the +3 pt the gate asks; the
best is +1.5 pt at one seed and +0.2 at the other. The content-free instruction I0 does as well as the real ones,
so what little moves is the frame, not the words. The question itself, in the same slot, still gives +15.1 / +7.9 pt:
the instrument works, the fixed words carry nothing the decoder can use.
Guards on text and mixed pages are running; photos next. The training round (an instruction-finetune, 26 GPU-h)
waits on the owner.

## Table 1 — the zero-shot probe (round 1), documents
Set `eval_data/mm_docqa_1500_1m`, n 1,500 paired questions (500 infovqa / mpdocvqa / slidevqa), answer cap 512 tokens.
Judge accuracy ↑ = share of answers the Qwen3-8B rubric judge marks correct. Difference = this read − the same model
read with no prefix, paired per question, 95% bootstrap CI, exact McNemar p. Seed floor at cap 512: 0.4 pt.
Uncompressed decoder on the same questions: **.824** ↑ (job 195855). Compression: 8 tokens per slot; no prefix =
107.7 slots per page, 430.7 per question. Every read: 1,500 / 1,500 judged, 0 unparseable, 0 prompts over the
decoder limit; answers at the cap 0 / 1,500 on every instruction read (not counted for the no-prefix / question reads).

| model (job) | prefix | judge acc ↑ | same model, no prefix ↑ | difference, pt (95% CI) | McNemar p | share of the question's gain filled | slot growth % (slots per page) | verdict |
|---|---|---|---|---|---|---|---|---|
| OSCAR s42 (196760) | question (known positive) | .770 | .619 | **+15.1** (+12.8, +17.3) | <.001 | 100% | +2.52 (110.4) | holds (bar ≥ +10) |
| OSCAR s42 (196760) | I0 format control | .625 | .619 | +0.5 (−1.5, +2.5) | .63 | 4% | +1.80 (109.6) | no effect |
| OSCAR s42 (196760) | I1 | .621 | .619 | +0.2 (−1.5, +2.0) | .89 | 1% | +1.94 (109.8) | no effect |
| OSCAR s42 (196760) | I2 | .599 | .619 | −2.1 (−4.1, +0.1) | .047 | −14% | +1.86 (109.7) | no gain; below I0 −2.6 (−4.3, −0.9) |
| OSCAR s43 (196868) | question (known positive) | .702 | .623 | **+7.9** (+6.0, +9.8) | <.001 | 100% | +2.52 | holds (bar ≥ +5) |
| OSCAR s43 (196868) | I0 format control | .629 | .623 | +0.6 (−0.9, +2.2) | .50 | 8% | +1.80 | no effect |
| OSCAR s43 (196868) | I1 | .639 | .623 | +1.5 (−0.2, +3.1) | .077 | 19% | +1.94 | no gain (bar +3, CI above 0) |
| OSCAR s43 (196868) | I2 | .617 | .623 | −0.7 (−2.3, +0.9) | .47 | −8% | +1.86 | no effect |
| ordinary finetune s42 (196869) | I0 / I1 / I2 | .641 / .636 / .638 | .650 | −0.9 (−2.5, +0.9) / −1.4 (−3.1, +0.3) / −1.2 (−3.0, +0.5) | .35 / .14 / .20 | — | +1.80 / +1.94 / +1.86 | flat |
| ordinary finetune s43 (196870) | I0 / I1 / I2 | .641 / .637 / .643 | .646 | −0.5 (−2.2, +1.2) / −0.9 (−2.6, +1.0) / −0.3 (−2.1, +1.5) | .65 / .39 / .77 | — | +1.80 / +1.94 / +1.86 | flat |

Format control (the gate's blocking check): instruction − I0, same model — s42 I1 −0.3 (−1.7, +1.1), s43 I1 +0.9
(−0.1, +1.9). OSCAR model with I1 − ordinary finetune read plain: s42 −2.9 (−5.0, −0.7), s43 −0.7 (−2.9, +1.3).
The no-prefix reads equal the recorded ones on 1,500 / 1,500 verdicts (OSCAR s42 / s43, ordinary finetunes s42 / s43).
**What it means:** a fixed instruction adds nothing a compressor can use on documents, with or without training on a
prefix; the gate fails at both seeds (no instruction reaches +3 pt).

Per source (difference to no prefix, pt): OSCAR s43 I1 infovqa +1.2, mpdocvqa +1.6, slidevqa +1.8; OSCAR s42 I2
mpdocvqa −3.6 (−7.6, 0.0). Nothing per source clears the bar.

Numeric vs non-numeric answers (numeric = the first gold answer is a number, 614 / 1,500 questions; a definition made
here, it decides nothing). Uncompressed decoder: numeric .805, non-numeric .837. Judge accuracy ↑, difference to no
prefix in pt (95% CI):

| model | no prefix: numeric / non-numeric | I1 numeric | I2 numeric | I1 non-numeric | question numeric |
|---|---|---|---|---|---|
| OSCAR s42 | .550 / .667 | +0.2 (−2.6, +3.1) | −2.3 (−5.7, +1.0) | +0.2 (−2.0, +2.7) | +17.8 (+14.2, +21.2) |
| OSCAR s43 | .547 / .676 | +2.3 (0.0, +4.9) | −0.5 (−3.3, +2.3) | +1.0 (−1.2, +3.0) | +9.3 (+6.4, +12.4) |
| ordinary s42 | .585 / .695 | −1.0 (−3.6, +1.6) | −1.6 (−4.2, +1.0) | −1.7 (−4.0, +0.5) | — |
| ordinary s43 | .588 / .686 | −0.3 (−3.3, +2.6) | −0.3 (−3.1, +2.4) | −1.2 (−3.6, +1.1) | — |

The numbers-first instruction I2 does not help numeric answers (it is the worst of the three); the gap on numbers
(.55 compressed vs .805 uncompressed) is untouched. Side numbers: `python3 -I scripts/instr/gate1_stats.py`.

## Table 1b — guards (text, mixed, photos)
Running: text (`text_mrqa_ood_1500`, n 1,500) at both OSCAR seeds with no prefix / question / I0 / I1; mixed image +
text pages (`slotcheck_docqa_imgtext_500`, n 500) at seed 42 with no prefix / I1. Photos and mixed seed 43 next.

## Table 2 — the training gate (round 2, behind the owner's go-ahead)
Not started.

## Code
`scripts/instr/`: `instructions.py`, `instr_collator.py`, `eval_instr.py`, `read_instr.sbatch`, `g0_instr.sbatch`,
`g0_check.py`, `gate1_stats.py`. `ft_instr.sbatch` (round 2) is not written. Feasibility check G0 (job 196759, 100
documents questions): the new reader with the row's own question = the house eval with the question on 100 / 100
answers; the decoder prompt changes only by the instruction's own slots (+2 per page with I1); slots per page +2.15%
with I1, +33.4% with I1 repeated 20 times.
