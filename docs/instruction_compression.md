# Instruction compression — a fixed instruction on the compressor side (campaign instr)

Campaign closed 2026-12-14 (owner: do not train). Law: `campaign_instr/CAMPAIGN.md`. Final state: `campaign_instr/STATE.md`;
report and retro: `campaign_instr/REPORT.md`, `campaign_instr/RETRO.md`.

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

## Answer (final, 2026-12-14: round 1 complete on documents, text, photos and mixed, both seeds; no training round)
**No. A fixed instruction does not make the slots better.** Read without training, on the models trained with the
question (OSCAR) and on the ordinary finetunes, no instruction gains the +3 pt the gate asks on documents; the best is
+1.5 pt (CI −0.2 to +3.1) at one seed and +0.2 at the other. The words add nothing measurable over a content-free
sentence in the same place: instruction − content-free I0 is −0.3 (−1.7, +1.1) and +0.9 (−0.1, +1.9) on documents,
both CIs inside ±3 pt (the house bar for "no effect"). The question itself, in the same place, still gives +15.1 /
+7.9 pt: the instrument works.
On text the OSCAR models gain from a prefix: the content-free I0 gives +3.8 / +3.9 pt and fills 63% / 98% of the
question's gain; the instruction I1 gives less (+2.9, and +1.7 with p .06 at seed 43) and does worse than I0 (−0.9,
and −2.3 with the CI below 0). That is the prompt frame the OSCAR models were trained with, not the instruction's
words (the gate calls it "a format effect").
On photos the instruction changes nothing: −0.1 / −0.1 pt, both CIs inside ±3 pt. On mixed image + text pages (n 500)
it is −1.6 / +0.0 pt: no loss, but the CIs (−4.8 to +3.0) are too wide to rule out a 3-pt effect either way. No guard
loses.
The owner chose on 2026-12-14 not to run the training round (an instruction finetune, 26 GPU-h). What stays open: a
compressor TRAINED with a fixed instruction was never measured. The OSCAR models never saw one, so this null, read
without training, is weak evidence for that case.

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
The no-prefix and question reads equal the recorded ones on 1,500 / 1,500 predictions AND verdicts (OSCAR s42 / s43
no prefix and question, ordinary finetunes s42 / s43 no prefix: six files, checked 2026-12-12 13:40).
**What it means:** the gate fails at both seeds (no instruction reaches +3 pt), and the words do no better than the
content-free sentence. A gain under 3 pt is not ruled out for I1 at s43 (its CI reaches +3.1).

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

## Table 1b — guards (text, mixed, photos), OSCAR models
Same regime and columns as Table 1. A guard only counts a LOSS (≥ 3 pt with the CI wholly below 0). Every read:
all rows judged, 0 unparseable, 0 prompts over the decoder limit; instruction answers at the cap 0 on text and mixed,
1 / 1,500 and 2 / 1,500 on photos (bar 5%).
Text = `eval_data/text_mrqa_ood_1500` (n 1,500, 6 MRQA sources × 250), 53.3 slots per question with no prefix;
uncompressed decoder **.807** ↑ on the same questions; the ordinary finetunes read plain **.718 / .719** (recorded by
campaign longread with older eval code: scale only, not paired). Mixed = `eval_data/slotcheck_docqa_imgtext_500`
(n 500, image + text pages, top 8 pages). Photos = `eval_data/mm_naturalqa_1500` (n 1,500: realworldqa / textvqa /
vizwiz × 500), 52.9 slots per photo with no prefix; uncompressed decoder **.707** ↑ on the same questions.

| set | model (job) | prefix | judge acc ↑ | same model, no prefix ↑ | difference, pt (95% CI) | McNemar p | share of the question's gain filled | slot growth % | verdict |
|---|---|---|---|---|---|---|---|---|---|
| text | OSCAR s42 (196936) | question (known positive) | .766 | .705 | **+6.1** (+4.1, +7.9) | <.001 | 100% | +3.89 | holds |
| text | OSCAR s42 (196936) | I0 format control | .743 | .705 | +3.8 (+1.9, +5.6) | <.001 | 63% | +3.23 | format effect |
| text | OSCAR s42 (196936) | I1 | .735 | .705 | +2.9 (+1.2, +4.7) | .002 | 48% | +3.97 | no guard loss; I1 − I0 −0.9 (−2.7, +0.9) |
| text | OSCAR s43 (196937) | question (known positive) | .748 | .708 | **+4.0** (+2.1, +5.9) | <.001 | 100% | +3.89 | holds |
| text | OSCAR s43 (196937) | I0 format control | .747 | .708 | +3.9 (+2.1, +5.6) | <.001 | 98% | +3.23 | format effect |
| text | OSCAR s43 (196937) | I1 | .725 | .708 | +1.7 (+0.0, +3.3) | .060 | 42% | +3.97 | no guard loss; I1 − I0 **−2.3** (−4.1, −0.4) p .017 |
| mixed | OSCAR s42 (196938) | I1 | .666 | .682 | −1.6 (−4.8, +1.6) | .42 | — | +2.61 | no guard loss |
| mixed | OSCAR s43 (196968) | I1 | .672 | .672 | +0.0 (−3.2, +3.0) | 1.00 | — | +2.61 | no guard loss |
| photos | OSCAR s42 (196966) | I1 | .676 | .677 | −0.1 (−1.7, +1.6) | 1.00 | — | +3.94 | no guard loss |
| photos | OSCAR s43 (196967) | I1 | .679 | .680 | −0.1 (−1.5, +1.4) | 1.00 | — | +3.94 | no guard loss |

Question − I0 (what the question's content adds over the bare frame): text +2.3 (+0.4, +4.3) / +0.1 (−1.7, +1.9);
documents +14.5 (+12.4, +16.7) / +7.3 (+5.5, +9.1).
**What it means:** on text, the OSCAR models' gain from the question is mostly the prompt frame they were trained
with — a content-free sentence recovers it. A fixed instruction's words do not help on text either; at seed 43 they
do worse than the content-free sentence. On photos the instruction changes nothing at either seed; on mixed pages it
loses nothing, but n 500 cannot rule out a 3-pt effect. Per source, mixed I1 − none: infovqa −4.8 (−11.4, +1.8), mpdocvqa +0.6,
slidevqa −0.6 (s42); infovqa +1.2, mpdocvqa −0.6, slidevqa −0.6 (s43). Photos per source, I1 − none: realworldqa
−0.2 / +0.4, textvqa −1.2 / −0.4, vizwiz +1.2 / −0.2; numeric photo answers (142 / 1,500) +2.1 / +2.1 (CIs −2.8 to
+7.0), too few to read. Text has only 45 / 1,500 numeric answers, too few for the numeric split.
The text no-prefix and question reads differ from the recorded qcomp files on 54-75 / 1,500 predictions (means within
0.33 pt): the recorded ones ran an older `scripts/eval_mm_docqa.py` (md5 dfe32aa0 vs ef3c2b35 now). Only this
campaign's own reads are paired.

## Table 2 — the training gate (round 2, behind the owner's go-ahead)
Not run. The owner chose option A on 2026-12-14 ("as recommended"): do not train, close the campaign. 0 of the round's
26 GPU-h spent.

## Code
`scripts/instr/`: `instructions.py`, `instr_collator.py`, `eval_instr.py`, `read_instr.sbatch`, `g0_instr.sbatch`,
`g0_check.py`, `gate1_stats.py`. `ft_instr.sbatch` (round 2) is not written. Feasibility check G0 (job 196759, 100
documents questions): the new reader with the row's own question = the house eval with the question on 100 / 100
answers; the decoder prompt changes only by the instruction's own slots (+2 per page with I1); slots per page +2.15%
with I1, +33.4% with I1 repeated 20 times.
