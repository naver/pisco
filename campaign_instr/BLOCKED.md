## Training round: train the compressor with a fixed instruction, or stop here?
In plain words: if you say yes, we spend about 26 GPU-hours training two models that always see the same fixed sentence before every page; I recommend saying no and closing the campaign, because without training the sentence did nothing on documents, photos or mixed pages, and its words did no better than a sentence with no content.

**What is asked.** The law puts the training round (arm T: an instruction finetune at seed 42, then 43, 26 of the
campaign's 41 GPU-hours) behind your go-ahead. Round 1 (reading the existing models, no training) is now complete:
every read is in, ≈ 12.9 GPU-h spent of its 15. Nothing else is left to run before your answer.

**What round 1 found** (judge accuracy ↑ in [0, 1], 1 pt = .01; each difference is paired per question with a
95% bootstrap CI; answer cap 512 tokens; "no prefix" = the same model read with nothing before the page;
"question-trained" = the OSCAR models, finetuned with the question in front of each page).

The plumbing check passed (job 196759, 100 document questions): the new reader with the row's own question gives
the house eval's answers on 100 / 100; with an instruction, only the compressor side changes (+2 slots per page).

| set (n) | model | real question − no prefix | content-free sentence I0 − no prefix | instruction I1 − no prefix | I1 − I0 (do the words help?) | share of the question's gain I1 fills |
|---|---|---|---|---|---|---|
| documents (1,500) | question-trained s42 | +15.1 (+12.8, +17.3) | +0.5 (−1.5, +2.5) | +0.2 (−1.5, +2.0) | −0.3 (−1.7, +1.1) | 1% |
| documents (1,500) | question-trained s43 | +7.9 (+6.0, +9.8) | +0.6 (−0.9, +2.2) | +1.5 (−0.2, +3.1) | +0.9 (−0.1, +1.9) | 19% |
| documents (1,500) | ordinary finetune s42 | — | −0.9 (−2.5, +0.9) | −1.4 (−3.1, +0.3) | −0.5 (−1.7, +0.6) | — |
| documents (1,500) | ordinary finetune s43 | — | −0.5 (−2.2, +1.2) | −0.9 (−2.6, +1.0) | −0.4 (−1.8, +1.0) | — |
| text (1,500) | question-trained s42 | +6.1 (+4.1, +7.9) | +3.8 (+1.9, +5.6) | +2.9 (+1.2, +4.7) | −0.9 (−2.7, +0.9) | 48% |
| text (1,500) | question-trained s43 | +4.0 (+2.1, +5.9) | +3.9 (+2.1, +5.6) | +1.7 (+0.0, +3.3) | **−2.3 (−4.1, −0.4)** | 42% |
| photos (1,500) | question-trained s42 | — | — | −0.1 (−1.7, +1.6) | — | — |
| photos (1,500) | question-trained s43 | — | — | −0.1 (−1.5, +1.4) | — | — |
| mixed image + text (500) | question-trained s42 | — | — | −1.6 (−4.8, +1.6) | — | — |
| mixed image + text (500) | question-trained s43 | — | — | +0.0 (−3.2, +3.0) | — | — |

The second instruction I2 ("Record every number, name and table cell exactly.") was worse than I1 on documents
(−2.1 / −0.7) and did not help numeric answers. Slots per page grew +1.8 to +4.0% with any prefix (inside the
±5% band). Jobs: 196760, 196868 (question-trained, documents), 196869, 196870 (ordinary, documents), 196936,
196937 (text), 196966, 196967 (photos), 196938, 196968 (mixed). Full tables: `docs/instruction_compression.md`.

So the gate failed at both seeds: no instruction reached +3 pt on documents, and no guard set lost. On text the
content-free sentence helps the question-trained models (+3.8 / +3.9) and the instruction helps less (+2.9, and
+1.7 with p .06 at seed 43): that is the prompt frame those models were trained with, not the instruction's words.

**Options**

| option | GPU-h | what a result could show |
|---|---|---|
| A. Do not train. Close the campaign now (report, retro, stand down). | 0 | — |
| B. Train arm T as written, with I1 ("Keep the key facts, numbers and names of this document.", the best mean over the two seeds on documents: +0.2 / +1.5) in every compressor input, seed 42 then 43, compared with the ordinary finetune of the same seed. | 26 | A pass would only mean "a fixed prefix during training helps": there is no content-free twin, so it cannot say the words matter. |
| C. Arm T plus a content-free twin (the I0 sentence in training) at both seeds. | ≈ 48, past the 41 budget | Separates the words from the frame. |

**Recommendation: A, do not train (0 GPU-h).**
1. Without training, the words add nothing over a sentence with no content, on documents (−0.3 / +0.9, both CIs
   inside ±3 pt) and on text (−0.9 / −2.3).
2. On the ordinary finetunes, which never saw any prefix, the instruction is flat (−0.3 to −1.4 pt).
3. On photos and mixed pages it changes nothing (−0.1 / −0.1, −1.6 / +0.0).
4. A fixed sentence is the same for every page and question. During training, the compressor can learn the same
   thing in its weights. What is left is about 2% more slots per page: a change of slot budget, not an instruction.

Caveat, written into the plan before the reads: the question-trained models never saw a fixed instruction, so a
null without training is weak evidence. Only option B or C would settle that.

Your decision: A (stop, 0 GPU-h), B (26 GPU-h, instruction I1) or C (≈ 48 GPU-h, needs a larger budget).
