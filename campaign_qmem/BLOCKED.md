## Owner checkpoint: train the question-as-slots model (seed 42)?
In plain words: if you say yes, the loop trains one model that reads the question from compressed slots instead of plain text (about 13 GPU-hours, seed 42, then seed 43 by the law's pre-authorisation), and that training is the only way to learn whether the question can become slots at no accuracy loss.

**What.** Release arm Q seed 42: `scripts/qmem/ft_qc.sbatch 42` = the control's own finetune recipe (start `expQ/rebuild/P/model`,
28,000 rows = 1 epoch, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px) plus ONE change, `+collator_kwargs.compress_query=true`
(question compressed alone at 8 tokens per slot; the documents' slots stay question-free). Then its reads chained
`afterok`: documents, photos, text, mixed with the question as slots, and documents + text with the question back in
plain text (`scripts/qmem/eval_qc.sbatch MODEL Q`). Once seed 42 is released, seed 43 and every arm-Q read are
pre-authorised by the law (CAMPAIGN.md "Owner checkpoint").

**Why now.** Everything the law asks before this step is in (n = questions; judge accuracy = Qwen3-8B rubric judge, ↑ better):

| check | result | n | job |
|---|---|---|---|
| Feasibility (G0) | PASS: documents' slots unchanged 80/80 rows; train prompt = eval prompt 80/80; a question = 2 slots at 8 tokens per slot (+0.6% of a documents prompt, +3.8% text, +5.6% photos) | 80 rows | 195934 |
| Readback: can the start model rebuild the question from its own slots? | documents word recall ↑ at 4 / 8 / 16 / 32 tokens per slot = .993 / .988 / .869 / .740; numbers kept 1.00 / 1.00 / .93 / .58; exact copy .92 / .89 / .40 / .31. Rate 8 keeps the wording (= rate 4); 16 and 32 lose words and numbers | 100 questions per set | 196095 |
| Zero-shot: today's control read with the question as slots, no training | documents .455 vs .650 = **−19.5 pt** [95% CI −21.9, −17.1] (seed 42); .439 vs .646 = **−20.7 pt** [−23.1, −18.5] (seed 43). Photos −12.4 / −12.5, text −15.5 / −17.0. Predicted (≥ 10 pt loss) | 1,500 per set, paired | 196054, 196055 |
| 20-step training smoke | runs clean (config check 0 unexpected, no NaN, `compress_query: true`). Loss starts ABOVE the control on the same rows (.809 vs .515 at step 10, .724 vs .519 at step 20) and the gap narrows (.29 → .21) | 1,280 rows | 196096 |

Reading: the question survives compression at rate 8 (the slots hold it word for word), but a decoder never trained
on question slots does not use them in a QA prompt (−20 pt). Training is the step that tests whether it learns to.

**Options.**
| option | what happens | GPU-h |
|---|---|---|
| A. Yes, seed 42 at rate 8 (recommended) | finetune ≈ 11.7 h (`--time 14:40:00` = 96.5 s/step measured × 437 × 1.25) + reads ≈ 1.5 h; seed 43 follows under the law; mid-run check: its loss vs the control's curve (step 10 .575 … end ≈ .39) | ≈ 13 now, ≈ 26 for both seeds (≈ 30 of the 40 with what is spent) |
| B. Rate 4 instead of 8 | readback is the same as rate 8 (.993 vs .988), so it would only double the question's slots | same |
| C. Stop here | the campaign answers "not without training"; the owner's question stays open | 0 |

**Recommendation: A.** It spends ≈ 13 GPU-hours now (≈ 26 with seed 43), inside the 40 committed; 3.9 are spent.
It weakens no judge or guard. It is the step the law reserves for you because it is the expensive one.

Side effect, already written in the law: photo finetune rows change batch shape (one-image rows become two-row
compressor batches), so a photo GAIN is never credited to the question's form; a photo LOSS counts against the arm.
