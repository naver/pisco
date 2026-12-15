## After the compression-rate-2 arm closed: stop, or one more round?

In plain words: compressing the question still costs about 4 points of accuracy even at compression rate 2 (4× less compressed than rate 8); if you say "yes" to the recommendation, one more ≈ 15 GPU-hour training run tests a fix where the model first writes the question back in plain words and then answers; if you say "close", the campaign stops and the answer stays "no, keep the question in plain text".

**What happened (seed 42, n 1,500 paired questions per set, judge accuracy, answer cap 512 tokens; documents always
at compression rate 8):**

| question given as | question compression rate | question slots (documents, median) | documents judge accuracy ↑ | difference vs plain question (95% CI) | gap to uncompressed decoder (.824) ↓ |
|---|---|---|---|---|---|
| plain text (the control) | none | — | .650 | — | −17.4 pt |
| slots, one finetune epoch (job 196240) | 8 | 2 | .583 | −6.7 pt [−9.0, −4.5] | −24.1 pt |
| slots, one finetune epoch (job 198805) | 2 | 8 | .609 | **−4.1 pt [−6.4, −2.1]** | −21.5 pt |

- The bar was "no loss": the 95% lower bound above −3 pt. Rate 2 misses it; by the law (lower bound under −4) the
  arm is closed on seed 42 and seed 43 is not trained. Photos −4.1 and text −4.7 lose about as much, but these two rows
  are "not paired" with the older control files (the second question below).
- Rate 2 loses 2.6 pt less than rate 8 (−4.1 vs −6.7 against the same control; the direct rate-2 − rate-8 row, +2.5
  [+0.3, +4.8], is also "not paired"). It reached its score after a quarter of the epoch and then stopped improving
  (+0.8 [−1.2, +2.7] over the last three quarters, both reads on today's code): more of the same training will not
  close the gap.
- The same model with the question back in plain text ties the control (documents −0.5 [−2.5, +1.5]).
- Most of the loss is on infographics (−7.6 pt); scanned documents −2.6, slides −2.2.

**Why the restate-then-answer fix has evidence behind it:** the inference probes of 2026-12-12 showed the slots still
hold the question. The plain-question control, given the question rebuilt as text from the start model's rate-8 slots,
lost only 0.5 pt [−1.1, +0.1] (87% of questions came back word for word). The finetuned models lose more because they
use the question's exact wording worse while answering. A model trained to write the question back first, then answer,
does that rebuild itself. The 0.5-pt result is the known positive this round must approach.

**Options:**

| option | what runs | GPU-hours | what you learn | cost to the design |
|---|---|---|---|---|
| A. close the campaign | nothing; report and stand-down | 0 | the answer stays "no at rates 8 and 2, one epoch, seed 42": keep the question plain | none |
| B. restate-then-answer finetune (**recommended**) | the rate-2 recipe with ONE change: the training target = the question's words, then the answer (a new copy of the finetune rows, `data/qmem_restate_*`). 20-step smoke, one epoch at seed 42, four reads; a new script removes the restatement before the unchanged judge; the share of word-for-word restatements is reported. Same no-loss bar; seed 43 only if seed 42 passes | ≈ 15 (build 0.3, smoke 0.6, finetune 12, reads 2) | whether the loss is the decoder not using the slots' wording. Pass → one uniform input design | each answer starts with the question restated (≈ 12 output tokens, removed before display) |
| E. plain-text enrichment ceiling (your candidate of 2026-12-12) | no training: the control reads the question plus a short LLM expansion written from the question alone, in plain text, vs the plain question; judged on the original question. The "feedback from the top page" variant is left out: it puts page text in the decoder prompt, which the raw-page rule forbids | ≈ 2-3 | whether extra information is worth compressing (bar ≥ +3 pt). It does not test the uniform design | none (probe) |
| C. distillation from the plain-question model | same rows, the plain-question model as teacher | ≈ 15, plus a `pisco/` code change by another chat | the same question as B by another route | none |
| D. compression rate 1 (≈ 12 question slots) | the rate-2 recipe at rate 1 | ≈ 15 | one more point on the rate curve; 8 → 2 gained only 2.5 pt, so a pass is unlikely | longer prompts |

**Recommendation: B**, seed 42 first, ≈ 15 GPU-h. It also needs one change only you can make: raise `CAMP_MAX_CELLS`
in `campaign_qmem/campaign.conf` from 30 to 36. 27 cells are used and this round needs about 5 (data build, smoke,
finetune, reads, read-out). If you would rather spend the GPU-hours on the first-shot or low-rate campaigns, A is a
clean stop: the result is clear and is already posted to them.

## The photos, text and mixed rows of the rate-2 result: report them "not paired"?

In plain words: a re-check shows that the same model, given exactly the same inputs, does not give exactly the same answers when run again later (76 to 98 of 100 identical), so by the law the photos, text and mixed rows of the rate-2 result are reported "not paired"; saying yes to the recommendation costs nothing and changes no decision, because the rate-2 arm is already closed on documents alone.

**What.** The rate-2 reads ran on today's code; the control's photos / text / mixed answers and the rate-8 model's
answers were recorded before the code update of 2026-12-11 (merge 9ac6bf7). The law pairs a set across that update only
if today's code re-reads 100 of its questions with 100 / 100 identical answers. Identity re-check, job 199242 (one job,
node homer-018, 100 questions per set, no judge, COMPLETED with exit 3 = "a read failed", 19 min):

| re-read | set | identical answers ↑ (bar 100 / 100) | same `<MEM>` count and prompt length |
|---|---|---|---|
| control, question plain | photos | 76 / 100 | 100 / 100 |
| control, question plain | text | 98 / 100 | 100 / 100 |
| control, question plain | mixed text + image | 92 / 100 | 100 / 100 |
| rate-8 model, question as slots | documents | 85 / 100 | 100 / 100 |
| rate-8 model, question as slots | text | 96 / 100 | 100 / 100 |
| control, question plain (earlier, jobs 195935 / 196494) | documents | 100 / 100 twice | 100 / 100 |

**Why it is probably not the code update** (likely, not tested): the update did not change `pisco/model.py` or
`scripts/eval_mm_docqa.py`; its collator change only raises an error on an over-long prompt (none did); and every
input was identical. What is left is rounding that differs between runs on different machines (the recorded answers
came from homer-016 and homer-010). Greedy answers that are long or uncertain flip on tiny differences: "60" vs "60%",
a 4-item vs 5-item list, long photo descriptions.

**What it changes:** no decision. The rate-2 arm is closed on documents (−4.1 [−6.4, −2.1]), and that row pairs (100 /
100 twice). Labelled "not paired" in `docs/question_compression.md` (gate 3): the photos / text / mixed guards, the
rate-2 − rate-8 rows, the question-plain text row, and the zero-shot rate-2 photos and text rows.

| option | what runs | GPU-hours | what you get |
|---|---|---|---|
| A. report them "not paired" (**recommended**) | nothing: the numbers stay in the report as descriptive rows with that label | 0 | the report says photos and text also lose about 4 pt at rate 2, without a paired licence |
| B. tell the machine from the code | two of the five re-reads again, 100 questions each, on the machines that made the recorded answers (control photos on homer-016, rate-8 model documents on homer-010) | ≈ 0.2 (a pinned machine may keep it waiting for hours) | 100 / 100 there → the machine, not the update, moved the answers; the rows could then pair with a stated noise label |
| C. a fresh control read on today's code | the control on photos, text and mixed, in the same job and machine as the arm's reads | ≈ 1.5 | clean pairs; the law today forbids this campaign launching a control read, so it needs your word; worth it only with the restate round of the first question |

**Recommendation: A, 0 GPU-hours.** If you choose the restate round in the first question, I suggest adding C to that
round (≈ 1.5 GPU-h more), so its photos / text / mixed rows pair without any check across the code update.
