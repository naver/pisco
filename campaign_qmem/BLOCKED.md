## Try a finer question rate (4 tokens per slot), or close the question here?

In plain words: giving the decoder the question as compressed slots instead of plain words cost about 7 points of accuracy after training, so the campaign stops unless you want one more try with twice as many slots per question (about 14 GPU-hours, outside the campaign's 40-hour budget).

**What happened (seed 42, n 1,500 questions per set, judge accuracy, paired per question, answer cap 512 tokens).**
The model trained for one epoch (28,000 rows) with the question as `<MEM>` slots at 8 tokens per slot (about 2 slots
per question), compared with the same recipe given the question as plain text:

| set | question as slots ↑ | plain question (control) ↑ | difference (95% CI) |
|---|---|---|---|
| documents (decides) | .583 | .650 | **−6.7 pt** [−9.0, −4.5] |
| photos | .633 | .686 | −5.3 [−7.7, −2.9] |
| text | .651 | .718 | −6.7 [−9.0, −4.5] |
| mixed text + image (n 500) | .622 | .664 | −4.2 [−8.2, −0.4] |

The bar was "no loss" (lower CI bound above −3 pt). By the campaign's rules a bound below −4 pt closes the trained arm
on seed 42 alone, so the second seed was NOT trained (about 14 GPU-hours saved). Used so far: 18.4 of 40 GPU-hours.

**Why a finer rate probably does not fix it.**
- Solid (job 196240): the same trained model, given the question back in plain text, ties the control (documents
  +0.7 pt [−1.3, +2.6]). The decoder can do the task; it reads a question from slots worse than from words.
- Provisional (probe R, job 196095, 100 document questions; its health check failed on the PHOTO plain-text prompt, the
  document one copied 100 / 100): the question's words survive compression at rate 8. The start model writes the
  question back with word recall .988 (rate 4: .993; exact copy .89 vs .92). If that holds, rate 4 gives the decoder
  almost no extra content.
- Descriptive only (a cut made after the result, no CI): on documents the loss shows up at every question length
  (1-slot questions −15.1 pt on 73, 2 slots −4.3 on 764, 3 slots −8.1 on 432). To pass, rate 4 would have to win back
  about 6 of the 6.7 points.

**Options.**
| option | what runs | GPU-hours | what it answers |
|---|---|---|---|
| A. close the question here | nothing; the campaign writes its final report and stands down | 0 | "No at rate 8 after one epoch" is the answer; the rate half stays untested |
| B. rate 4, seed 42 | `scripts/qmem/ft_qc.sbatch 42 4` (only the question's rate changes) + its six reads, same bar; seed 43 only if seed 42 passes | ≈ 14 (≈ 28 with seed 43) | whether twice as many question slots close the gap. Also needs your word on one health bar: seed 42's training missed "last-10 loss beside the control's" (.480 vs .392) because of the arm itself, and a rate-4 run will likely miss it too; say whether such a miss counts when the same model with the question in plain text ties the control |
| C. rate-4 short probe first | the same run stopped at 100 steps (6,400 rows), held-out loss compared with rate 8's at the same step (.513, gap .148 to the control); B only if the gap is below .10 | ≈ 3 | a cheap hint only: the control's own seed spread at step 100 is .05 |

**Recommendation: A (0 GPU-hours).** The solid evidence says the cost is in the decoder's reading of question slots;
the provisional readback says the slots already hold the question at rate 8, so a finer rate is unlikely to help. The follow-on round (questions that contain an image,
owner 2026-12-10) would start from a −7 pt text-question baseline, so it is not worth opening either until a design
passes here.

Your decision: A, B or C.
