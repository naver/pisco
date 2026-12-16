# BLOCKED — campaign lowrate

## The rate question is answered and the campaign's own veto fired — what, if anything, gets funded next?

**In plain words:** we asked whether giving the compressor more slots per page helps on long documents; the answer is
no, and the check we fixed in advance says a model *trained* that way is not worth its ~60 GPU-hours for long
documents either — so the choice now is to close this campaign for 0 GPU-hours (what I recommend), to spend the last
~6.7 of its 52 GPU-hours on the one arm the owner also asked to prepare (retrieval: keep only the best 4 or 8 pages
of a document, still compressed), or to fund the ~60-hour training anyway on the strength of the short-document gain.

**What was measured.** Everything in the campaign's plan that fits is finished: 23 of 36 cells, **45.3 of 52
GPU-hours**, all COMPLETED exit 0, every health bar passed. Full tables in `docs/lowrate_inference.md`
(sections 4, 5, 7, 8). The two numbers that decide:

| what is compared, same questions, judge accuracy (Qwen3-8B rubric, 0-1; 1 point = .01), 512-token answer cap | 4-page house documents (n 1,500) | 10-page documents (n 1,407) | 40-page documents (n 1,407) |
|---|---|---|---|
| reading at 4 tokens per slot **minus the model's own trained rate of 8** (seed 42 / seed 43) | **+3.7 / +3.6** | **+3.4 / +2.2** | **−5.0 / −4.7** |
| compression at 4 tokens per slot **minus a raw page shrunk to the same visual-token count**, plain decoder (seed 42 / seed 43) | **+6.6 / +6.1** | **+0.4 / +0.9** (a tie) | **−13.6 / −10.9** |
| the same against a raw page at the **trained** rate's token count — compression's real margin (seed 42 / seed 43) | **+23.4 / +23.0** | **+15.3 / +17.1** | **+9.2 / +11.7** |
| gap still left to the uncompressed decoder at full resolution (owner's "good enough" bar is within 2 points) | −13.7 / −14.2 | −13.3 / −12.7 | −28.9 / −26.2 |

Every interval is a 95 % paired bootstrap with exact McNemar; all the bold figures above except the two ties have
their interval wholly away from zero at p < .001. Jobs 199323 / 199324 / 199851 / 200117 / 200118 / 200120.

**Why this is a stop, not a setback.** The law's reading was fixed before the first cell: *if compressed at 4 tokens
per slot does not beat the raw page shrunk to the same tokens on 10 AND 40 pages, a model trained at that rate is not
worth proposing.* It does not beat it at 10 pages (tie) and it loses heavily at 40. The compressor is still clearly
worth its training **at the rate it was trained at** — it is worth +9 to +23 points over plain image shrinking at
every length. Asking it for more slots is what does not pay.

**Options**

| option | what it is | cost | what we learn / risk |
|---|---|---|---|
| **A (recommended)** | Close the campaign on the tables above. No rate-4 chain is proposed; the finding goes to the training plan (hand-off `ac979a`, already carrying it). | **0 GPU-h** | Nothing further is learned about the rate knob — but nothing further is learnable: the arm that could have rescued it is the arm that vetoed it. Fully reversible: the campaign can be re-armed. |
| **B** | Before closing, run arm T (retrieval): ColQwen2 ranks each question's own pages, keep the top 4 and top 8, read them as slots at the trained rate, both seeds, 10- and 40-page documents. Nothing raw anywhere. | **≈ 6.7 GPU-h** (the whole remainder of the 52-hour ceiling; 2 ranking + 3 evaluation cells, no margin left for a gpu-be preemption) | It is the cheapest route to long documents that is still untested: 10x fewer slots for the decoder. Risk: it is adjacent to the standing "no picked-page tricks" rule of 2026-11-18 — it keeps every kept page compressed, but it does choose pages. The law requires this checkpoint before its first cell, which is why it is here. |
| **C** | Fund the ~60 GPU-h chain trained at 4 tokens per slot anyway, for short documents only (where it gains +3.7 / +3.6 and still beats the equal-token raw page by +6.6 / +6.1). | **≈ 60 GPU-h**, a new chain from stage 1, outside this campaign | Short 4-page documents are the setting the knob was closed on back in campaign `spread`; this would re-open it on better evidence. Against it: the 40-page loss, and that the decoder — not the compressor — is the part that would have to change. |

**Recommendation: A, 0 GPU-hours.** Close it. The one sentence to carry forward is that extra prompt tokens spent on
a finer compression rate are not better than the same tokens spent on a less shrunken image, and at 40 pages they are
much worse; if a low-rate chain is ever trained it is at 4 tokens per slot (going finer recovers no more of the page,
−0.4 points [−2.5, +1.6], n 360) and the work belongs in the decoder.
