# BLOCKED — campaign passes — 2027-01-02 19:20 (the campaign is FINISHED; this is its one owner question)

The campaign has no cell left to run and nothing here blocks a job. The law requires that a chain which passes
gate 2 reach you as ONE question with the table, never be switched on by the wake and never be left switched off
in silence (`CAMPAIGN.md`, gate 2 "On acceptance"). This is that question.

## Do we make a longer page pretraining the default recipe — and at two passes or four?

**In plain words:** running the existing page-pretraining data twice instead of once makes the model answer about
2 points more document questions (out of 100), and running it four times makes it about 3 points more. Saying yes
means every future training chain starts with a stage that costs 32 GPU-hours more (two passes) or 96 more (four
passes) than today's. Saying yes costs nothing now — no job runs until a chain needs one — and can be undone by
going back to one pass. Saying no leaves the one-pass recipe in production.

**What was measured.** Judge accuracy (Qwen3-8B rubric, answer cap 512 tokens) on the 5,000 document questions of
`eval_data/mm_docqa_5000_bal_1m`, paired question by question, pooled over the two finetune seeds (10,000
question-seed pairs). Compression identical everywhere: 107.10 slots per page at 8 tokens per slot.

| page pretraining | judge accuracy (%, 10,000 question-seed pairs, higher better) | vs one pass (pt) | added by the previous step (pt) | gap to the uncompressed decoder (pt, lower better) | extra training cost (GPU-h, one-off) |
|---|---|---|---|---|---|
| one pass (production today) | 66.66 | — | — | 15.0 | 0 |
| two passes | 68.74 | **+2.08** [+1.37, +2.83] | +2.08 | 13.0 | +32 |
| four passes (continued from the two-pass model) | 69.55 | **+2.89** [+2.13, +3.65] | **+0.81** [+0.10, +1.52], p 0.028 | 12.1 | +96 |
| uncompressed decoder, same questions | 81.7 | — | — | 0 | — |

Both arms clear your bar (pooled ≥ +1.0 pt, both seeds positive; seeds +2.64 / +1.52 for two passes and
+3.04 / +2.74 for four). **No other test set loses at either seed for either arm** — photographs, single-passage
text, multi-paragraph text at 10 paragraphs, house documents, held-out documents and charts are all flat or
better; the worst whole-set reading anywhere is −0.4 pt with its interval across 0.

**The two caveats, stated plainly.**
1. The finetune is replicated (seeds 42 and 43 on each side); **the page pretraining is not** — every arm rests on
   one stage-2 run. A repeat costs ≈ 64 GPU-h for a second-seed stage-2 run plus ≈ 22 for its two finetunes.
2. Four passes was run by **continuing** the two-pass model, so its learning-rate schedule restarts — a second
   difference from two passes beside the extra passes. A clean fresh four-pass run was costed at 160 GPU-h and you
   refused it at the checkpoint on 2026-12-30.

**Options**

| option | what it means | cost |
|---|---|---|
| **A. adopt two passes** as the stage-2 default, marked "one repeat owed" | every new chain pays +32 GPU-h of stage 2 and starts +2.1 pt up on documents | 0 now |
| B. adopt four passes | +96 GPU-h per chain for +2.9 pt; the last two passes buy +0.8 of that | 0 now |
| C. adopt nothing until the repeat is run | a second-seed two-pass stage 2 + its two finetunes, then re-read | ≈ 86 GPU-h |
| D. keep one pass | nothing changes | 0 |

**Recommendation: A — adopt two passes as the default, labelled "candidate, one repeat owed".** It takes 72% of
the measured gain for a third of the extra training time, it is the cheaper half of a ladder that is already
flattening, and it is trivially undone. I do **not** recommend four passes: the third and fourth pass add
+0.8 pt, inside this project's 1.2-pt noise band, for three times the cost. The repeat (option C) is worth
running, but as the first cell of the next campaign rather than as a gate on adopting A.

**This is a choice of direction, so the wake does not apply it.** Nothing is switched on; no job is queued. The
campaign stands down after writing this.

## Not a question, for the record: what the next campaign should be

You said on 2026-12-30 *"wait for the new pages"*. The follow-up this campaign cannot answer is whether the gain is
**more practice** or **memorising these pages**: the control is the same number of steps on pages the model has
never seen, and that page set still has to be built. The two-pass repeat above folds naturally into it.
