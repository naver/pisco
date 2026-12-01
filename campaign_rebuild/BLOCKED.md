# BLOCKED — campaign rebuild (2026-12-01 19:00 wake). Work goes on meanwhile; nothing below stops a running job.

## 1. Budget: raise 190 → 225 GPU-hours?
In plain words: if you say yes, the campaign finishes every gate as written (stage-2 checks, the control finetune, the cleaned-label arm and, if the transcription arm passes, its finetune); it costs about 35 GPU-hours more than the 190 you set.

**What.** Measured costs now put the plan over the 190 GPU-h line (CAMPAIGN.md "Budget and caps": "Over either: BLOCKED.md").

| item | law's split (GPU-h) | measured / projected (GPU-h) | from |
|---|---|---|---|
| spent so far (feasibility, smokes, 4 stage-2 runs to now) | — | 104.4 | sacct, every attempt |
| stage 2, rest of the 4 runs (one A100 each) | 120 (whole stage) | +30.5 → stage 2 ≈ 130 | tqdm s/step × steps left |
| gate-1 page word recall (reference + 5 models × 560 pages + arm W's 8 long-page passes) | 12 | 30.8 | 28 s / page (job 193565), 22 s / page reference (193567) |
| control finetune K-ft + its 3 evals (always run) | in 28 | 14.2 | finetune 11.2 h (183814) |
| arm L (label judge, R re-run check, 2 finetunes, 6 evals) | 28 | 31 | label smoke 3:14 for 600 rows; finetune 11.2 h each |
| **total if the transcription arm fails gate 1** | 190 | **≈ 211** | |
| + its finetune and 3 evals if it passes | | **≈ 225** | |

**Why over.** Over their first 25 h the stage-2 runs averaged K 49, S 42, W 43, P 60 s/step (start-up and checkpoints included; P runs trainable weights in fp32), vs the 30 h per run assumed; gate 1 reads every model on one node with a fresh R2 (your rule of 2026-11-30, option A) at 28 s per page, not the 14 s per page the budget assumed.

**Options.**
- A. Raise to 225 GPU-h: every gate as written. **Recommended.**
- B. Raise to 211 GPU-h: everything except the transcription arm's finetune; if that arm passes gate 1, one more question then.
- C. Keep 190: drop arm L (cleaned labels) entirely, which is independent of stage 2 (≈ 180 / 194 GPU-h).

**When it bites.** Spend crosses 190 when the finetunes run (≈ 2026-12-03). Until then the wake runs only cells inside 190 (stage 2 ends, gate-1 reads, label judge, R re-run check).

## 2. Arm L: keep a refusal label when the dataset's own answer is also a refusal?
In plain words: if you say yes, arm L stops throwing away about 2 % of document rows whose teacher answer "the document does not specify …" is correct (the dataset's gold answer says the same); it costs 0 GPU-hours.

**What.** Your rule (2026-11-25) is "refusals count as wrong". On the label smoke (job 194767, first 300 rows per set) the judge accepted 7 refusal labels and the rule dropped them; 6 of the 7 have a gold answer that is itself a refusal (5 / 6 document rows, 1 / 1 photo row). Example: gold "The text does not specify the amount of the registration fee.", label "The document does not specify the amount of the registration fee." At full scale that is ≈ 400 of 20,000 document rows. R (the baseline) trained on them.

**Options.**
- A. Keep the rule as written: every refusal label is dropped.
- B. Drop a refusal label only when the gold is NOT itself a refusal (the rule in `pisco/reward.py`'s own docstring). **Recommended:** arm L then removes only labels that are wrong, which is what the arm tests. Undo = re-run the stdlib `final` step and the build (CPU minutes).

## 3. The account's usage limit held this loop for 24 hours
In plain words: if you move this loop (or the chats that share its login) to a login slot with room, planned jobs stop waiting a day for a wake; it costs nothing.

**What.** The tick reports "the login's usage limit held this loop for 23.5 h (100 % of the window)". The four jobs planned at 2026-11-30 19:00 were submitted only at 2026-12-01 19:00 (gripe 674e0b85 +1). The trainings were not affected.

**Recommendation.** `cc-team usage`, then `cc-team <slot> /beegfs/scratch/user/hdejean/pisco` for a slot with room. Only you can do this (it is under `~/.claude`).
