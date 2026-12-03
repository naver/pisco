## Checkpoint 4 — the end: what to do with arm P (fp32 trainable weights in stage 2)

In plain words: the one stage-2 change that helped (keeping the trained weights in full 32-bit precision) gained on
document questions at both seeds but cleared the 3-point bar at only one of them; say whether to close it as "likely
helps, not confirmed" and pass that to the pisco chats as a candidate (my recommendation, 0 GPU-hours), or tell them to
adopt it outright.

**What was read (2026-12-04 06:00).** Arm P = the stage-2 recipe with the trainable weights kept in fp32 (32-bit)
instead of bf16, same learning rate, same data; then the usual finetune. Compared with the same finetune of the
control stage 2 (arm K), judge accuracy (Qwen3-8B rubric judge, higher is better), 1,500 paired questions per set,
8 visual tokens per slot, about 108 slots per document page:

| set | finetune seed | P ↑ | control ↑ | P − control (95% CI, p) | uncompressed decoder ↑ | bar |
|---|---|---|---|---|---|---|
| documents | 42 | .649 | .616 | +3.3 pt [+1.2, +5.3], p .003 | .809 | pass (≥ +3) |
| documents | 43 (the repeat) | .645 | .624 | +2.1 pt [+0.1, +4.2], p .049 | .809 | **under +3** |
| photos | 42 / 43 | .684 / .679 | .662 / .652 | +2.2 / +2.7 pt, p .017 / .003 | .717 | no loss |
| text | 42 / 43 | .717 / .719 | .722 / .714 | −0.5 / +0.5 pt, p .59 / .65 | .807 | no loss |

Jobs: seed 42 194990 / 194991 / 195047, seed 43 195194 / 195296 / 195297. Before finetuning, P's slots already kept
more of untrained dense pages: page word recall +8.6 pt [+4.9, +12.7] (100 pages, job 194826).
Context only (a number this wake designed, decides nothing): averaging both seeds per question gives documents +2.7 pt
[+1.2, +4.3], photos +2.4 [+1.1, +3.8], text 0.0.

**Why it comes to you.** The law (CAMPAIGN.md "Owner checkpoints" (4)) gives the final verdict to the owner. Its bar
for a gain is +3 pt with the CI above 0, at the first seed AND at the repeat; the repeat missed by 0.9 pt, and the
law forbids a third seed. Adopting P anyway means accepting a gain under the house bar: a choice of direction.
Every other arm is closed (S, W by gate 1; L by your ruling of 2026-12-03). 223.5 GPU-h spent in all, about 211 of
them against the 225 budget (you released P's first finetune, 12.5, outside it); nothing is left to launch.

**Options.**
- **A (recommended), 0 GPU-h:** verdict "consistent with a gain of about 2-3 pt on documents and photos, not confirmed
  at the bar". Hand the numbers to the pisco chats as a candidate for the next stage-2 recipe, flagged "under the bar
  at the repeat" (their choice to use it). Then the campaign writes its report and retro and stands down.
- **B, 0 GPU-h here:** verdict "adopt". Hand the pisco chats "use fp32 trainable weights in stage 2 from now on".
  Cost for them: every stage 2 takes about 17 % longer (38.5 h vs 32.9 h on one A100). Then report, retro, stand down.
- **C, 0 GPU-h:** close P with no hand-off at all. Then report, retro, stand down.

**Recommendation: A.** It keeps the house bar as written and still puts the only positive result of the campaign in
front of whoever designs the next stage 2, with its numbers and its weakness. Answer with A, B or C.
