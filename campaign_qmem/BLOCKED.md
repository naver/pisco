## Start the second training seed now, or after the first seed's own score?

In plain words: if you say "wait", the second seed of the "question as slots" training starts only after the first
seed's accuracy is read (about 14:30 today), which costs nothing but delays the final answer by about 11 hours; if you
say "now", it starts today at 03:30 and costs about 13 GPU-hours that are wasted if the first seed already fails.

**What.** The law starts seed 43 of arm Q (finetune with the question given to the decoder as `<MEM>` slots, rate 8
tokens per slot) at the step-100 wake only if seed 42's held-out loss sits less than .137 above the control's
(`campaign_qmem/CAMPAIGN.md`, "Arm Q mid-run"). It does not: .513 vs .365 = +.148 (job 196239, 6,400 rows = 0.23
epoch, 0 NaN). So the law sends the seed-43 start to you.

**Why it missed.** The decoder is learning to read the question from slots, but slowly after 3,200 rows:

| rows seen (epoch) | train loss, question as slots ↓ | train loss, control (plain question) ↓ | gap |
|---|---|---|---|
| 640 (0.02) | .881 | .575 | +.306 |
| 3,200 (0.11) | .566 | .428 | +.138 |
| 6,400 (0.23) | .525 | .421 | +.104 |
| held-out, 6,400 rows (64 rows) | .513 | .365 | +.148 |

Same start model, same rows in the same order. A held-out gap of .15 at a quarter epoch does not say the arm will
fail, but it is not the "gap keeps shrinking" the bar asked for. A documents read of this step-100 model (job 196289)
lands ≈ 05:00; it decides nothing (it is paired with the control's FINAL model).

**Options.**

| option | GPU-hours now | when the final answer (both seeds) lands | risk |
|---|---|---|---|
| A. start seed 43 now | ≈ 13 (11.7 h finetune + reads; inside the 40 budget: 3.9 used + 13 for seed 42) | ≈ 2026-12-11 17:30 | 13 GPU-h for nothing if seed 42 fails gate 2 (a fail at either seed closes the arm) |
| B. wait for seed 42's gate-2 read (job 196240, ≈ 14:30) | 0 | ≈ 2026-12-12 04:30 | none; 11 h later |

**Recommendation: B, 0 GPU-hours.** Seed 42 alone can close the arm, and its read is 11 hours away. On the REQUEST
the wake does exactly this: at the seed-42 gate-2 wake it launches seed 43 (`scripts/qmem/ft_qc.sbatch 43`, same flags
as job 196239, reads chained like job 196240) only if seed 42 passes on its own (documents 95% CI lower bound above
−3 pt and no guard below −3 pt); if the documents lower bound falls between −4 and −3 pt, the law's "promising" owner
question comes first; below −4 pt the arm is closed with seed 42 alone and seed 43 is never trained.
