# BLOCKED — campaign textonly — written wake 19, 2026-12-29

## 1. Fund a second training seed of the 452,959-row text rung? (≈ 43.6 GPU-hours, 12.5 past the budget)

**In plain words:** training a compressed text model on *all* the published question rows and **no pretraining
at all** gets within 2 to 4 points of the model that had a 322-GPU-hour pretraining stage — if you say yes, we
run that recipe once more with a different random seed (≈ 43.6 GPU-hours, about two days, taking the campaign
from 153.9 to 197.5 of its 185-GPU-hour budget) so the "within 2 to 4 points" line is backed by two seeds like
every other number in this campaign; if you say no, the campaign closes today and that one line stays marked
"one seed, not confirmed".

**What was measured** (job 207829 trained, job 207830 read, both COMPLETED and healthy; evidence
`expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt`, n 1,500 paired per reading, Qwen3-8B rubric judge,
512-token answer cap, 8 tokens per slot):

| rung (all at training seed 42) | out-of-domain text ↑ (%, judge, 256-token chunks) | multi-hop text ↑ (%, judge, 10 paragraphs) | GPU-hours it cost |
|---|---|---|---|
| no pretraining, **100,000** question rows | 37.8 | 29.3 | 8.6 train + 3.5 read |
| **no pretraining, 452,959 question rows (the new rung)** | **68.8** | **68.9** | **40.5 train + 3.1 read** |
| text pretraining + 100,000 question rows | 71.3 | 70.8 | ≈ 322 pretrain (already paid) + 8.7 + 3.4 |
| same decoder, text **not** compressed | 80.7 | 81.2 | — |

Question by question: the new rung beats the 100,000-row rung that differs from it **only** in the number of
rows by **+31.0 points** out-of-domain [+28.1, +33.7] and **+39.7 points** multi-hop [+36.9, +42.6], p .000.
Against the text-pretrained rung it is **−2.5 points** out-of-domain [−4.7, −0.3] p .025 and **−1.9 points**
multi-hop [−4.3, +0.5] p .116.

**Why this comes to you and not decided here.** Your own rule (REQUEST of 2026-12-27 23:09, written into
`CAMPAIGN.md` gate 2(b)): a second seed is funded **only if** the first lands within 10 points of the
text-pretrained rung, and only with your word, because it overruns the budget. It lands within **2.5 points**,
so the condition you set is met. The only thing left to approve is the money: **43.6 GPU-hours**, which is
**12.5 hours past the 185-hour budget**, and 2 cells, which brings the campaign to exactly its 30-cell cap.

**What the second seed would and would not buy.**
- It would **not** change the campaign's deciding reading. +31 and +40 points is thirty to a hundred times the
  seed-to-seed spread this project has measured on these two sets (0.1 to 1.0 point); a replicate cannot move
  that verdict.
- It **would** firm up the one number that is the same size as seed noise: the 2-to-4-point shortfall to the
  pretrained rung. That is the line anyone would quote from this campaign — "cheap question rows nearly
  replace a 322-GPU-hour pretraining stage" — and it is the only line still resting on one seed. With two
  seeds it can be read the pooled way every other result here is read.

**Options**
1. **Fund the second seed** (seed 43, same committed launcher `scripts/textonly/ft_to.sbatch Z500 43`, read
   chained behind it). ≈ 43.6 GPU-hours, 2 cells, about 2 days wall. Budget 197.5 of 185.
2. **Close the campaign now at one seed.** 0 GPU-hours. The deliverable
   (`docs/textonly_reference.md`) keeps the rung's numbers and says plainly "one seed, not confirmed"; the
   2-to-4-point shortfall is never pooled and never adopted as a project fact.
3. **Fund it later, from another campaign's budget**, if the cheap-route claim becomes something you want to
   use. The model and both control reads stay on disk, so nothing is lost by waiting — only the pairing has
   to be redone.

**Recommendation: option 1, fund the second seed, 43.6 GPU-hours.** You already fixed the condition for asking
and it is met by a wide margin; the claim it confirms is the most useful thing this campaign found, and it is
the only one still at one seed. If the 12.5-hour overrun is not acceptable today, option 3 costs nothing and
keeps the door open — option 2 is the only one that permanently closes it.

*Nothing is launched for this until you answer (`expmon campaign resolve`). Everything else in this campaign
is finished: gate 1 closed at both seeds, both of gate 2's trained comparisons closed at both seeds, gate 3's
reference written. `NEXT` is `waiting-owner`.*
