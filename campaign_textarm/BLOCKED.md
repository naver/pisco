# Owner checkpoint — campaign textarm, 2026-12-25 (wake 7, question 1 answered and removed at wake 8)

One question left. Nothing is stalled while you read: arm R seed 43 (job 205959), arm W seed 43 (job 205957),
arm W's seed-43 read (job 205958) and the three arm-B precondition reads (jobs 205960 / 205961 / 205962) are all
running.

Question 1 ("arm B — train the page-type rows, or not?") was taken by your standing rule at 18:44 and executed at
wake 8: the 1.5 GPU-hour precondition read is running. It is removed from this file. Its numbers reach you in
`docs/textarm_results.md` and in the next `STATE.md`; if the test set turns out not to be able to decide anything,
arm B's 34 GPU-hours are not spent and part (b) closes on that read.

---

## 1. The campaign is projected past its 120 GPU-hour budget

**In plain words:** the campaign was budgeted 120 GPU-hours. Finishing everything in the law now looks like
about 138. The overrun is not waste — it is wall-clock time at a speed the campaign does not control (the same
recipe on the same machine ran 1.7× slower during part of one run). You can raise the budget, drop arm S, or
stop after the two arms now running.

| what | budgeted (GPU-h) | spent or committed (GPU-h) |
|---|---|---|
| gate 0, all feasibility checks | 1.5 | **1.2** (done) |
| adopted baseline reads (jobs 204646 / 204647) | 0 | **2.4** (done) |
| teacher labels for arm W's 12,000 text rows | 3 | **1.5** (done) |
| arm R (part c), seeds 42 + 43, with reads | 26 | **19.3** done + ≈ 18 running = **≈ 37** |
| arm W (part a), seeds 42 + 43, with reads | 34 | **16.3** done + ≈ 17 running = **≈ 33** |
| arm B precondition read (your standing rule, 2026-12-25) | 1.5 | **≈ 1.5 running** |
| **round 1 total** | **63.5** | **≈ 77.5** |
| round 2: arm B (labels + 2 finetunes + reads) | 34 | not started, behind the precondition read |
| round 2: arm S, the same-size twin | 28 | not started |
| **campaign total** | **120** | **≈ 139** |

Why arm R overran: its seed-42 cell needed 18.3 GPU-h against the 12 budgeted, because it ran at 120–148 seconds
per step for 320 steps and 86–94 for the rest — one job, one machine, one data stream. We now ask for wall-clock
time from the slowest speed an arm's own full run has shown, which is why seed 43 asks 26.5 h.

**Your decision:** (i) raise the budget to ~140 GPU-h and let the law run as written; (ii) keep 120 and drop
**arm S** (the same-size twin, 28 GPU-h) — arm S only asks whether a winning arm's gain comes from its new rows'
content or from simply having more rows, which is a follow-up, not the owner's question; (iii) keep 120 and stop
after arms R and W, closing part (b) unanswered. **I recommend (ii)**: it answers all three of your questions
(a), (b), (c) inside the original 120 and parks only the follow-up.

## 2. The campaign is projected past its 120 GPU-hour budget

**In plain words:** the campaign was budgeted 120 GPU-hours. Finishing everything in the law now looks like
about 138. The overrun is not waste — it is wall-clock time at a speed the campaign does not control (the same
recipe on the same machine ran 1.7× slower during part of one run). You can raise the budget, drop arm S, or
stop after the two arms now running.

| what | budgeted (GPU-h) | spent or committed (GPU-h) |
|---|---|---|
| gate 0, all feasibility checks | 1.5 | **1.2** (done) |
| adopted baseline reads (jobs 204646 / 204647) | 0 | **2.4** (done) |
| teacher labels for arm W's 12,000 text rows | 3 | **1.5** (done) |
| arm R (part c), seeds 42 + 43, with reads | 26 | **19.3** done + ≈ 18 running = **≈ 37** |
| arm W (part a), seeds 42 + 43, with reads | 34 | **16.3** done + ≈ 17 running = **≈ 33** |
| **round 1 total** | **62** | **≈ 76** |
| round 2: arm B (labels + 2 finetunes + reads) | 34 | not started |
| round 2: arm S, the same-size twin | 28 | not started |
| **campaign total** | **120** | **≈ 138** |

Why arm R overran: its seed-42 cell needed 18.3 GPU-h against the 12 budgeted, because it ran at 120–148 seconds
per step for 320 steps and 86–94 for the rest — one job, one machine, one data stream. We now ask for wall-clock
time from the slowest speed an arm's own full run has shown, which is why seed 43 asks 26.5 h.

**Your decision:** (i) raise the budget to ~140 GPU-h and let the law run as written; (ii) keep 120 and drop
**arm S** (the same-size twin, 28 GPU-h) — arm S only asks whether a winning arm's gain comes from its new rows'
content or from simply having more rows, which is a follow-up, not the owner's question; (iii) keep 120 and stop
after arms R and W, closing part (b) unanswered. **I recommend (ii)**: it answers all three of your questions
(a), (b), (c) inside the original 120 and parks only the follow-up.
