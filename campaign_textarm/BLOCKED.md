# Owner checkpoint — campaign textarm, 2026-12-25 (updated wake 10, 20:30)

**One question left for you: the budget (below).** It appears twice — section 2 has the current numbers,
section 1 is the earlier copy of the same question, kept because the harness restores an unanswered question.
Answering either one closes both.

**The second question — arm B's 2 GPU-hour preparation — is gone from this file: the loop was told the law
already gives it that decision, so it took it.** The teacher labels for arm B's 4,000 new training rows are
being written now (job 206036, about 1.4 GPU-hours). Its 20-step start-up test waits for a free training slot.
Neither commits the 31 GPU-hours of arm B's real training, which still waits for your answer below.

**Nothing is stalled while you read:** arm R seed 43 (job 205959) and arm W seed 43 (job 205957)
are training, and both of their reads are already chained behind them (jobs 205969 and 205958). They finish on
their own and the campaign keeps writing results without an answer here.

**What changed since wake 8:** the 1.5 GPU-hour precondition read you accepted is done (1.07 GPU-h spent). It
**passes**, and by a wide margin — the 600-question held-out set of tables, web pages, app screens and diagrams
has 22 to 26 points of room between the compressed model and an uncompressed decoder reading the same pages raw.
The full table is `docs/textarm_results.md` table 2d. So arm B — part (b) of your own question — is now a real
experiment rather than a guess, and the only thing in its way is the budget below.

---

## 2. The campaign is projected past its 120 GPU-hour budget

**In plain words:** the campaign was budgeted 120 GPU-hours. Running everything the law describes now costs about
138. The overrun is not waste — it is wall-clock time at a speed the campaign does not control (the same recipe on
the same machine ran 1.7× slower during part of one run). Dropping one arm brings the whole campaign back inside
120 and still answers all three of your questions.

| what | budgeted (GPU-h) | spent or committed (GPU-h) |
|---|---|---|
| gate 0, all feasibility checks | 1.5 | **1.2** (done) |
| adopted baseline reads (jobs 204646 / 204647) | 0 | **2.4** (done) |
| teacher labels for arm W's 12,000 text rows | 3 | **1.5** (done) |
| arm R (part c), seeds 42 + 43, with reads | 26 | **19.3** done + ≈ 19 running = **≈ 38** |
| arm W (part a), seeds 42 + 43, with reads | 34 | **16.3** done + ≈ 16 running = **≈ 32** |
| arm B precondition read (your standing rule, 2026-12-25) | 1.5 | **1.1** (done, PASSES) |
| **round 1 total** | **66** | **≈ 77** |
| round 2: arm B (labels + smoke + 2 finetunes + reads) | 34 | **≈ 33**, not started |
| round 2: arm S, the same-size twin | 28 | **≈ 28**, not started |
| **campaign total** | **120** | **≈ 138 with both · ≈ 110 with arm B only** |

Why arm R overran: its seed-42 cell needed 18.3 GPU-h against the 12 budgeted, because it ran at 120–148 seconds
per step for 320 steps and 86–94 for the rest — one job, one machine, one data stream. Wall-clock time is now
asked from the slowest speed an arm's own full run has shown, which is why seed 43 asked 26.5 h.

**What each option buys:**

| option | GPU-h | which of your questions get answered |
|---|---|---|
| (i) raise the budget to ~140, run the law as written | ≈ 138 | (a), (b), (c) **and** the follow-up "is it the new rows' content or just more rows?" |
| **(ii) keep 120, run arm B, drop arm S** | **≈ 110** | (a), (b), (c) — the follow-up is parked |
| (iii) keep 120, stop after arms R and W | ≈ 77 | (a) and (c); **(b) closes unanswered** |

**I recommend (ii).** It answers all three questions you asked inside the original 120 GPU-hours and parks only
the follow-up. Arm S asks whether a winning arm's gain comes from its new rows' *content* or merely from having
*more rows* — worth knowing, but it is a second-order question, and arm B is one of the three you actually asked.
Note what (ii) leaves open: arm R trains 499 optimizer steps against the default finetune's 437, so without arm S
the campaign cannot separate "4,000 text rows" from "4,000 more rows of any kind".

**If you pick (i) or (ii), one thing to confirm or change:** arm B passes at **+3 points on the 600-question
held-out set, with its interval above zero, at both seeds** — your standing document bar applied to this set. The
law asks you to confirm it before any arm-B training hour.

**A second cap, found at wake 10, which (i) and (ii) both need you to lift:** the campaign may launch **30 jobs in
total** (`CAMP_MAX_CELLS=30` in its settings file, which the loop may not edit). **28 are used** after today's
teacher-labelling job. Arm B needs **5 more** — one start-up test, two trainings, two reads — so option (ii) needs
the job allowance raised to about **34**, and option (i) with arm S as well to about **40**. This is a counter, not
GPU time: the GPU-hour figures in the table above do not change. Option (iii) needs no change. Please say the new
number together with your choice; without it the loop stops at 30 and writes a new question.

**What the loop does with the last 2 jobs meanwhile:** it keeps them for a restart of a seed-43 training that runs
out of wall-clock time and for its read — the only unplanned work the law lets it do on its own.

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
