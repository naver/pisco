# Owner checkpoint — campaign textarm, 2026-12-25 (wake 7)

Two questions, both required by this campaign's own law before it spends round 2. Nothing is stalled while you
read: arm R seed 43 (job 205959), arm W seed 43 (job 205957) and arm W's seed-43 read (job 205958) are running.

---

## 1. Arm B — train the page-type rows, or not? (34 GPU-hours)

**In plain words:** the question-answering finetune has never seen a table, a web page, an app screen or a
diagram. We built 4,000 training questions on those four page types and a 600-question held-out test for them.
Training and testing them costs about 34 GPU-hours. Saying yes buys the first measurement of whether widening
the finetune to those page types helps; saying no closes that part of the question and saves the 34 hours.
**I recommend a 1.5 GPU-hour read FIRST** that tells us whether the 600-question test can decide anything at
all — if it cannot, the 34 hours are not worth spending and the question answers itself.

**Everything arm B owed is now checked and passes:**

| check on arm B's new rows | n | measured | bar | verdict |
|---|---|---|---|---|
| training answers contain the reference answer (uncompressed decoder reads the raw page) | 100 rows | **86.0%** | ≥ 70% | PASS (job 204974) |
| rows read by the real training collator: no missing target, no over-long prompt | 800 rows over 4 sets | **0** failures, longest prompt 585 of 1,024 tokens | 0 and 0 | PASS (job 204973) |
| none of its pages sits in an evaluation set | 22,600 page images vs 8 evaluation sets | **0** confirmed by pixels, 0 exact hashes, 0 rows touched, all 32 pairs | 0 | PASS (job 204972) |
| the held-out test's pages are kept out of every training row | 4,000 training rows | `gold_pages_shared=0` | 0 | PASS (job 204962) |

**Rows per page type** (job 204962): tables 1,000 · web pages 1,000 · app screens 1,000 · diagrams 1,000 =
**4,000 training rows**; held-out test **600** (150 each); repeat test **600** (150 each, pages disjoint);
style-check twin (the page collections' own questions instead of ours) **450 of 600** — **app screens yield 0**,
because that collection stores captions, not questions, so screens would be judged on our generated questions
alone.

**What it costs, and what it still needs**
- teacher labelling of the 4,000 rows ≈ **3 GPU-h** (`data/textarm_pagetype_ft_4k_teacher` does not exist yet;
  the launcher expects it)
- two finetunes, seeds 42 and 43 ≈ **27 GPU-h** (563 steps = 1 epoch each)
- the reads ≈ **4 GPU-h** — total ≈ **34 GPU-h**

**My recommendation, cheapest sound option first (≈ 1.5 GPU-h, undoable, weakens no bar):**
read the existing baseline (`ft_Tfull`, both seeds) and the uncompressed decoder on the 600-question held-out
set and its 450-question style twin, **before any arm-B training**. Your law already makes this a precondition:
the set decides only if the uncompressed decoder beats the baseline on it by **≥ +10 pt at both seeds**. If that
gap is not there, the 600 questions cannot detect a +3 pt training gain either, arm B is not trained, and part (b)
closes for 1.5 GPU-h instead of 34. If the gap is there, arm B is worth its 34 hours and I launch it on your word.
This recommendation costs under 5 GPU-h and changes no direction, so your standing rule can take it as a REQUEST
without further reading.

**Your decision:** (i) run the 1.5 GPU-h precondition read now and decide arm B after it — my recommendation;
(ii) approve the whole 34 GPU-h of arm B now; (iii) drop arm B and close part (b).

---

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
