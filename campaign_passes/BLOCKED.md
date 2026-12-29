# BLOCKED — campaign passes — 2026-12-29 21:40 (wake 18; status refreshed by wake 20, 23:30 — the two questions are unchanged)

The campaign's first question is **answered and the answer is yes**: running the *same* page-pretraining dataset a
**second** time is worth **+2.1 points of document answers** (5,000 questions, two seeds pooled, both positive),
with **nothing lost** on photographs, single-passage text or multi-paragraph text, and at exactly the same
compression (107.1 slots per page, 8 tokens per slot). Full tables: `docs/passes_results.md` sections 4–6.

Two decisions are now the owner's, and **the campaign has nothing else left to run**: its last cell — the
no-finetune read of the two-pass stage-2 model (job 208640, 1.52 GPU-hours) — finished clean at 23:05 and was
paired on CPU at 0 GPU-hours. It completes the record: the two-pass model answers document questions **+2.9
points** better than the one-pass control **before any finetune touches it** (.633 against .603, n 1,500,
McNemar p 0.010), with photographs and single-passage text flat (+0.1 point each); `docs/passes_results.md`
section 3(ii). **102.7 of the 200 budgeted GPU-hours are spent; the queue holds no job of this campaign.**
(This paragraph is status, not a third question: wake 19 removed the `## ` heading it used to carry, because
the escalation check reads every section of this file as a question for the owner.)

---

## 1. Four passes (arm B): run it, and in which form?

**In plain words:** we know one extra pass of page pretraining is worth about +2 points on document questions; the
question is whether to spend the campaign's last ~97 GPU-hours finding out whether *four* passes is worth more than
two, and if so whether to buy the cheap version (continue the two-pass model for two more passes, 96 GPU-hours) or
the clean version (train four passes from scratch, 160 GPU-hours, which needs the budget raised from 200 to about
265).

**What has been measured.** One pass is the current recipe. Two passes, trained fresh with one learning-rate
schedule (job 206620, 63.8 GPU-hours), then finetuned at two seeds and read on the 5,000-question document test:

| Judge accuracy (%, higher is better), compressed slots only, 4 pages per question | n (questions) | Two passes (%) | One pass (%) | Difference (pt) | 95% interval (pt) |
|---|---|---|---|---|---|
| Documents, both seeds pooled — **the deciding number** | 10,000 pairs | **68.7** | **66.7** | **+2.08** | [+1.37, +2.83] |
| Documents, seed 42 | 5,000 | 69.1 | 66.5 | +2.64 | [+1.59, +3.69] |
| Documents, seed 43 | 5,000 | 68.4 | 66.8 | +1.52 | [+0.48, +2.60] |
| Photographs (guard), pooled | 3,000 | 68.6 | 68.6 | +0.00 | [−1.2, +1.2] |
| Single-passage text (guard), pooled | 3,000 | 72.6 | 71.3 | +1.2 | [−0.0, +2.4] |
| Multi-paragraph text, 10 paragraphs (guard), pooled | 3,000 | 61.1 | 58.1 | +2.9 | [+1.7, +4.2] |
| Uncompressed decoder on the same 5,000 documents (the ceiling) | 5,000 | 81.7 | 81.7 | — | — |

The gap to the uncompressed decoder narrows from 15.0 to **13.0 points**. The owner's "good enough" bar is within
2 points, so one extra pass closes about an eighth of the remaining distance.

**Why four passes is not obviously worth it.** The step from one pass to two cost 32 GPU-hours of extra training and
bought +2.1 points. If the step from two to four follows the usual diminishing return and is worth about +1 point,
**the deciding test passes it only half the time** (measured power: a true +3 pt passes 100%, +2 pt 99%, +1.5 pt
88%, +1 pt 50%, +0.5 pt 12%; `expQ/passes/gate2_power_bar1.txt`). So this is a real bet, not a formality — which is
why the law put it behind this checkpoint.

**The options, with measured costs** (one pass = 31.9 GPU-hours measured on arm A; gate-1 reads 3.8; two finetunes
22.2; four gate-2 reads 6.4). **97 GPU-hours are left of the 200 budgeted** (101.2 spent over 16 runs, ~1.6 in
flight).

| Option | What it is | Extra difference vs arm A | GPU-hours to a decision | Fits the 200-hour budget? |
|---|---|---|---|---|
| **B1 — continued** | two more passes started from the trained two-pass model | **one**: the linear learning-rate schedule restarts, so a null result would be ambiguous between "four passes stop helping" and "restarting the schedule hurt" | **96** (63.8 train + 3.8 + 22.2 + 6.4) — **67.6 if the page-rebuild gate stops it** after training | yes, with ~1 hour to spare |
| **B2 — fresh** | four passes from scratch, one schedule, exactly arm A's recipe with the pass count changed | **none** — a clean 1 / 2 / 4 ladder | **160** (127.6 train + 3.8 + 22.2 + 6.4) | no: needs the budget raised 200 → ~265 |
| **B3 — stop here** | adopt two passes, close the campaign | — | **0** | yes |

**Recommendation: B1, staged, spending at most 96 GPU-hours** — and only 67.6 if the cheap page-rebuild read after
training shows no change, which the law already treats as a stop. B1 is the cheapest sound option the law names; it
fits inside the budget already approved; and it is asymmetric in a useful way — a **win** at four passes is
unambiguous and immediately usable (it is also the recipe anyone would actually run: you already have a two-pass
model, you keep training it), while only a **null** would be muddied by the schedule restart. If the owner wants the
clean ladder instead, B2 is the same experiment without that ambiguity, at 64 GPU-hours more and a budget raise.

If B1 is chosen, one line of margin would help: preemption or a resume costs up to ~3.4 GPU-hours per segment, and
B1 leaves ~1 hour of headroom. **Raising the budget from 200 to 210 would cover that**; the campaign cannot raise
its own cap.

---

## 2. The follow-up the law names: more practice, or just these pages?

**In plain words:** we now know that training longer on the page-pretraining set helps document answers, but not
whether the model is getting better at reading pages in general or merely memorising the 159,353 pages it is shown
twice — telling those apart needs one run of the same length on a *different* set of pages, about 96 GPU-hours plus
the work of building that page set, and the law says it is a new campaign rather than an arm here.

**What already argues against memorisation, and why it is not enough.** On 100 dense PDF pages that no stage-2 run
has ever trained on, the two-pass model rebuilds **+12.7 points** more of the page's words than the one-pass control
([+8.9, +16.6], 87 pages better / 13 worse). That is a page-rebuilding measurement, not an answer measurement, and
it compares two models on pages neither trained on — it does not rule out that the *answer* gain comes from the
repeated pages specifically. The proper control is the same number of optimizer steps on **new** pages.

**Why it is a question and not an action.** `CAMPAIGN.md` "Dead ends / Out of scope" names this control explicitly:
*"the same number of steps on NEW pages … Each is a second variable and its own campaign; if arm A passes, the
new-pages control is the first follow-up and goes to the owner as ONE question."* Arm A passed, so the question is
now due. It also needs a second page set of about 160,000 rows to exist, which is data work this campaign may not do.

**The decision this needs:** whether to open that campaign next, and whether it comes **before** or **after** arm B
— the two cost about the same (~96 GPU-hours each) and **only one of them fits in what is left of this campaign's
budget.** No recommendation is offered on the order: it is a choice of direction, which the law reserves to the
owner.
