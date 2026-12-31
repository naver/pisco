# Text-only PISCO — the reference read (campaign `textonly`)

**What this is.** One fixed text-only waypoint: a compressed model trained on plain text only, read on two
public question sets with today's judge, so a new training-set recipe can be tested here before anyone spends
page GPU-hours on it. Owner's words (`campaign_textonly/QUESTION.md:4-5`): *"we need waypoint to compare. and
text-only maybe a easy one to have"*.

**The question.** On plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**Status 2026-12-31 (wake 22): the campaign is COMPLETE. Gate 1 is closed in full at both training
seeds, gate 2's three trained comparisons — how many question rows, at which learning rate, and the whole
published question set with no pretraining — are closed at both seeds, and gate 3's reference is written and
final. The last cell landed today: the second training seed of the 452,959-row rung (job 208610, COMPLETED,
39.92 GPU-hours) and its three-part read (job 208611, COMPLETED, 3.36 GPU-hours), both healthy on every
condition of the campaign's health list. Final spend about 199 of the 185-GPU-hour budget — the overrun the
owner accepted in writing on 2026-12-29 — over 30 of 30 cells. Nothing is left to launch, and every number
below is read at two seeds.**

**The new fact, and it is the campaign's second lesson: 4.5 times the question rows almost replace the
pretraining stage, at both seeds.** The same finetune recipe with no pretraining answered 37.8 % / 29.3 % of
the two question sets at 100,000 rows (39.1 % / 31.3 % at the second seed). At 452,959 rows — the whole
published set, still with no pretraining — it answers **69.1 % out-of-domain text and 69.4 % multi-hop
text**, pooled over the two seeds. Question by question that is **+30.6 and +39.2 points** over the
100,000-row rung that differs from it in nothing but the number of rows (pooled over both seeds, n 3,000
question-seed pairs, intervals [+28.7, +32.6] and [+37.1, +41.3], p .000). It still lands **1.97 points
(out-of-domain) and 1.93 points (multi-hop) below** the text-pretrained 100,000-row rung — both **inside**
this campaign's ±2-point "no difference registered" band, though on the one-chunk read of the same
out-of-domain questions the pretrained rung is ahead by **4.0 points** with its interval above zero. Read as
cost: the pretrained route needs a pretraining stage this project measured at **about 322 GPU-hours**
(4 A100 × 80.6 h, never repeated) plus 8.7 GPU-hours of finetune; the no-pretraining route needs **40 GPU-hours
per seed** and nothing else.

1. **One pretraining stage before the question finetune is what makes compression work on plain text at all.**
   The same finetune with no pretraining answers 37.8 % / 29.3 % of the two question sets at the first seed and
   39.1 % / 31.3 % at the second; with text pretraining first it answers 71.3 % / 70.8 % and 70.7 % / 71.9 %.
   Question by question that is **+33.5 and +41.5 points** at the first seed and **+31.7 and +40.7 points** at
   the second — sixteen to twenty times the 2-point bar, every confidence interval far above zero.
2. **Which corpus that pretraining used does not matter here.** Page-image pretraining in place of text
   pretraining, same finetune after it, moves **+0.4 and +0.5 points** at the first seed and **+0.9 and −1.0
   points** at the second: all four inside the law's ±2-point band, so the reading is "no difference
   registered at n 1,500", at both seeds.

**Gate 2 (how large the finetune must be): CLOSED — 3.6 times the question rows are not worth their cost, and
the answer is the same whichever way the bar is read.** 100,000 rows minus 28,000 rows, same start and same
recipe, question by question: **+0.9 and +1.3 points** on the deciding out-of-domain set and **+2.3 and +1.7
points** on the multi-hop set (first seed / second seed). All four readings are positive and none is large.
On the two seeds pooled into one 3,000-question test — the shape the owner fixed on 2026-12-27 — the multi-hop
set gives **+1.97 points** (290 questions won against 231 lost, i.e. 59 net of 3,000), interval [+0.5, +3.4],
p .011, and the out-of-domain set +1.1 points. **+1.97 is below the +2-point level by 0.03 of a point — one
net question in three thousand — so the larger finetune is still not recommended**, while its direction is
real (the interval excludes zero). What the pooled reading does change: 28,000 rows now qualify as "the
smallest size whose step to the next size up is inside ±2 points", which the per-seed reading denied.
Honest summary: **the step from 28,000 to 100,000 rows buys about 1 to 2 points of multi-hop text and nothing
out-of-domain — real, but smaller than the level this campaign calls worth its cost.** Read instead under the
project-wide bar the owner lowered on 2026-12-28 (pooled gain of at least 2 standard errors, both seeds
positive, and a pass on a test this small counts only as a *hint* to confirm elsewhere), the multi-hop step
would clear that hint bar — +1.97 points is 2.58 standard errors — and the out-of-domain step would not
(1.48). **This campaign keeps the bar written into its law before its cells ran, so its verdict is unchanged**;
the full side-by-side is the table in "Gate 2's first deciding difference" below.

**Gate 2 (at which learning rate): CLOSED at both seeds — no difference registered.** Training the same
100,000 rows at a learning rate of 0.00002 instead of 0.0001 moves **+0.5 and −0.3 points** on the deciding
out-of-domain set and **−0.1 and −1.0 points** on the multi-hop set (first seed / second seed). All six
readings, including the one-chunk reads, are inside the law's ±2-point band and no interval excludes zero, so
the page chain's lower rate stands and nothing is gained or lost by changing it. Unlike the size answer, **this
one does not flip with the shape of the bar**: pooled over the two seeds (3,000 questions) it is +0.1 points
on the out-of-domain set and −0.6 on the multi-hop set.

Every rung that has a pretraining stage is still **7.7 to 12.3 points** short of the same decoder reading
the text uncompressed — measured question by question, **twenty-eight** paired readings, every interval above
zero — so the owner's 2-point good-enough bar is met by **no rung**. The 452,959-row rung is **11.3 to 12.3
points** short at its two seeds, the two 100,000-row rungs with no pretraining 40.7 to 51.9 points short, all
measured the same way. **Final spend about 199 GPU-hours** against a 185-hour budget — the overrun the owner
accepted in writing when he funded the second seed — over **30 of 30 cells** and 22 wakes. **Nothing is open:
every gate is read at two seeds and the reference is written.**

Terms used once: *slot* = one `<MEM>` token, the compressed stand-in for 8 text tokens; *judge accuracy* = share of
questions a Qwen3-8B rubric judge marks answered; *paired* = the same 1,500 questions for both models, difference
with a bootstrap 95% confidence interval and an exact McNemar test; *pt* = percentage point; *floor* = the same
questions given another question's documents, i.e. what the decoder answers from its own memory alone.

---

## Table 1 — gate 0, does this campaign's instrument work at all

| check | what it measures | n | number measured | bar | verdict |
|---|---|---|---|---|---|
| 0(a) known positive, HotpotQA seed 42 | extra-text-rows finetune − default finetune, judge accuracy (pt) | 1,500 pairs | **+9.7 pt** [+7.6, +11.7], McNemar p .000, 204 won / 59 lost | re-derive the recorded +9.7 within ±0.1 pt | **PASS** |
| 0(a) known positive, HotpotQA seed 43 | same, other seed (pt) | 1,500 pairs | **+9.1 pt** [+6.9, +11.2], p .000, 202 / 65 | recorded +9.1 within ±0.1 pt | **PASS** |
| 0(a) self-pair | a result file paired with itself (pt) | 1,500 pairs | **+0.000**, 0 discordant | exactly 0.0 | **PASS** |
| 0(a) blocking positive, MRQA | uncompressed decoder − default finetune (pt) | 1,500 pairs | **+9.5 pt** [+7.1, +11.7], p .000, 234 / 92 | ≥ +5 pt | **PASS** |
| 0(a) blocking positive, HotpotQA | uncompressed decoder − default finetune (pt) | 1,500 pairs | **+23.4 pt** [+20.8, +26.1], p .000, 426 / 75 | ≥ +10 pt | **PASS** |
| 0(b) overlap, MRQA | questions of the published finetune set that are also test questions (%) | 1,500 test questions vs 453,023 training rows | **0.13 %** (2 questions) at 28k / 100k / the whole set | ≤ 1 % = record as a limit; > 10 % stops the campaign | **PASS**, recorded as a limit |
| 0(b) overlap, HotpotQA | same (%) | 1,500 | **0.00 %** | as above | **PASS** |
| 0(b) overlap, long-text repeat set | same (%) | 2,246 rows | **0.00 %** | as above | **PASS** — the repeat set is usable |
| 0(c) build, arm F | a model built from the config with no pretraining: steps run, loss, saved files, config identity | 20 steps = 2,560 rows | 20/20 steps, mean training loss **1.446**, 0 NaN / 0 OOM / 0 traceback, model saved, config identity check passes on all 10 keys | the path runs and the config matches | **PASS** (build half) |
| 0(c) answers, arm F | share of the 50 sampled MRQA rows the smoke model answers non-empty (%) | 50 rows | **100.0 %** (50 / 50), 50 / 50 judged, 0 unparseable, answers 39–558 characters | ≥ 90 % | **PASS** (answer half) |
| 0(d) deciding read, MRQA | the same known positive re-derived on the **256-token-chunk** read that decides MRQA (pt) | 1,500 pairs | **+2.7 pt** [+0.9, +4.5], McNemar p .005, 116 won / 76 lost | 95 % interval above 0 | **REGISTERS** — gates 1 and 2 may be read on it |

In plain words: the measuring instrument reproduces every difference it is supposed to reproduce, gives exactly
zero when it compares a file with itself, the published training set does not contain the test questions, a
model with no pretraining does train, and the read that will decide the MRQA column can see a training difference
of the size this campaign is looking for.

Evidence: `expQ/textonly/gate0/instrument.txt` (0(a), CPU, 0 GPU-h); job 204838 with
`expQ/textonly/cpu_204838.out` and `expQ/textonly/gate0/smoke_overlap.json` (0(b), CPU, 0 GPU-h);
`expQ/textonly/ft_to_204967.out` and `expQ/textonly/gate0/gate0c_answer_half.txt` (0(c), job 205058);
`expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (0(d)).

Measured speed, for sizing later runs: **40.1 seconds per optimiser step** at effective batch 128 on one A100
(smoke 204967), confirmed on seven full cells — the six 781-step cells ran at **39.7 to 40.8 s/step**
(8.6 to 8.9 GPU-h each: arm F 205119 / 205956, arm S1 205120 / 206056, arm S2 205740 / 206228) and the two
219-step cells at **38.5 to 39.4 s/step** (2.37 to 2.40 GPU-h: Z28 206340 / 206769) and the two lower-rate
cells at **39.7 to 40.3 s/step** (8.64 to 8.77 GPU-h: L 206616 / 206851). The one 3,539-step cell ran a
little slower, **41.1 s/step** (145,600 s / 3,539 steps = 40.48 GPU-h, job 207829), so size a long cell at
41 s/step rather than 40. A full three-part judge
read (both sets, three parts in one job) measured **3 h 11 min to 3 h 27 min = 3.18 to 3.45 GPU-h** over nine
reads (205741, 205955, 206055, 206339, 206615, 206768, 206850, 206866, 206867; a tenth, 206225, took 2 h 24 min
after a preemption that cost it 1.5 h and kept its finished first part). A two-part floor read (wrong
documents, both sets) costs **what the model writes, not what the set contains**: on `ft_D_s42` it measured
**1 h 03 min = 1.05 GPU-h** for both sets (job 204875, 0.89 s of decoding per question), on the reference
`ft_S2_s42` **1 h 12 min for the first set** (job 206936, 2.76 s per question) and **1 h 17 min for the
second** (job 206990, 2.62 s per question) = **2.62 GPU-h for the pair** — the reference answers a wrong
document with 225 to 234 characters against `ft_D_s42`'s 71, so a wall sized from 204875's total times out.
Size a wrong-document read at **≈ 2.8 s per question per set** taken from the model's own
`time_decode_mean_s`, never from another model's total: the 2:05:00 wall derived that way for job 206990 held
with 48 min to spare.

**Health of the eleven trained rungs, reported because a score alone can hide a bug.** The eight 100,000-row
rungs ran 781 / 781 optimiser steps = **99,936 rows seen = 1 epoch**, the two 28,000-row rungs 219 / 219 steps
= **28,032 rows seen = 1 epoch**, and the 452,959-row rung 3,539 / 3,539 steps = **452,959 rows seen = 1
epoch**; all eleven: 0 NaN / 0 out-of-memory / 0 traceback, config check **0 unexpected**
differences outside the law's allow list, model written, and a training loss ending below its own first logged
point (the law's "collapse" case does not apply to any of them).

| rung | job | steps / rows seen | first → last logged loss | mean training loss | GPU-h |
|---|---|---|---|---|---|
| F seed 42 (no pretraining) | 205119 | 781 / 99,936 | 1.418 → 1.207 | 1.270 | 8.64 |
| F seed 43 | 205956 | 781 / 99,936 | 1.408 → 1.185 | 1.266 | 8.91 |
| S1 seed 42 (text pretraining) | 205120 | 781 / 99,936 | 0.774 → 0.577 | 0.625 | 8.67 |
| S1 seed 43 | 206056 | 781 / 99,936 | 0.780 → 0.571 | 0.625 | 8.73 |
| S2 seed 42 (page pretraining) | 205740 | 781 / 99,936 | 0.760 → 0.571 | 0.617 | 8.76 |
| S2 seed 43 | 206228 | 781 / 99,936 | 0.763 → 0.565 | 0.617 | 8.66 |
| Z28 seed 42 (28,000 rows) | 206340 | 219 / 28,032 | 0.807 → 0.672 | 0.717 | 2.40 |
| Z28 seed 43 | 206769 | 219 / 28,032 | 0.805 → 0.677 | 0.717 | 2.37 |
| L seed 42 (lr 2e-5) | 206616 | 781 / 99,936 | 0.821 → 0.622 | 0.648 | 8.77 |
| L seed 43 (lr 2e-5) | 206851 | 781 / 99,936 | 0.826 → 0.615 | 0.648 | 8.64 |
| **Z500 seed 42 (452,959 rows, no pretraining)** | **207829** | **3,539 / 452,959** | **1.459 → 0.566** | **0.764** | **40.48** |
| **Z500 seed 43 (452,959 rows, no pretraining)** | **208610** | **3,539 / 452,959** | **1.458 → 0.548** | **0.742** | **39.92** |

A training loss is **not** a result and decides nothing here.

**Health of the twelve reads** (205741 F s42, 205955 S1 s42, 206055 S2 s42, 206225 F s43, 206339 S1 s43,
206615 S2 s43, 206768 Z28 s42, 206850 Z28 s43, 206866 L s42, 206867 L s43, **207830 Z500 s42**,
**208611 Z500 s43**). Three parts
each, three distinct files each, 1,500 / 1,500 rows judged on every part, `judge_unparseable` **0** on every
part, **0** `exceeds` in any log, mean answer length 166 to 212 characters per part, **5 of 54,000** answers
above 1,200 characters and **0** empty. Slots actually used per question:
**53.3** on the one-chunk MRQA read, 54.6 in 256-token chunks, 177.3 on HotpotQA at 10 paragraphs. The
eval-code md5s all eleven jobs printed are identical to the reference read's (job 204778), so their files pair
with every adopted read. The two **floor** reads of the reference (206936 part 1, 206990) pass the same list:
1,500 / 1,500 rows judged each, `judge_unparseable` **0**, **0** empty predictions, **0** of 3,000 answers
above 1,200 characters, mean answer 234.4 and 224.9 characters, `rc=0`, the same six md5s.

---

## Table 2 — the ladder and the finetune sizes

Compression is the same in every row: **8 text tokens per slot, 53.3 slots per question**.
Uncompressed decoder on the same questions: **MRQA 80.7 %**, **HotpotQA 81.2 %**. The owner's good-enough bar is
a gap of **≤ 2 pt** to that decoder. The gap columns are taken on the **deciding** reads (MRQA in 256-token
chunks where that read exists, else the one-chunk read, marked ᵒ). Rows above the rule are reads already on
disk that every new rung is paired against; rows below it are this campaign's own rungs.

| model (what it is) | start | rows of question finetune | lr | seed | MRQA ↑ (%, one chunk) | MRQA ↑ (%, 256-token chunks — the deciding read) | HotpotQA ↑ (%, 10 paragraphs) | MRQA gap ↓ (pt, bar 2) | HotpotQA gap ↓ (pt, bar 2) | GPU-h (train + read) | job |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uncompressed decoder (no compression) | — | — | — | — | **80.7** | — | **81.2** | 0.0 | 0.0 | — | `expQ/base_qwen35_4b` |
| **floor**: compressed model `ft_D`, WRONG documents | page pretraining | 28,000 | 2e-5 | 42 | **25.7** | — | **24.0** | — | — | 1.05 | 204875 |
| **floor**: THE REFERENCE `ft_S2_s42`, WRONG documents | page pretraining | 100,000 | 1e-4 | 42 | **12.6** | — | **9.5** | — | — | 2.62 | **206936 + 206990** |
| **floor**: uncompressed decoder, WRONG documents | — | — | — | — | **7.5** | — | **4.5** | — | — | — | 204874 |
| page stage 2, no question finetune | page pretraining | 0 | — | — | 68.0 | — | — | 12.7ᵒ | — | — | `expQ/qgen/D_s2` |
| text pretraining, no question finetune | 5M text chunks | 0 | — | — | 67.4 | — | — | 13.3ᵒ | — | — | 204696 + 204822 |
| July text-only model (old slot layout) | 5M text chunks | 100,000 | 1e-4 | 42 | 57.7 | **66.5** | 64.5 | 14.2 | 16.7 | — | 204778 / 204871 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 42 | 71.2 | **70.1** | 57.8 | 10.6 | 23.4 | — | adopted / 204868 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 43 | 71.5 | — | 58.5 | 9.2ᵒ | 22.7 | — | adopted |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 42 | 73.5 | **72.7** | 67.5 | 8.0 | 13.7 | 0.4 | adopted / 204966 |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 43 | 72.5 | — | 67.6 | 8.2ᵒ | 13.6 | — | adopted |
| **F — no pretraining** | new model from the config | 100,000 | 1e-4 | **42** | **37.7** | **37.8** | **29.3** | **42.9** | **51.9** | 8.6 + 3.5 | **205119 / 205741** |
| **F — no pretraining** | new model from the config | 100,000 | 1e-4 | **43** | **40.0** | **39.1** | **31.3** | **41.6** | **49.9** | 8.9 + 2.4 | **205956 / 206225** |
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | **42** | **71.8** | **71.3** | **70.8** | **9.3** | **10.4** | 8.7 + 3.4 | **205120 / 205955** |
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | **43** | **72.9** | **70.7** | **71.9** | **9.9** | **9.3** | 8.7 + 3.3 | **206056 / 206339** |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | **42** | **73.0** | **71.7** | **71.3** | **8.9** | **9.9** | 8.8 + 3.2 | **205740 / 206055** |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | **43** | **71.7** | **71.7** | **70.9** | **9.0** | **10.3** | 8.7 + 3.3 | **206228 / 206615** |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | **42** | **71.1** | **70.9** | **69.0** | **9.8** | **12.2** | 2.4 + 3.3 | **206340 / 206768** |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | **43** | **71.8** | **70.4** | **69.3** | **10.3** | **11.9** | 2.4 + 3.3 | **206769 / 206850** |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | **42** | **72.7** | **72.3** | **71.1** | **8.4** | **10.1** | 8.8 + 3.2 | **206616 / 206866** |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | **43** | **72.5** | **71.3** | **69.9** | **9.3** | **11.3** | 8.6 + 3.2 | **206851 / 206867** |
| **Z500 — the whole published set, NO pretraining** | new model from the config (arm F's start) | **452,959** (the whole published set minus its 64-row in-training eval split) | 1e-4 | **42** | **67.6** | **68.8** | **68.9** | **11.9** | **12.3** | 40.5 + 3.1 | **207829 / 207830** |
| **Z500 — the whole published set, NO pretraining** | new model from the config (arm F's start) | **452,959** | 1e-4 | **43** | **69.1** | **69.3** | **69.9** | **11.3** | **11.3** | 39.9 + 3.4 | **208610 / 208611** |

### Gate 1's first deciding difference — does text pretraining earn its cost? **CLOSED, both seeds: YES**

Bar (its pooled form, owner 2026-12-27): **≥ +2 pt on the two seeds pooled, pooled interval above 0, on MRQA or
HotpotQA, and positive at both seeds**. Cleared on **both** sets at
**both** seeds, by sixteen to twenty times. Sources: `expQ/textonly/gate1/gate1_s42_S1_pairings.txt` and
`gate1_s43_S1_pairings.txt`, n 1,500 paired per row.

| comparison (set, read) | seed | S1 ↑ (%) | F ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| **S1 − F, MRQA 256-token chunks (the deciding read)** | 42 | 71.3 | 37.8 | **+33.5** | [+30.7, +36.4] | .000 | 577 / 74 |
| **S1 − F, MRQA 256-token chunks (the deciding read)** | 43 | 70.7 | 39.1 | **+31.7** | [+28.9, +34.3] | .000 | 542 / 67 |
| **S1 − F, HotpotQA at 10 paragraphs** | 42 | 70.8 | 29.3 | **+41.5** | [+38.7, +44.4] | .000 | 687 / 64 |
| **S1 − F, HotpotQA at 10 paragraphs** | 43 | 71.9 | 31.3 | **+40.7** | [+37.7, +43.8] | .000 | 680 / 70 |
| S1 − F, MRQA one chunk (reported) | 42 | 71.8 | 37.7 | +34.1 | [+31.3, +36.9] | .000 | 572 / 60 |
| S1 − F, MRQA one chunk (reported) | 43 | 72.9 | 40.0 | +32.9 | [+30.1, +35.6] | .000 | 558 / 64 |

The two seeds agree to within 1.8 pt on every line, so the size of the effect is a property of the recipe, not
of one run. **Either way of reading the bar gives the same verdict** — per seed (both seeds clear +2 pt with
the interval above zero) or pooled over the two seeds — so the owner's open question about the bar's shape does
not touch this gate.

By question source, chunked MRQA (250 questions each, seed 42 / seed 43): the gain is largest exactly where the
passage is indispensable — RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP
**+40.8 / +38.0**, RACE **+36.8 / +37.2** — and smallest where the decoder can answer from its own knowledge:
TextbookQA **+8.8 / +6.8**, BioASQ **+20.8 / +18.4**. On HotpotQA the multi-hop "bridge" questions gain
**+50.2 / +49.2 pt** and the "comparison" questions only **+7.3 / +6.9**.

In plain words: a compressed model given only the question finetune, with no pretraining at all, does not learn
to build usable slots. Pretraining is not a polish step here — it is the step that makes compression work.

### Gate 1's second deciding difference — does page pretraining beat text pretraining on text? **CLOSED, both seeds: NO DIFFERENCE REGISTERED**

Same bar. Sources: `expQ/textonly/gate1/gate1_s42_S2_pairings.txt` and `gate1_s43_S2_pairings.txt`, n 1,500
paired per row. The two rungs differ only in which pretrained checkpoint the identical finetune starts from
(plus the two dtype overrides the law's allow-list requires of any arm starting from `expQ/firstshot/D/model`).

| comparison (set, read) | seed | S2 ↑ (%) | S1 ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| **S2 − S1, MRQA 256-token chunks (the deciding read)** | 42 | 71.7 | 71.3 | **+0.4** | [−1.3, +2.1] | .705 | 90 / 84 |
| **S2 − S1, MRQA 256-token chunks (the deciding read)** | 43 | 71.7 | 70.7 | **+0.9** | [−0.7, +2.7] | .322 | 93 / 79 |
| **S2 − S1, HotpotQA at 10 paragraphs** | 42 | 71.3 | 70.8 | **+0.5** | [−1.3, +2.2] | .646 | 89 / 82 |
| **S2 − S1, HotpotQA at 10 paragraphs** | 43 | 70.9 | 71.9 | **−1.0** | [−2.7, +0.7] | .293 | 81 / 96 |
| S2 − S1, MRQA one chunk (reported) | 42 | 73.0 | 71.8 | +1.2 | [−0.5, +2.8] | .184 | 91 / 73 |
| S2 − S1, MRQA one chunk (reported) | 43 | 71.7 | 72.9 | −1.3 | [−3.2, +0.6] | .193 | 86 / 105 |

All four deciding differences sit inside the law's ±2 pt band, at both seeds, so the reading is **"no
difference registered at n 1,500"** — never "the two pretrainings are equal", because ±2 pt is inside
HotpotQA's own half-width. The verdict is the same whether the bar is read per seed or on the two seeds pooled:
a pooled estimate lies between two per-seed estimates that are themselves inside the band.

No question source moves either. The largest per-source difference on chunked MRQA is ±1.6 pt at seed 42 and
±2.8 pt at seed 43 (TextbookQA +2.8), every interval crossing zero. One subset is worth naming because its
interval does not cross zero at one seed: HotpotQA **bridge** questions give **+0.4 pt** at seed 42 and
**−2.2 pt** [−4.2, −0.3] p .032 at seed 43 (n 1,197), while **comparison** questions give +0.7 and +3.6 pt. The
two seeds disagree in sign on both subsets, which is what a null looks like at this n — but it is reported, not
hidden.

**This is the campaign's second written prediction and it came out right at both seeds** (`CAMPAIGN.md:164`).

Reported beside it, deciding nothing: S2 − F is **+33.9 / +32.6 pt** on chunked MRQA and **+42.0 / +39.7 pt**
on HotpotQA (seed 42 / seed 43, p .000 everywhere) — within 1.0 pt of S1 − F at each seed, as expected if the
two pretrainings are interchangeable here.

### Gate 2's first deciding difference — are 100,000 finetune rows worth more than 28,000? **READ AT BOTH SEEDS**

Bar for recommending the larger set: **≥ +2 pt with the 95 % interval above 0 on MRQA or HotpotQA at BOTH
seeds**; the smaller set wins if the step up is inside ±2 pt on both sets at both seeds. Sources:
`expQ/textonly/gate2/gate2_s42_Z28_pairings.txt` and `gate2_s43_Z28_pairings.txt`, n 1,500 paired per row. The
two rungs differ only in `data.samples` (100,000 → 28,000); same start `expQ/firstshot/D/model`, same recipe,
same seed.

| comparison (set, read) | seed | 100k ↑ (%) | 28k ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| **100k − 28k, MRQA 256-token chunks (the deciding read)** | 42 | 71.7 | 70.9 | **+0.9** | [−1.1, +2.9] | .434 | 124 / 111 |
| **100k − 28k, MRQA 256-token chunks (the deciding read)** | 43 | 71.7 | 70.4 | **+1.3** | [−0.7, +3.3] | .238 | 126 / 107 |
| **100k − 28k, HotpotQA at 10 paragraphs** | 42 | 71.3 | 69.0 | **+2.3** | [+0.2, +4.4] | .042 | 149 / 115 |
| **100k − 28k, HotpotQA at 10 paragraphs** | 43 | 70.9 | 69.3 | **+1.7** | [−0.3, +3.7] | .134 | 141 / 116 |
| 100k − 28k, MRQA one chunk (reported) | 42 | 73.0 | 71.1 | +1.9 | [+0.1, +3.8] | .048 | 115 / 86 |
| 100k − 28k, MRQA one chunk (reported) | 43 | 71.7 | 71.8 | −0.1 | [−2.3, +1.8] | .949 | 123 / 125 |

**THE DECIDING READ IS THE POOLED ONE** (owner, 2026-12-27: the +2-point level stays, read on the two seeds
pooled into one 3,000-question-seed test — every `query_id` suffixed `#s42` / `#s43`; file
`expQ/textonly/gate2/gate2_pooled_Z28_pairings.txt`, built from the same four result files, each arm's pooled
mean equal to the average of its two per-seed means). The per-seed rows above are reported beside it.

| comparison (set, read), **pooled over the two seeds** | n pairs | 100k ↑ (%) | 28k ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| **100k − 28k, HotpotQA at 10 paragraphs (the deciding pooled read)** | 3,000 | 71.1 | 69.1 | **+1.97** | [+0.5, +3.4] | .011 | 290 / 231 |
| 100k − 28k, MRQA 256-token chunks | 3,000 | 71.7 | 70.6 | +1.07 | [−0.3, +2.5] | .152 | 250 / 218 |
| 100k − 28k, MRQA one chunk | 3,000 | 72.3 | 71.4 | +0.9 | [−0.4, +2.2] | .220 | 238 / 211 |

**Verdict under the pooled bar the owner fixed on 2026-12-27: 100,000 rows are NOT recommended over 28,000,
and 28,000 is the recommended size of the two.** The deciding pooled difference is **+1.97 pt**, not the
"+2.0" a one-decimal table prints: it is 290 questions won minus 231 lost = **59 net of 3,000 pairs**, and
59 / 3,000 = 1.967 pt. One more net question would have made it +2.00. So the point estimate falls **0.03 pt
below the +2-pt level**, with its interval above zero — the step is real in direction, short of the level this
campaign calls worth its cost. (Exact figure cross-checked by the pisco chat, job 207818,
`expQ/evalcheck/bar_review/bar_review.txt` section 1, which re-derives it per question from the same files and
reports +1.97 [+0.3, +3.5] under a normal approximation.)

**What the pooled shape did change**: the law's other clause — "the recommended size is the smallest whose
difference to the next size up is inside ±2 pt" — now **selects 28,000 rows**, because pooled both differences
(+1.07 and +1.97 pt) are inside that band, whereas per seed the multi-hop +2.3 pt at seed 42 put 28,000
outside it and the clause then selected no size at all. **The pass-bar question therefore changed no verdict
about 100,000 rows; it only let the smaller size be named.**

**THE SAME READING UNDER THE PROJECT-WIDE BAR THE OWNER LOWERED ON 2026-12-28** (`CLAUDE.md`, "Setting a
campaign's pass bar"; an armed campaign keeps the bar of its own law and reports the project reading beside
it). That rule, for a test of 1,500 questions or fewer, is: **pooled gain ≥ 2 standard errors, both seeds
positive — and a pass there is only a HINT, to be confirmed on other questions before anything is adopted.**
Standard error of a paired difference = √(won + lost) / n pairs.

| deciding set (pooled, n 3,000 pairs) | difference (pt) | standard error (pt) | difference ÷ standard error | 2-SE level (pt) | both seeds positive? | project rule (hint) | this law's +2-pt level |
|---|---|---|---|---|---|---|---|
| **HotpotQA at 10 paragraphs** | **+1.97** | 0.76 | **2.58** | +1.52 | yes (+2.3 / +1.7) | **passes (a hint)** | **misses by 0.03 pt** |
| MRQA, 256-token chunks | +1.07 | 0.72 | 1.48 | +1.44 | yes (+0.9 / +1.3) | does not pass | misses |
| MRQA, one chunk (reported) | +0.90 | 0.71 | 1.27 | +1.41 | no (+1.9 / −0.1) | does not pass | misses |

**Nothing in this campaign changes.** The verdict of record stays the one above — 100,000 rows are not
recommended over 28,000 — because an armed campaign keeps the bar written into its own law before the cells
ran. What the project rule adds is one line of context for whoever re-uses these numbers: on multi-hop text
the step up to 100,000 rows would clear the project's small-test hint bar, on out-of-domain text it would not,
and the project's own rule calls that a hint needing confirmation on other questions, not an adoption. It is
also a bar lowered **after** these numbers were on disk, which `CLAUDE.md` names as the thing not to go
looking for — so it is reported here once, next to the pre-registered verdict, and never used to re-open it.

Where the gain sits, at both seeds: the multi-hop **bridge** questions, **+3.3 pt** [+0.8, +5.6] p .009 at seed
42 and **+2.2 pt** [−0.3, +4.4] p .093 at seed 43 (n 1,197), while **comparison** questions give −1.7 and
−0.3 pt (n 303). On MRQA no source moves at both seeds in the same direction beyond the noise: BioASQ +4.0 /
+2.0 pt, TextbookQA −4.8 / −2.4 pt.

So on the full evidence **3.6 times the finetune rows buy about 1 to 2 points of multi-hop text and nothing
out-of-domain**. The law's third prediction ("100,000 beat 28,000 by more than +2 to +5 pt on MRQA") is
**wrong on MRQA at both seeds** (+0.9 and +1.3 pt) and is marked so in `CAMPAIGN.md`.

### Gate 2's third difference — the whole published question set, with no pretraining: **CLOSED at both seeds — 4.5× the rows nearly replace the pretraining stage**

The owner funded this rung on 2026-12-27 in one form: **the paper's recipe at the paper's size** — all
452,959 rows of the published finetune set, **no pretraining stage at all**. What it asks: the same finetune
at 100,000 rows with no pretraining collapsed to 37.8 % / 29.3 % — **can 4.5 times the question rows build the
compressor-to-decoder connector that 100,000 rows could not?** **Answer: very nearly, and it replicates.**

Seed 42: job 207829 (COMPLETED, 1 d 16 h 29 min on one A100 = **40.48 GPU-hours**) read as job 207830
(COMPLETED, 3 h 09 min = **3.14 GPU-hours**). Seed 43, funded by the owner on 2026-12-29 and landed
2026-12-31: job 208610 (COMPLETED, 1 d 15 h 55 min = **39.92 GPU-hours**) read as job 208611 (COMPLETED,
3 h 21 min = **3.36 GPU-hours**). Both trainings ran 3,539 / 3,539 steps = 452,959 rows = exactly 1 epoch with
no preemption. Scores, seed 42 / seed 43: **out-of-domain text 68.8 / 69.3 %** in 256-token chunks (the
deciding read), 67.6 / 69.1 % as one chunk, **multi-hop text 68.9 / 69.9 %** at 10 paragraphs.

**The deciding reading — one knob, rows only** (both models are built from the config with a random connector;
`data.samples` is the only difference; controls 205119 + 205741 at seed 42 and 205956 + 206225 at seed 43).
The pooled row is the campaign's bar: the two seeds' recorded files concatenated, n 3,000 question-seed pairs.

| set and read | 452,959 rows ↑ (%) | 100,000 rows ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost | n pairs |
|---|---|---|---|---|---|---|---|
| **MRQA out-of-domain, 256-token chunks (deciding), POOLED** | **69.1** | 38.4 | **+30.6** | [+28.7, +32.6] | .000 | 1049 / 130 | 3,000 |
| MRQA out-of-domain, one chunk (reported), POOLED | 68.4 | 38.8 | **+29.5** | [+31.6, +27.7]ᶜ | .000 | 1012 / 126 | 3,000 |
| **HotpotQA multi-hop, 10 paragraphs, POOLED** | **69.4** | 30.3 | **+39.2** | [+37.1, +41.3] | .000 | 1318 / 143 | 3,000 |
| MRQA, 256-token chunks, seed 42 | 68.8 | 37.8 | +31.0 | [+28.1, +33.7] | .000 | 535 / 70 | 1,500 |
| MRQA, 256-token chunks, seed 43 | 69.3 | 39.1 | +30.3 | [+27.5, +33.0] | .000 | 514 / 60 | 1,500 |
| HotpotQA, 10 paragraphs, seed 42 | 68.9 | 29.3 | +39.7 | [+36.9, +42.6] | .000 | 665 / 70 | 1,500 |
| HotpotQA, 10 paragraphs, seed 43 | 69.9 | 31.3 | +38.7 | [+35.9, +41.6] | .000 | 653 / 73 | 1,500 |

ᶜ printed as A − B with the rung as B, so the interval is shown as the launcher printed it; its sign is the
rung's gain. **Verdict: fifteen to twenty times this campaign's +2-point level, pooled interval far above
zero, positive at both seeds — more question rows, with no pretraining, earn their cost outright.**

Every question source moves the same way: on out-of-domain text the gain runs from **+9.6 points** on
TextbookQA (the source a 4B decoder can often answer from memory) to **+45.2** on DuoRC and **+44.4** on
RelationExtraction; on multi-hop text the bridge questions gain **+47.8** and the comparison questions
**+7.6** (seed 42; seed 43 reproduces the ordering). So this is not one source carrying the result.

**Reported — against the text-pretrained 100,000-row rung** (arm S1, jobs 205120 + 205955 and 206056 + 206339)
and against gate 3's reference (arm S2, jobs 205740 + 206055 and 206228 + 206615). This comparison changes two
things at once (rows **and** start weights), so it is never read as a one-knob result:

| set and read | 452,959 rows, no pretraining ↑ (%) | text pretraining + 100,000 rows ↑ (%) | difference (pt) | 95 % CI | McNemar p | n pairs |
|---|---|---|---|---|---|---|
| **MRQA, 256-token chunks (deciding), POOLED** | **69.1** | **71.0** | **−1.97** | [−3.4, −0.5] | .014 | 3,000 |
| MRQA, one chunk, POOLED | 68.4 | 72.4 | **−4.00** | [−5.6, −2.5] | .000 | 3,000 |
| **HotpotQA, 10 paragraphs, POOLED** | **69.4** | **71.4** | **−1.93** | [−3.3, −0.4] | .014 | 3,000 |
| MRQA, 256-token chunks, seed 42 / seed 43 | 68.8 / 69.3 | 71.3 / 70.7 | −2.5 / −1.4 | [−4.7,−0.3] / [−3.5,+0.7] | .025 / .231 | 1,500 each |
| HotpotQA, 10 paragraphs, seed 42 / seed 43 | 68.9 / 69.9 | 70.8 / 71.9 | −1.9 / −2.0 | [−4.3,+0.5] / [−4.1,−0.0] | .116 / .063 | 1,500 each |
| *(against the reference, page pretraining + 100,000 rows, POOLED)* | 69.1 / 68.4 / 69.4 | 71.7 / 72.3 / 71.1 | **−2.63 / −3.97 / −1.67** | [−4.1,−1.1] / [−5.5,−2.5] / [−3.1,−0.1] | .001 / .000 / .036 | 3,000 each |

**In plain words.** Pretraining is still worth a little, and the two seeds agree on how little: on both
**deciding** reads the pretrained 100,000-row rung is ahead by **under 2 points** — 1.97 on out-of-domain text
and 1.93 on multi-hop text, both **inside** this campaign's ±2-point "no difference registered" band, so under
its own rule the difference does not register. On the **reported** one-chunk read of the same out-of-domain
questions the pretrained rung is ahead by **4.0 points** with its interval above zero, which is the honest
caveat: the two routes are not identical, they are close. At 100,000 rows the same no-pretraining recipe was
**31 to 42 points** behind. What the rung costs is the other half: **40 GPU-hours of question rows per seed and
nothing else**, against a pretraining stage this project measured at **4 A100 × 80.6 h ≈ 322 GPU-hours** (never
repeated, `campaign_textonly/QUESTION.md:64`) plus 8.7 GPU-hours of finetune. **For anyone who does not already
own a pretrained compressor, the cheap route gets within 2 points of the expensive one on both deciding reads.**

**Limits, stated because they matter more than the headline.**
- **Not read as the size question.** This rung differs from the 100,000-row rung of gate 2 in two things at
  once — rows *and* starting weights — so it cannot close "how large must the finetune be" on the page
  chain's start. **That question stays open above 100,000 rows**, and this document records it as a limit of
  the campaign, not as a result.
- **Close is not equal.** Three of the six reported readings against a pretrained rung have an interval wholly
  below zero (the one-chunk read at both seeds pooled, and the reference comparison on two of three reads).
  "Nearly replaces" is the right phrase; "replaces" is not.
- **The law's written prediction does not apply in this form, and is marked as such.** The prediction was
  "500,000 rows beat 100,000 by +2 to +5 points on MRQA" *from the same page-pretrained start* — a cell the
  owner did not fund. In the form that ran, the step from 100,000 to 452,959 rows **without** pretraining is
  +30.6 points pooled, six times the top of that range; the two are not the same comparison.

**Health of the rung and its reads** (`expQ/textonly/gate2/z500_health_207829_207830.txt` and
`z500_health_208610_208611.txt`): both trainings 3,539 / 3,539 steps = 1 epoch, config check **0 unexpected**
differences under the law's allow list, **0 NaN / 0 inf** in the 90 logged loss points each, **0 traceback /
0 out-of-memory / 0 CUDA error**, training loss 1.459 → 0.566 (seed 42) and 1.458 → 0.548 (seed 43) with each
last-10 mean below its own first point, one segment and no resume in either. Reads: 3 of 3 parts `rc=0`,
1,500 / 1,500 rows judged per part, `judge_unparseable` 0 six times, **0** `exceeds` in either log, longest
answer 722 / 693 characters against a 512-token cap (so 0 of 9,000 answers at the cap), mean answer 170 to 189
characters, the six eval-code md5s identical to reference read 204778's in both.

### Gate 2's second deciding difference — does the learning rate matter at 100,000 rows? **CLOSED, both seeds: NO DIFFERENCE REGISTERED**

Same bar as the size difference: a rate is recommended over the other only at **≥ +2 pt with the 95 % interval
above 0, pooled over the two seeds and positive at each**, else "no difference registered; the page chain's 2e-5 stands"
(`CAMPAIGN.md:56`). Sources: `expQ/textonly/gate2/gate2_s42_L_pairings.txt` and `gate2_s43_L_pairings.txt`,
n 1,500 paired per row. The two rungs differ only in `hf_training.learning_rate` (1e-4 → 2e-5); same start
`expQ/firstshot/D/model`, same 100,000 rows = 781 steps = 1 epoch, same seed.

| comparison (set, read) | seed | lr 2e-5 ↑ (%) | lr 1e-4 ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| **2e-5 − 1e-4, MRQA 256-token chunks (the deciding read)** | 42 | 72.3 | 71.7 | **+0.5** | [−1.4, +2.5] | .643 | 118 / 110 |
| **2e-5 − 1e-4, MRQA 256-token chunks (the deciding read)** | 43 | 71.3 | 71.7 | **−0.3** | [−2.3, +1.6] | .791 | 111 / 116 |
| **2e-5 − 1e-4, HotpotQA at 10 paragraphs** | 42 | 71.1 | 71.3 | **−0.1** | [−2.2, +1.9] | .949 | 123 / 125 |
| **2e-5 − 1e-4, HotpotQA at 10 paragraphs** | 43 | 69.9 | 70.9 | **−1.0** | [−3.1, +1.1] | .388 | 124 / 139 |
| 2e-5 − 1e-4, MRQA one chunk (reported) | 42 | 72.7 | 73.0 | −0.3 | [−2.1, +1.7] | .782 | 102 / 107 |
| 2e-5 − 1e-4, MRQA one chunk (reported) | 43 | 72.5 | 71.7 | +0.9 | [−1.1, +3.0] | .447 | 131 / 118 |

**Verdict: no difference registered at n 1,500; the page chain's 2e-5 stands.** All six readings are inside the
±2 pt band, no interval excludes zero, and the two seeds disagree in sign on every set — what a null looks like
at this n. **The verdict does not change with the shape of the bar**, which is what separates this answer from
the size answer: pooled over the two seeds (n 3,000 question-seed pairs,
`expQ/textonly/gate2/gate2_pooled_L_pairings.txt`) the difference is **+0.1 pt** [−1.3, +1.5] p .925 on chunked
MRQA, **−0.6 pt** [−2.0, +0.9] p .479 on HotpotQA and **+0.3 pt** [−1.1, +1.6] p .744 on one-chunk MRQA.

In plain words: a five-times-lower learning rate trains to the same answer quality on text. The law's fourth
prediction ("lr 1e-4 beats 2e-5 at 100,000 rows") is **wrong at both seeds** and is marked so in
`CAMPAIGN.md:164`. Practically this matters because the page chain already uses 2e-5: a text recipe tested here
can be carried to pages without changing the rate, and the rate is one fewer thing to tune.

### The two 100,000-row rungs against the models already on record (reported, decides no gate)

| comparison (n 1,500 paired) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|
| **S1 − `ft_Tfull` (previous best text model), HotpotQA, seed 42** | **+3.3** | [+0.9, +5.8] | .011 | 211 / 161 |
| **S1 − `ft_Tfull`, HotpotQA, seed 43** | **+4.3** | [+1.9, +6.9] | .001 | 221 / 156 |
| **S2 − `ft_Tfull_s42`, HotpotQA** | **+3.8** | [+1.3, +6.4] | .004 | 222 / 165 |
| S1 − `ft_Tfull_s42`, MRQA 256-token chunks | −1.4 | [−3.7, +1.0] | .270 | 154 / 175 |
| S1 − `ft_Tfull_s43`, MRQA one chunk | +0.5 | [−1.9, +2.8] | .750 | 180 / 173 |
| S2 − `ft_Tfull_s42`, MRQA 256-token chunks | −1.0 | [−3.5, +1.4] | .450 | 164 / 179 |
| S1 − `ft_D_s42` (default page finetune), HotpotQA | **+13.0** | [+10.4, +15.7] | .000 | 326 / 131 |
| S1 − `ft_D_s43`, HotpotQA | **+13.5** | [+10.7, +16.4] | .000 | 344 / 142 |
| S1 − `ft_D_s42`, MRQA 256-token chunks | +1.3 | [−1.3, +3.8] | .356 | 200 / 181 |
| S1 − `ft_D_s43`, MRQA one chunk | +1.5 | [−1.1, +3.8] | .271 | 193 / 171 |
| S2 − `ft_D_s42`, MRQA 256-token chunks | +1.7 | [−0.9, +4.1] | .221 | 205 / 180 |
| S1 − July text-only model, MRQA one chunk (seed 42) | **+14.1** | [+11.5, +16.5] | .000 | 304 / 92 |
| S1 − July text-only model, HotpotQA (seed 42) | **+6.3** | [+4.1, +8.4] | .000 | 189 / 94 |

In plain words: the text-pretrained 100,000-row rung holds the **best HotpotQA readings this project has
measured, at both seeds** (70.8 % and 71.9 % against 67.5 % and 67.6 % for the previous best, +3.3 and +4.3 pt
with both intervals above zero), and it sits level with the page-trained models on MRQA (every difference
inside the noise band). The caveat stays: `ft_Tfull` differs from these rungs in start weights, training set
and stage set at once, so this is a waypoint comparison, not a controlled one.

### The gap to the uncompressed decoder — measured question by question

Earlier wakes quoted this gap as a difference of two averages. It is now a paired test on the same 1,500
questions (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`,
`gate1_s43_gap_to_uncompressed.txt`, `expQ/textonly/gate2/gate2_s42_Z28_pairings.txt`,
`gate2_s43_Z28_pairings.txt`, `gate2_L_gap_to_uncompressed.txt`,
`gate2_s42_Z500fromF_pairings.txt`, `gate2_s43_Z500fromF_pairings.txt`,
`gate2_Z500fromF_gap_to_uncompressed.txt`), which is what the owner's 2-pt bar needs.
**Twenty-eight readings, every one between 7.7 and 12.3 pt, every interval above zero.** Pooled over the two
seeds (n 3,000 question-seed pairs) the 452,959-row rung is **11.6 pt** behind on chunked out-of-domain text,
**12.3 pt** on the one-chunk read and **11.8 pt** on multi-hop text
(`expQ/textonly/gate2/gate2_Z500fromF_gap_to_uncompressed.txt`).

| rung | seed | set and read | uncompressed ↑ (%) | rung ↑ (%) | gap (pt) ↓, bar 2 | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|---|
| S1 text pretraining | 42 | MRQA, 256-token chunks | 80.7 | 71.3 | **9.3** | [+7.1, +11.7] | .000 | 225 / 85 |
| S1 text pretraining | 43 | MRQA, 256-token chunks | 80.7 | 70.7 | **9.9** | [+7.7, +12.3] | .000 | 240 / 91 |
| S1 text pretraining | 42 | MRQA, one chunk | 80.7 | 71.8 | **8.9** | [+6.7, +11.2] | .000 | 224 / 91 |
| S1 text pretraining | 43 | MRQA, one chunk | 80.7 | 72.9 | **7.7** | [+5.6, +10.1] | .000 | 210 / 94 |
| S1 text pretraining | 42 | HotpotQA, 10 paragraphs | 81.2 | 70.8 | **10.4** | [+8.1, +12.7] | .000 | 257 / 101 |
| S1 text pretraining | 43 | HotpotQA, 10 paragraphs | 81.2 | 71.9 | **9.3** | [+6.9, +11.7] | .000 | 253 / 114 |
| S2 page pretraining | 42 | MRQA, 256-token chunks | 80.7 | 71.7 | **8.9** | [+6.7, +11.2] | .000 | 227 / 93 |
| S2 page pretraining | 43 | MRQA, 256-token chunks | 80.7 | 71.7 | **9.0** | [+6.9, +11.3] | .000 | 222 / 87 |
| S2 page pretraining | 42 | MRQA, one chunk | 80.7 | 73.0 | **7.7** | [+5.6, +9.9] | .000 | 206 / 91 |
| S2 page pretraining | 43 | MRQA, one chunk | 80.7 | 71.7 | **9.0** | [+7.0, +11.1] | .000 | 221 / 86 |
| S2 page pretraining | 42 | HotpotQA, 10 paragraphs | 81.2 | 71.3 | **9.9** | [+7.5, +12.3] | .000 | 253 / 104 |
| S2 page pretraining | 43 | HotpotQA, 10 paragraphs | 81.2 | 70.9 | **10.3** | [+7.8, +12.6] | .000 | 262 / 108 |
| Z28, 28,000 rows | 42 | MRQA, 256-token chunks | 80.7 | 70.9 | **9.8** | [+7.6, +12.0] | .000 | 228 / 81 |
| Z28, 28,000 rows | 42 | HotpotQA, 10 paragraphs | 81.2 | 69.0 | **12.2** | [+9.6, +14.7] | .000 | 295 / 112 |
| Z28, 28,000 rows | 43 | MRQA, 256-token chunks | 80.7 | 70.4 | **10.3** | [+8.1, +12.5] | .000 | 234 / 80 |
| Z28, 28,000 rows | 43 | MRQA, one chunk | 80.7 | 71.8 | **8.9** | [+6.7, +11.1] | .000 | 219 / 86 |
| Z28, 28,000 rows | 43 | HotpotQA, 10 paragraphs | 81.2 | 69.3 | **11.9** | [+9.6, +14.5] | .000 | 284 / 105 |
| L, lr 2e-5 | 42 | MRQA, 256-token chunks | 80.7 | 72.3 | **8.4** | [+6.2, +10.7] | .000 | 212 / 86 |
| L, lr 2e-5 | 43 | MRQA, 256-token chunks | 80.7 | 71.3 | **9.3** | [+7.1, +11.7] | .000 | 225 / 85 |
| L, lr 2e-5 | 42 | MRQA, one chunk | 80.7 | 72.7 | **8.0** | [+5.9, +10.2] | .000 | 201 / 81 |
| L, lr 2e-5 | 43 | MRQA, one chunk | 80.7 | 72.5 | **8.1** | [+5.9, +10.4] | .000 | 210 / 88 |
| L, lr 2e-5 | 42 | HotpotQA, 10 paragraphs | 81.2 | 71.1 | **10.1** | [+7.7, +12.5] | .000 | 262 / 111 |
| L, lr 2e-5 | 43 | HotpotQA, 10 paragraphs | 81.2 | 69.9 | **11.3** | [+8.9, +13.7] | .000 | 274 / 105 |
| **Z500, 452,959 rows, no pretraining** | 42 | MRQA, 256-token chunks | 80.7 | 68.8 | **11.9** | [+9.6, +14.1] | .000 | 259 / 81 |
| **Z500, 452,959 rows, no pretraining** | 42 | HotpotQA, 10 paragraphs | 81.2 | 68.9 | **12.3** | [+9.8, +15.0] | .000 | 297 / 113 |
| **Z500, 452,959 rows, no pretraining** | 43 | MRQA, 256-token chunks | 80.7 | 69.3 | **11.3** | [+9.0, +13.7] | .000 | 256 / 86 |
| **Z500, 452,959 rows, no pretraining** | 43 | MRQA, one chunk | 80.7 | 69.1 | **11.5** | [+9.2, +14.0] | .000 | 266 / 93 |
| **Z500, 452,959 rows, no pretraining** | 43 | HotpotQA, 10 paragraphs | 81.2 | 69.9 | **11.3** | [+8.9, +13.6] | .000 | 271 / 102 |

In plain words: the best text-only rung this campaign has built still loses about one question in eleven to the
uncompressed decoder, and that loss is real at every reading and **at both seeds** — the confidence interval
never touches zero. The owner's good-enough bar (within 2 pt at 8 tokens per slot) is met by **no rung**. The
rung with no pretraining at all (arm F) is kept out of the table above because it is a different order of
magnitude, but it is now measured the same way (`expQ/textonly/gate1/gate1_armF_gap_to_uncompressed.txt`, six
paired readings, n 1,500 each, all p .000): **42.9 / 41.6 pt** behind on chunked MRQA, **43.0 / 40.7** on
one-chunk MRQA and **51.9 / 49.9** on HotpotQA (seed 42 / seed 43), every interval above zero. Earlier wakes
quoted this range as a difference of two averages; it is now a paired test, and the numbers agree.

### Why arm F fails, and the controls that rule out a read artefact

**Arm F's own paired differences** (`expQ/textonly/gate1/armF_s42_pairings.txt`, n 1,500 each, reported):
arm F − `ft_D_s42` on chunked MRQA **−32.3 pt** [−35.0, −29.6]; arm F − July text-only model on one-chunk MRQA
**−20.0 pt** [−22.7, −17.1]; the same on HotpotQA **−35.2 pt** [−38.2, −32.3].

**The chunk-length mismatch is not what holds arm F down — tested per question, with a control**
(`expQ/textonly/gate1/chunk_regime_paired.txt`, n 1,500 paired each). Reading a passage as 256-token chunks
instead of one chunk of up to 4,096 tokens is worth **+0.1 pt** for arm F [−0.9, +1.2] p .902 (34 questions won,
32 lost) and **−0.5 pt** for arm S1 [−1.9, +1.1] p .621 (70 / 77) — no difference on either. The control the
same test must see, the July text-only model, gives **+8.8 pt** [+6.7, +10.9] p .000 (198 / 66), the effect the
law recorded. So the test can detect a read-regime effect of this size and finds none here: neither rung's score
is a read artefact.

**Where arm F fails, by question source** (chunked MRQA, 250 questions each, **both seeds**): DuoRC
**9.6 % / 10.8 %** and RACE **16.0 % / 14.0 %** — the two sources that need the passage — against TextbookQA
**71.2 % / 70.8 %** and BioASQ **66.0 % / 69.2 %**, where the decoder can answer from its own knowledge (the
measured wrong-document floor **depends on which model is asked**: `ft_D_s42` answers BioASQ 45.6 % and
TextbookQA 59.2 % from wrong documents (job 204875), the reference `ft_S2_s42` only 25.2 % and 32.4 %
(job 206936); on multi-hop text the same split shows comparison questions 59.7 % against 34.0 % and bridge
questions 15.0 % against 3.3 % (jobs 204875 / 206990) — so a floor is quoted with its model, never as one
number, and a two-way question is guessable whichever model answers it. The
pattern is the same at both seeds, no source moving more than 3.2 pt. Arms S1 and S2 repair exactly those at
seed 42: DuoRC 55.2 % / 56.8 %, RACE 52.8 % / 53.2 %, RelationExtraction 86.4 % / 86.8 %.

---

## Table 3 — the fixed reference

The reference below is chosen from the four rungs gates 1 and 2 have closed (S1, S2, Z28, L). **The
452,959-row rung cannot replace it, and that is now measured at both seeds**: gate 3 picks the rung with
the highest out-of-domain + multi-hop accuracy **at both seeds**, and the 452,959-row rung sums to **137.7 of
200** (seed 42) and **139.2** (seed 43) against this reference's **143.0** and **142.6** — 5.3 and 3.4 points
behind. Paired and pooled over the two seeds the reference is ahead by **+2.63 pt** on chunked out-of-domain
text and **+1.67 pt** on multi-hop text (n 3,000 each, p .001 / .036), so the choice is measured, not assumed.

One caveat kept in the open: read literally, "highest at both seeds" picks **no** rung — arm L leads at seed 42
(143.40 of 200) and arm S1 at seed 43 (142.66) against arm S2's 143.00 / 142.60. S2 is this campaign's
tie-break: the highest two-seed total (285.60 of 400 against 284.79 and 284.66) and the only rung within 0.4 pt
of the per-seed leader at both seeds. The three candidates sit **0.40 pt apart at seed 42 and 0.06 pt apart at
seed 43** — inside this project's measured seed spread — so the choice among them changes no conclusion here.

| field | value |
|---|---|
| model directory | **`expQ/textonly/ft_S2_s42/model`** (seed 42) and **`expQ/textonly/ft_S2_s43/model`** (seed 43) — arm **S2**: page pretraining + the pinned 100,000-row question finetune at lr 1e-4 |
| launcher line (committed) | `expmon launch --exp textonly -p gpu --requeue --time 11:00:00 scripts/textonly/ft_to.sbatch S2 42` (and `… S2 43`) |
| start weights | `expQ/firstshot/D/model` (the page-pretrained stage 2 the page chain already owns) |
| rows of question finetune | **99,936 rows seen = 1 epoch = 781 optimiser steps** of `maxoul/pisco_finetuning_data`, effective batch 128 |
| learning rate / seeds | **1e-4**; seeds **42** and **43** (the campaign measured 2e-5 as indistinguishable, so either rate reproduces this reference) |
| MRQA out-of-domain ↑ (%, 256-token chunks — the deciding read) | **71.7** (seed 42) and **71.7** (seed 43) |
| MRQA out-of-domain ↑ (%, one chunk) | 73.0 and 71.7 |
| HotpotQA ↑ (%, 10 paragraphs) | **71.3** (seed 42) and **70.9** (seed 43) |
| uncompressed decoder on the same questions ↑ (%) | MRQA **80.7**, HotpotQA **81.2** |
| gap to uncompressed ↓ (pt, paired, owner's bar 2) | MRQA **8.9** [+6.7, +11.2] and **9.0** [+6.9, +11.3]; HotpotQA **9.9** [+7.5, +12.3] and **10.3** [+7.8, +12.6]; all p .000 — **the bar is NOT met** |
| floor (same questions, another question's documents) ↑ (%) | MRQA **12.6** (job 206936) and HotpotQA **9.5** (job 206990), n 1,500 each, judge on every row, `judge_unparseable` 0. Against the comparable read of the page model `ft_D_s42` (25.7 / 24.0, job 204875, same sets and same argv), **paired per question**: **−13.1 pt** [−15.1, −10.9] on MRQA and **−14.5 pt** [−16.6, −12.4] on HotpotQA, McNemar p .000 both (`expQ/textonly/nodoc/floor_S2_minus_D_mrqa.txt`, `floor_S2_minus_D_hotpotqa.txt`) — the reference answers from parametric memory far less often, so its 71.7 / 71.3 is more credible, not less |
| compression | **8 text tokens per slot, 53.3 slots per question** (54.6 in 256-token chunks, 177.3 on HotpotQA at 10 paragraphs) |
| mean answer length | **170.5 to 183.3 characters** per set (measured on the reference's own six result files); **0 empty answers of 9,000**, 1 answer above 1,200 characters, 0 `exceeds` in either read log |
| GPU-h | **8.76 + 3.22** (seed 42, jobs 205740 + 206055) and **8.66 + 3.26** (seed 43, jobs 206228 + 206615) = **23.9 GPU-h** for the pair |
| read code (md5) | `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` (printed by every eval job, reference job 204778, re-confirmed by jobs 205741, 205955, 206055, 206225, 206339, 206615, 206768, 206850, 206866, 206867) + `paired_judge b1b5135d` |
| git SHA | `29dfced` (`arc`), the tree every cell of this campaign ran on |

**Why this rung.** The law picks the healthy rung with the highest out-of-domain + multi-hop accuracy at both
seeds. No rung is highest at both: the lower-rate rung leads at seed 42 (143.4 of 200 points summed over the
two sets) and the text-pretrained rung at seed 43 (142.7). **S2 is the only rung within 0.4 points of the best
at both seeds** (143.0 and 142.6) and has the highest two-seed total (285.6, against 284.8 for text
pretraining, 284.7 for the lower rate and 279.5 for the 28,000-row rung). Those three rungs are separated by
**less than the instrument can resolve** (half-widths ±1.7 pt on the out-of-domain set, ±2.1 pt on multi-hop),
so this is a tie-break, not a measured win — and the campaign measured the three differences behind it
(text vs page pretraining, 28k vs 100k rows, 1e-4 vs 2e-5) as "no difference registered". S2 also starts from
the checkpoint the page chain already owns, so a recipe that beats this reference can be carried straight to
pages.

In plain words: from here on, a new text training recipe is compared with **this read** — same two sets, same
judge, same 512-token answer cap, same 8 tokens per slot, paired question by question at both seeds — and never
with a number quoted from elsewhere. The bar a new recipe must clear is the one the owner set for the sibling
campaigns: **pooled over two seeds, at least +2 points, both seeds positive.**

---

Sources: `campaign_textonly/CAMPAIGN.md` (the law), `campaign_textonly/STATE.md` (live state),
`expQ/textonly/gate0/instrument.txt` and `expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (gate 0 output),
`expQ/textonly/gate1/gate1_s42_S1_pairings.txt` and `gate1_s43_S1_pairings.txt` (gate 1's first deciding
difference, both seeds), `expQ/textonly/gate1/gate1_s42_S2_pairings.txt` and `gate1_s43_S2_pairings.txt`
(gate 1's second deciding difference, both seeds),
`expQ/textonly/gate2/gate2_s42_Z28_pairings.txt`, `gate2_s43_Z28_pairings.txt` and
`gate2_pooled_Z28_pairings.txt` (gate 2's first deciding difference, both seeds and pooled),
`expQ/textonly/gate2/gate2_s42_L_pairings.txt`, `gate2_s43_L_pairings.txt` and `gate2_pooled_L_pairings.txt`
(gate 2's learning-rate difference, both seeds and pooled),
`expQ/textonly/gate2/gate2_s42_Z500fromF_pairings.txt` and `z500_health_207829_207830.txt` (gate 2's
452,959-row rung: its three pre-registered pairings, the gap to the uncompressed decoder, and its health list),
`expQ/textonly/gate2/gate2_L_gap_to_uncompressed.txt`,
`expQ/textonly/gate1/gate1_armF_gap_to_uncompressed.txt` (arm F against the uncompressed decoder, paired),
`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt` and `gate1_s43_gap_to_uncompressed.txt` (the paired gap
to the uncompressed decoder), `expQ/textonly/gate1/armF_s42_pairings.txt` and `chunk_regime_paired.txt` (arm F's
pairings and the read-regime control), `docs/firstshot_results.md:142,148,228-231` (the adopted reads). Live
page: `expmon display --exp textonly`.
