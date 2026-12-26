# Text-only PISCO — the reference read (campaign `textonly`)

**What this is.** One fixed text-only waypoint: a compressed model trained on plain text only, read on two
public question sets with today's judge, so a new training-set recipe can be tested here before anyone spends
page GPU-hours on it. Owner's words (`campaign_textonly/QUESTION.md:4-5`): *"we need waypoint to compare. and
text-only maybe a easy one to have"*.

**The question.** On plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**Status 2026-12-26 (wake 10): gate 1's first question is answered at both training seeds — text pretraining
before the question finetune is what makes compression work on plain text at all.** The same finetune with no
pretraining answers 37.8 % / 29.3 % of the two question sets at the first seed and 39.1 % / 31.3 % at the
second; with text pretraining first it answers 71.3 % / 70.8 % and 70.7 % / 71.9 %. Question by question that
is **+33.5 and +41.5 points** at the first seed and **+31.7 and +40.7 points** at the second — sixteen to
twenty times the 2-point bar, with every confidence interval far above zero, and it reads the same whether the
bar is applied per seed or to the two seeds pooled. **Gate 1's second question — whether the page-image
pretraining the project already uses can replace that text pretraining — reads "no difference registered" at
the first seed (+0.4 and +0.5 points, inside the ±2-point band); its second seed waits on one reading run that
starts by itself around 11:25.** Every rung is still 8 to 10 points short of the same decoder reading the text
uncompressed (now measured question by question at both seeds), so the owner's 2-point good-enough bar is met
by nobody. Spend 63.0 of 185 GPU-h on finished cells, about 32 more booked in flight; 20 of 30 cells used. One
question waits on the owner (the SHAPE of the pass bar, 0 GPU-h, in `campaign_textonly/BLOCKED.md`); it holds
up nothing that is running, and it cannot change the answer above.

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
(smoke 204967), confirmed on four full cells — arm F seed 42 781 steps in 8 h 38 min = **39.7 s/step**, arm S1
seed 42 in 8 h 40 min = **40.0 s/step**, arm S2 seed 42 in 8 h 45 min = **40.2 s/step**, arm F seed 43 in
8 h 54 min = **40.8 s/step**. One 100,000-row finetune = 781 steps = **8.6 to 8.9 GPU-h**. A full three-part
judge read (both sets, three parts in one job) measured **3 h 13 min to 3 h 27 min = 3.22 to 3.45 GPU-h**
(jobs 205741, 205955, 206055; a fourth, 206225, took 2 h 24 min after a preemption that cost it 1.5 h and
kept its finished first part; a fifth, 206339, 3 h 18 min). Arm S1 seed 43 ran 781 steps in 8 h 44 min =
**40.1 s/step**. The 28,000-row rung is 219 steps and ran in **2 h 24 min = 39.4 s/step = 2.40 GPU-h**
(job 206340).

**Health of the six trained rungs, reported because a score alone can hide a bug.** The five 100,000-row rungs
ran 781 / 781
optimiser steps = **99,936 rows seen = 1 epoch**, 0 NaN / 0 out-of-memory / 0 traceback, config check
**0 unexpected**, model written, and a training loss ending below its own first logged point (the law's
"collapse" case does not apply). Arm F seed 42 (job 205119): loss 1.418 → 1.207, final mean 1.27. Arm S1 seed 42
(job 205120): 0.774 → 0.577, final mean 0.625. Arm S2 seed 42 (job 205740): 0.760 → 0.571, final mean 0.617,
grad-norm 0.031–0.043 throughout. Arm F seed 43 (job 205956): 1.408 → 1.185, final mean 1.266, grad-norm
0.016–0.027 — the seed-42 twin's signature to within 0.004 of final loss. Arm S1 seed 43 (job 206056):
0.780 → 0.571, final mean 0.625 — its seed-42 twin ended at 0.577 / 0.625. The sixth rung, **Z28 seed 42**
(job 206340, 28,000 rows), ran 219 / 219 steps = **28,032 rows seen = 1 epoch**, 0 NaN / 0 OOM / 0 traceback,
config check **4 differences, 0 unexpected** (all on the law's allow list), loss 0.807 → 0.672, final mean
0.717, model written. A training loss is **not** a result and decides nothing here.

**Health of the five reads so far (jobs 205741 arm F s42, 205955 arm S1 s42, 206055 arm S2 s42, 206225 arm F
s43, 206339 arm S1 s43).** Three parts each, three distinct files each, 1,500 / 1,500 rows judged on every part,
`judge_unparseable` **0** on every part, **0** `exceeds` in any log, mean answer length 202 / 205 / 188
characters (arm F s42), 181 / 182 / 171 (arm S1 s42), 178 / 179 / 171 (arm S2 s42), 207 / 212 / 190
(arm F s43) and 185 / 184 / 172 (arm S1 s43), **0 of 22,500** answers above 1,200 characters. Slots actually used per
question: **53.3** on the one-chunk MRQA read, 54.6 in 256-token chunks, 177.3 on HotpotQA at 10 paragraphs.
The eval-code md5s all five jobs printed are identical to the reference read's (job 204778), so their files
pair with every adopted read.

---

## Table 2 — the ladder and the finetune sizes

Compression is the same in every row: **8 text tokens per slot, 53.3 slots per question**.
Uncompressed decoder on the same questions: **MRQA 80.7 %**, **HotpotQA 81.2 %**. The owner's good-enough bar is
a gap of **≤ 2 pt** to that decoder. Rows above the rule are reads already on disk that every new rung is paired
against; rows below it are this campaign's own rungs.

| model (what it is) | start | rows of question finetune | lr | seed | MRQA judge accuracy ↑ (%, full system, one chunk) | MRQA ↑ (%, 256-token chunks — the deciding read) | HotpotQA judge accuracy ↑ (%, 10 paragraphs) | MRQA gap to uncompressed ↓ (pt, bar 2) | HotpotQA gap ↓ (pt, bar 2) | GPU-h (train + read) | job |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uncompressed decoder (no compression) | — | — | — | — | **80.7** | — | **81.2** | 0.0 | 0.0 | — | `expQ/base_qwen35_4b` |
| **floor**: compressed model, WRONG documents | page pretraining | 28,000 | 2e-5 | 42 | — | **25.7** | **24.0** | — | — | — | 204875 |
| **floor**: uncompressed decoder, WRONG documents | — | — | — | — | **7.5** | — | **4.5** | — | — | — | 204874 |
| page stage 2, no question finetune | page pretraining | 0 | — | — | 68.0 | — | — | 12.7 | — | — | `expQ/qgen/D_s2` |
| text pretraining, no question finetune | 5M text chunks | 0 | — | — | 67.4 | — | — | 13.3 | — | — | 204696 + 204822 |
| July text-only model (old slot layout) | 5M text chunks | 100,000 | 1e-4 | 42 | 57.7 | **66.5** | 64.5 | 14.2 | 16.7 | — | 204778 / 204871 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 42 | 71.2 | **70.1** | 57.8 | 9.5 | 23.4 | — | adopted / 204868 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 43 | 71.5 | — | 58.5 | 9.2 | 22.7 | — | adopted |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 42 | 73.5 | **72.7** | 67.5 | 7.2 | 13.7 | 0.4 | adopted / 204966 |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 43 | 72.5 | — | 67.6 | 8.2 | 13.6 | — | adopted |
| **F — no pretraining** | new model from the config | 100,000 | 1e-4 | **42** | **37.7** | **37.8** | **29.3** | **42.9** | **51.9** | 8.6 + 3.5 | **205119 / 205741** |
| **F — no pretraining** | new model from the config | 100,000 | 1e-4 | **43** | **40.0** | **39.1** | **31.3** | **41.6** | **49.9** | 8.9 + 2.4 | **205956 / 206225** |
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | **42** | **71.8** | **71.3** | **70.8** | **8.9** | **10.4** | 8.7 + 3.4 | **205120 / 205955** |
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | **43** | **72.9** | **70.7** | **71.9** | **7.7** | **9.3** | 8.7 + 3.3 | **206056 / 206339** |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | **42** | **73.0** | **71.7** | **71.3** | **7.7** | **9.9** | 8.8 + 3.2 | **205740 / 206055** |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | 43 | training, 722 / 781 steps | — | — | — | — | 8.0 of 12 | 206228 / read 206615 chained |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 42 | trained; read running | read running | read running | — | — | 2.4 + read | 206340 / read 206768 |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 43 | launched, starts when 206228 ends | — | — | — | — | 0 of 5 | 206769 |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 42 | training, 116 / 781 steps | — | — | — | — | 1.3 of 12 | 206616 |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 43 | not started | not started | not started | — | — | 0 of 20 | — |
| **Z500** the whole set | owner's choice of start | 453,023 | 1e-4 | 42, 43 | behind an owner checkpoint | — | — | — | — | 0 of 92 | — |

### Gate 1's first deciding difference — does text pretraining earn its cost? **CLOSED, both seeds: YES**

Bar: **≥ +2 pt with the 95 % interval above 0 on MRQA or HotpotQA at BOTH seeds**. Cleared on **both** sets at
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
the interval above zero) or pooled over the two seeds (3,000 questions: the per-seed estimates are +33.5 and
+31.7 pt on MRQA, +41.5 and +40.7 pt on HotpotQA, so any pooling of them lands far above the bar) — so the
owner's open question about the bar's shape does not touch this gate.

By question source, chunked MRQA (250 questions each, seed 42 / seed 43): the gain is largest exactly where the
passage is indispensable — RelationExtraction **+48.4 / +45.6 pt**, DuoRC **+45.6 / +44.0**, DROP
**+40.8 / +38.0**, RACE **+36.8 / +37.2** — and smallest where the decoder can answer from its own knowledge:
TextbookQA **+8.8 / +6.8**, BioASQ **+20.8 / +18.4**. On HotpotQA the multi-hop "bridge" questions gain
**+50.2 / +49.2 pt** and the "comparison" questions only **+7.3 / +6.9**.

In plain words: a compressed model given only the question finetune, with no pretraining at all, does not learn
to build usable slots. Pretraining is not a polish step here — it is the step that makes compression work.

### Gate 1's second deciding difference — does page pretraining earn its cost on text? (seed 42 only)

Same bar. Source: `expQ/textonly/gate1/gate1_s42_S2_pairings.txt`, n 1,500 paired per row. The two rungs differ
only in which pretrained checkpoint the identical finetune starts from (plus the two dtype overrides the law's
allow-list requires of any arm starting from `expQ/firstshot/D/model`).

| comparison (set, read) | S2 ↑ (%) | S1 ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|
| **S2 − S1, MRQA 256-token chunks (the deciding read)** | 71.7 | 71.3 | **+0.4** | [−1.3, +2.1] | .705 | 90 / 84 |
| **S2 − S1, HotpotQA at 10 paragraphs** | 71.3 | 70.8 | **+0.5** | [−1.3, +2.2] | .646 | 89 / 82 |
| S2 − S1, MRQA one chunk (reported) | 73.0 | 71.8 | +1.2 | [−0.5, +2.8] | .184 | 91 / 73 |

Both deciding differences sit inside the law's ±2 pt band, so at this seed the reading is **"no difference
registered at n 1,500"** — never "the two pretrainings are equal", because ±2 pt is inside HotpotQA's own
half-width. No question source moves either: the largest per-source difference on chunked MRQA is ±1.6 pt
(BioASQ +1.6, DROP −1.2, DuoRC +1.6, RACE +0.4, RelationExtraction +0.4, TextbookQA −0.4), and on HotpotQA
bridge +0.4 / comparison +0.7. **This is what the law predicted before the cells ran, and it is the first of
the campaign's two written predictions to come out right.**

Reported beside it, deciding nothing: S2 − F is **+33.9 pt** [+31.1, +36.7] on chunked MRQA and **+42.0 pt**
[+39.1, +44.9] on HotpotQA (p .000 both) — within 0.5 pt of S1 − F, as expected if the two pretrainings are
interchangeable here.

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

In plain words: the text-pretrained 100,000-row rung now holds the **best HotpotQA readings this project has
measured, at both seeds** (70.8 % and 71.9 % against 67.5 % and 67.6 % for the previous best, +3.3 and +4.3 pt
with both intervals above zero), and it sits level with the page-trained models on MRQA (every difference
inside the noise band). The caveat stays: `ft_Tfull` differs from these rungs in start weights, training set
and stage set at once, so this is a waypoint comparison, not a controlled one.

### The gap to the uncompressed decoder — measured question by question

Earlier wakes quoted this gap as a difference of two averages. It is now a paired test on the same 1,500
questions (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`), which is what the owner's 2-pt bar needs.

| rung | seed | set and read | uncompressed ↑ (%) | rung ↑ (%) | gap (pt) ↓, bar 2 | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|---|
| S1 text pretraining | 42 | MRQA, 256-token chunks | 80.7 | 71.3 | **9.3** | [+7.1, +11.7] | .000 | 225 / 85 |
| S1 text pretraining | 43 | MRQA, 256-token chunks | 80.7 | 70.7 | **9.9** | [+7.7, +12.3] | .000 | 240 / 91 |
| S1 text pretraining | 42 | MRQA, one chunk | 80.7 | 71.8 | **8.9** | [+6.7, +11.2] | .000 | 224 / 91 |
| S1 text pretraining | 43 | MRQA, one chunk | 80.7 | 72.9 | **7.7** | [+5.6, +10.1] | .000 | 210 / 94 |
| S1 text pretraining | 42 | HotpotQA, 10 paragraphs | 81.2 | 70.8 | **10.4** | [+8.1, +12.7] | .000 | 257 / 101 |
| S1 text pretraining | 43 | HotpotQA, 10 paragraphs | 81.2 | 71.9 | **9.3** | [+6.9, +11.7] | .000 | 253 / 114 |
| S2 page pretraining | 42 | MRQA, 256-token chunks | 80.7 | 71.7 | **8.9** | [+6.7, +11.2] | .000 | 227 / 93 |
| S2 page pretraining | 42 | MRQA, one chunk | 80.7 | 73.0 | **7.7** | [+5.6, +9.9] | .000 | 206 / 91 |
| S2 page pretraining | 42 | HotpotQA, 10 paragraphs | 81.2 | 71.3 | **9.9** | [+7.5, +12.3] | .000 | 253 / 104 |

In plain words: the best text-only rung this campaign has built still loses about one question in eleven to the
uncompressed decoder, and that loss is real at every reading and **at both seeds** — the confidence interval
never touches zero. The owner's good-enough bar (within 2 pt at 8 tokens per slot) is met by **no rung**, and the remaining
arms (28,000 rows, lower learning rate, the whole 453,023-row set) change the finetune size, not the gap's
source.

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
measured wrong-document floor of a compressed model is BioASQ 45.6 %, TextbookQA 59.2 %, job 204875). The
pattern is the same at both seeds, no source moving more than 3.2 pt. Arms S1 and S2 repair exactly those at
seed 42: DuoRC 55.2 % / 56.8 %, RACE 52.8 % / 53.2 %, RelationExtraction 86.4 % / 86.8 %.

---

## Table 3 — the fixed reference

| field | value |
|---|---|
| model directory | **not decided yet** — gate 3 picks the healthy rung with the highest MRQA + HotpotQA at both seeds. Leader on the seeds read so far: arm S1, which has both seeds (142.1 at seed 42, 142.6 at seed 43, on the deciding chunked MRQA plus HotpotQA); arm S2 leads at seed 42 (143.0) and its seed-43 read has not run. The rungs are separated by less than the instrument can resolve |
| launcher line | `expmon launch --exp textonly --stage <arm> --time <measured> scripts/textonly/ft_to.sbatch <arm> <seed>` |
| rows / lr / seeds | to be filled by gate 3 |
| both sets' judge accuracy, gap to uncompressed | to be filled by gate 3 |
| compression | 8 text tokens per slot, 53.3 slots per question |
| GPU-h | to be filled by gate 3 |
| read code (md5) | `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` (printed by every eval job, reference job 204778, re-confirmed by jobs 205741, 205955, 206055, 206225 and 206339) + `paired_judge b1b5135d` |
| git SHA | filled at gate 3 |

In plain words: there is no reference model yet. It will be whichever rung answers best on both sets at both
seeds, and from then on a new recipe is compared with **that read**, never with a number quoted from elsewhere.
If seed 43 confirms that the two pretrainings are interchangeable (its one remaining read starts by itself
around 11:25), the choice between them becomes a question of which checkpoint the page chain already owns, not
of which answers better.

---

Sources: `campaign_textonly/CAMPAIGN.md` (the law), `campaign_textonly/STATE.md` (live state),
`expQ/textonly/gate0/instrument.txt` and `expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (gate 0 output),
`expQ/textonly/gate1/gate1_s42_S1_pairings.txt` and `gate1_s43_S1_pairings.txt` (gate 1's first deciding
difference, both seeds), `expQ/textonly/gate1/gate1_s43_gap_to_uncompressed.txt`,
`expQ/textonly/gate1/gate1_s42_S2_pairings.txt` (gate 1's second deciding difference),
`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt` (the paired gap to the uncompressed decoder),
`expQ/textonly/gate1/armF_s42_pairings.txt` and `chunk_regime_paired.txt` (arm F's pairings and the read-regime
control), `docs/firstshot_results.md:142,148,228-231` (the adopted reads). Live page:
`expmon display --exp textonly`.
