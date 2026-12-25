# Text-only PISCO — the reference read (campaign `textonly`)

**What this is.** One fixed text-only waypoint: a compressed model trained on plain text only, read on two
public question sets with today's judge, so a new training-set recipe can be tested here before anyone spends
page GPU-hours on it. Owner's words (`campaign_textonly/QUESTION.md:4-5`): *"we need waypoint to compare. and
text-only maybe a easy one to have"*.

**The question.** On plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**Status 2026-12-26 (wake 9): both of gate 1's deciding comparisons are now measured at seed 42, and they say
opposite things. Text pretraining before the question finetune is worth +33.5 pt on MRQA and +41.5 pt on
HotpotQA (judge accuracy, 1,500 paired questions). Swapping that text pretraining for the page-image
pretraining the project already uses is worth +0.4 pt and +0.5 pt — nothing, at 1,500 questions. So *some*
pretraining is what makes compression work on plain text (the same finetune with none answers 37.8 % / 29.3 %
against 71.3 % / 70.8 % with it), and *which* pretraining it was does not matter once the question finetune has
run. Both readings are one seed; the law makes no claim until seed 43 replicates them. **Arm F's collapse
has now replicated at seed 43 on its own** (39.1 % / 31.3 % against seed 42's 37.8 % / 29.3 %, job 206225); the
paired difference at that seed waits on the arm S1 seed-43 read, running now. Every rung is still 8 to 10 pt short of the same decoder reading the text
uncompressed — now measured question by question, not as a difference of averages — so the owner's 2-pt
good-enough bar is met by nobody.** Spend 57.3 of 185 GPU-h on finished cells, about 27 more booked in
flight; 18 of 30 cells used. One question waits on the owner (the SHAPE of the pass bar, 0 GPU-h, in
`campaign_textonly/BLOCKED.md`); it holds up nothing that is running.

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
kept its finished first part). Arm S1 seed 43 ran 781 steps in 8 h 44 min = **40.1 s/step**.

**Health of the five trained rungs, reported because a score alone can hide a bug.** All five ran 781 / 781
optimiser steps = **99,936 rows seen = 1 epoch**, 0 NaN / 0 out-of-memory / 0 traceback, config check
**0 unexpected**, model written, and a training loss ending below its own first logged point (the law's
"collapse" case does not apply). Arm F seed 42 (job 205119): loss 1.418 → 1.207, final mean 1.27. Arm S1 seed 42
(job 205120): 0.774 → 0.577, final mean 0.625. Arm S2 seed 42 (job 205740): 0.760 → 0.571, final mean 0.617,
grad-norm 0.031–0.043 throughout. Arm F seed 43 (job 205956): 1.408 → 1.185, final mean 1.266, grad-norm
0.016–0.027 — the seed-42 twin's signature to within 0.004 of final loss. Arm S1 seed 43 (job 206056):
0.780 → 0.571, final mean 0.625 — its seed-42 twin ended at 0.577 / 0.625. A training loss is **not** a result
and decides nothing here.

**Health of the four reads so far (jobs 205741 arm F s42, 205955 arm S1 s42, 206055 arm S2 s42, 206225 arm F
s43).** Three parts each, three distinct files each, 1,500 / 1,500 rows judged on every part,
`judge_unparseable` **0** on every part, **0** `exceeds` in any log, mean answer length 202 / 205 / 188
characters (arm F s42), 181 / 182 / 171 (arm S1 s42), 178 / 179 / 171 (arm S2 s42) and 207 / 212 / 190
(arm F s43), **0 of 18,000** answers above 1,200 characters. Slots actually used per
question: **53.3** on the one-chunk MRQA read, 54.6 in 256-token chunks, 177.3 on HotpotQA at 10 paragraphs.
The eval-code md5s all four jobs printed are identical to the reference read's (job 204778), so their files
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
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | 43 | trained; read running | read running | read running | — | — | 8.7 + read | 206056 / read 206339 |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | **42** | **73.0** | **71.7** | **71.3** | **7.7** | **9.9** | 8.8 + 3.2 | **205740 / 206055** |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | 43 | training, 411 / 781 steps | — | — | — | — | 4.5 of 20 | 206228 / read 206615 |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 42 | training, 26 / 219 steps | — | — | — | — | 0.3 of 7 | 206340 |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 43 | not started | not started | not started | — | — | 0 of 7 | — |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 42 | launched, starts ≈ 08:35 | — | — | — | — | 0 of 20 | 206616 |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 43 | not started | not started | not started | — | — | 0 of 20 | — |
| **Z500** the whole set | owner's choice of start | 453,023 | 1e-4 | 42, 43 | behind an owner checkpoint | — | — | — | — | 0 of 92 | — |

### Gate 1's first deciding difference — does text pretraining earn its cost? (seed 42 only)

Bar: **≥ +2 pt with the 95 % interval above 0 on MRQA or HotpotQA at BOTH seeds**. Seed 43 is training; no claim
is settled yet. Source: `expQ/textonly/gate1/gate1_s42_S1_pairings.txt`, n 1,500 paired per row.

| comparison (set, read) | S1 ↑ (%) | F ↑ (%) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|
| **S1 − F, MRQA 256-token chunks (the deciding read)** | 71.3 | 37.8 | **+33.5** | [+30.7, +36.4] | .000 | 577 / 74 |
| **S1 − F, HotpotQA at 10 paragraphs** | 70.8 | 29.3 | **+41.5** | [+38.7, +44.4] | .000 | 687 / 64 |
| S1 − F, MRQA one chunk (reported) | 71.8 | 37.7 | +34.1 | [+31.3, +36.9] | .000 | 572 / 60 |

By question source, chunked MRQA (250 questions each): the gain is largest exactly where the passage is
indispensable — RelationExtraction **+48.4 pt**, DuoRC **+45.6**, DROP **+40.8**, RACE **+36.8** — and smallest
where the decoder can answer from its own knowledge: TextbookQA **+8.8**, BioASQ **+20.8**. On HotpotQA the
multi-hop "bridge" questions gain **+50.2 pt** and the "comparison" questions only **+7.3**.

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
| S1 − `ft_Tfull_s42` (previous best text model), HotpotQA | **+3.3** | [+0.9, +5.8] | .011 | 211 / 161 |
| **S2 − `ft_Tfull_s42`, HotpotQA** | **+3.8** | [+1.3, +6.4] | .004 | 222 / 165 |
| S1 − `ft_Tfull_s42`, MRQA 256-token chunks | −1.4 | [−3.7, +1.0] | .270 | 154 / 175 |
| S2 − `ft_Tfull_s42`, MRQA 256-token chunks | −1.0 | [−3.5, +1.4] | .450 | 164 / 179 |
| S1 − `ft_D_s42` (default page finetune), HotpotQA | **+13.0** | [+10.4, +15.7] | .000 | 326 / 131 |
| S1 − `ft_D_s42`, MRQA 256-token chunks | +1.3 | [−1.3, +3.8] | .356 | 200 / 181 |
| S2 − `ft_D_s42`, MRQA 256-token chunks | +1.7 | [−0.9, +4.1] | .221 | 205 / 180 |
| S1 − July text-only model, MRQA one chunk | **+14.1** | [+11.5, +16.5] | .000 | 304 / 92 |
| S1 − July text-only model, HotpotQA | **+6.3** | [+4.1, +8.4] | .000 | 189 / 94 |

In plain words: both 100,000-row rungs now hold the **best HotpotQA readings this project has measured**
(71.3 % and 70.8 % against 67.5 % for the previous best), and both sit level with the page-trained models on
MRQA (71.7 % and 71.3 % against 70.1 % and 72.7 %, every difference inside the noise band).

### The gap to the uncompressed decoder — measured question by question

Earlier wakes quoted this gap as a difference of two averages. It is now a paired test on the same 1,500
questions (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`), which is what the owner's 2-pt bar needs.

| rung (seed 42) | set and read | uncompressed ↑ (%) | rung ↑ (%) | gap (pt) ↓, bar 2 | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|---|---|---|
| S1 text pretraining | MRQA, 256-token chunks | 80.7 | 71.3 | **9.3** | [+7.1, +11.7] | .000 | 225 / 85 |
| S1 text pretraining | MRQA, one chunk | 80.7 | 71.8 | **8.9** | [+6.7, +11.2] | .000 | 224 / 91 |
| S1 text pretraining | HotpotQA, 10 paragraphs | 81.2 | 70.8 | **10.4** | [+8.1, +12.7] | .000 | 257 / 101 |
| S2 page pretraining | MRQA, 256-token chunks | 80.7 | 71.7 | **8.9** | [+6.7, +11.2] | .000 | 227 / 93 |
| S2 page pretraining | MRQA, one chunk | 80.7 | 73.0 | **7.7** | [+5.6, +9.9] | .000 | 206 / 91 |
| S2 page pretraining | HotpotQA, 10 paragraphs | 81.2 | 71.3 | **9.9** | [+7.5, +12.3] | .000 | 253 / 104 |

In plain words: the best text-only rung this campaign has built still loses about one question in eleven to the
uncompressed decoder, and that loss is real at every seed-42 reading — the confidence interval never touches
zero. The owner's good-enough bar (within 2 pt at 8 tokens per slot) is met by **no rung**, and the remaining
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
| model directory | **not decided yet** — gate 3 picks the healthy rung with the highest MRQA + HotpotQA at both seeds. Leader after seed 42: `expQ/textonly/ft_S2_s42/model` (71.7 + 71.3 = 143.0), with `ft_S1_s42/model` 0.9 pt behind (71.3 + 70.8 = 142.1) and the two separated by nothing the instrument can resolve |
| launcher line | `expmon launch --exp textonly --stage <arm> --time <measured> scripts/textonly/ft_to.sbatch <arm> <seed>` |
| rows / lr / seeds | to be filled by gate 3 |
| both sets' judge accuracy, gap to uncompressed | to be filled by gate 3 |
| compression | 8 text tokens per slot, 53.3 slots per question |
| GPU-h | to be filled by gate 3 |
| read code (md5) | `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` (printed by every eval job, reference job 204778, re-confirmed by jobs 205741, 205955 and 206055) + `paired_judge b1b5135d` |
| git SHA | filled at gate 3 |

In plain words: there is no reference model yet. It will be whichever rung answers best on both sets at both
seeds, and from then on a new recipe is compared with **that read**, never with a number quoted from elsewhere.
If seed 43 confirms that the two pretrainings are interchangeable, the choice between them becomes a question of
which checkpoint the page chain already owns, not of which answers better.

---

Sources: `campaign_textonly/CAMPAIGN.md` (the law), `campaign_textonly/STATE.md` (live state),
`expQ/textonly/gate0/instrument.txt` and `expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (gate 0 output),
`expQ/textonly/gate1/gate1_s42_S1_pairings.txt` (gate 1's first deciding difference),
`expQ/textonly/gate1/gate1_s42_S2_pairings.txt` (gate 1's second deciding difference),
`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt` (the paired gap to the uncompressed decoder),
`expQ/textonly/gate1/armF_s42_pairings.txt` and `chunk_regime_paired.txt` (arm F's pairings and the read-regime
control), `docs/firstshot_results.md:142,148,228-231` (the adopted reads). Live page:
`expmon display --exp textonly`.
