# Text-only PISCO — the reference read (campaign `textonly`)

**What this is.** One fixed text-only waypoint: a compressed model trained on plain text only, read on two
public question sets with today's judge, so a new training-set recipe can be tested here before anyone spends
page GPU-hours on it. Owner's words (`campaign_textonly/QUESTION.md:4-5`): *"we need waypoint to compare. and
text-only maybe a easy one to have"*.

**The question.** On plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**Status 2026-12-25 (wake 4): the first rung of the ladder is trained and healthy — arm F (no pretraining),
781 / 781 steps = 1 epoch over 99,936 question rows, 8.64 GPU-h. Its two-set judge read is running now; arm S1
(text pretraining) is at 624 of 781 steps and arm S2 (page pretraining) started this wake. The first scores of
this campaign's own rungs land in about 4 hours (arm F) and 12 hours (arms S1 and S2); tables 2 and 3 below
still hold none of them.** Spend 9.7 of 185 GPU-h on finished cells, about 20 more in flight; 8 of 30 cells used.

Terms used once: *slot* = one `<MEM>` token, the compressed stand-in for 8 text tokens; *judge accuracy* = share of
questions a Qwen3-8B rubric judge marks answered; *paired* = the same 1,500 questions for both models, difference
with a bootstrap 95% confidence interval and an exact McNemar test; *pt* = percentage point.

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
| 0(c) build, arm F | a model built from the config with no pretraining: steps run, loss, saved files, config identity | 20 steps = 2,560 rows | 20/20 steps, mean training loss **1.446**, 0 NaN / 0 OOM / 0 traceback, model saved, config check 14 differences / **0 unexpected**, all **11** architecture keys identical to the text-pretrained start | finite loss, model saved, identity check passes | **PASS** (build half) |
| 0(c) answers, arm F | share of the 50 sampled MRQA rows the smoke model answers non-empty (%) | 50 rows | **100.0 %** (50 / 50), 50 / 50 judged, 0 unparseable, answers 39–558 characters | ≥ 90 % | **PASS** (answer half) |
| 0(d) deciding read, MRQA | the same known positive re-derived on the **256-token-chunk** read that decides MRQA (pt) | 1,500 pairs | **+2.7 pt** [+0.9, +4.5], McNemar p .005, 116 won / 76 lost | 95 % interval above 0 | **REGISTERS** — gates 1 and 2 read MRQA as written |

In plain words: the measuring instrument reproduces every difference it is supposed to reproduce, gives exactly
zero when it compares a file with itself, the published training set does not contain the test questions, a
model with no pretraining does train, and the read that will decide the MRQA column can see a training difference
of the size this campaign is looking for.

Evidence: `expQ/textonly/gate0/instrument.txt` (0(a), CPU, 0 GPU-h); job 204838 with
`expQ/textonly/cpu_204838.out` and `expQ/textonly/gate0/smoke_overlap.json` (0(b), CPU, 0 GPU-h);
`expQ/textonly/ft_to_204967.out` and `expQ/textonly/gate0/gate0c_answer_half.txt` (0(c), job 205058);
`expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (0(d)).
Arm S1's own 20-step smoke (job 205059) also passed: 20/20 steps, mean training loss 1.364, config check
0 unexpected, model saved, 39.8 s/step — the text-pretrained start loads and trains.

Measured speed, for sizing later runs: **40.1 seconds per optimiser step** at effective batch 128 on one A100
(job 204967), so one 100,000-row finetune = 781 steps = **8.7 GPU-h**. Confirmed on the first full cell: arm F ran
781 steps in **8 h 38 min** = 39.7 s/step, inside the estimate.

**Health of the first full rung (arm F seed 42, job 205119), reported because a score alone can hide a bug:**
781 / 781 optimiser steps = **99,936 rows seen = 1 epoch**, 0 NaN / 0 out-of-memory / 0 traceback, config check
**13 differences, 0 unexpected**, model written. Training loss falls from **1.418** at the first logged point to
**1.207** at the last (final mean 1.27), so the random connector did learn — the law's "collapse" case (a loss
that never falls below its own first point) does not apply. A training loss is **not** a result here and no
number of arm F is quoted before its judge read.

---

## Table 2 — the ladder and the finetune sizes

One rung of this campaign is trained (arm F, no pretraining) and none is read yet. The rows below are the
**reads already on disk** that every new rung is paired against. Compression is the same everywhere: **8 text tokens per slot, 53.3 slots per question**.
Uncompressed decoder on the same questions: **MRQA .8067**, **HotpotQA .8120**. The owner's good-enough bar is a
gap of **≤ 2 pt** to that decoder.

| model (what it is) | start | rows of question finetune | lr | seed | MRQA judge accuracy ↑ (%, full system, one chunk) | MRQA ↑ (%, 256-token chunks — the deciding read) | HotpotQA judge accuracy ↑ (%, 10 paragraphs) | MRQA gap to uncompressed ↓ (pt, its best read) | GPU-h | job |
|---|---|---|---|---|---|---|---|---|---|---|
| uncompressed decoder (no compression) | — | — | — | — | **80.7** | — | **81.2** | 0.0 | — | `expQ/base_qwen35_4b` |
| page stage 2, no question finetune | page pretraining | 0 | — | — | 68.0 | — | — | 12.7 | — | `expQ/qgen/D_s2` |
| text pretraining, no question finetune | 5M text chunks | 0 | — | — | 67.4 | — | — | 13.3 | — | 204696 + 204822 |
| July text-only model (old slot layout) | 5M text chunks | 100,000 | 1e-4 | 42 | 57.7 | **66.5** | 64.5 | 14.2 | — | 204778 / 204871 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 42 | 71.2 | **70.1** | 57.8 | 9.5 | — | adopted / 204868 |
| default page finetune `ft_D` (firstshot arm A) | page pretraining | 28,000 | 2e-5 | 43 | 71.5 | — | 58.5 | 9.2 | — | adopted |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 42 | 73.5 | **72.7** | 67.5 | 7.2 | 0.4 | adopted / **204966** |
| extra-text-rows finetune `ft_Tfull` | page pretraining | 32,000 | 2e-5 | 43 | 72.5 | — | 67.6 | 8.2 | — | adopted |
| **F** no pretraining | new model from the config | 100,000 | 1e-4 | 42 | **trained, read running** | **read running** | **read running** | — | 8.9 of 20 | 205119 / read 205741 |
| **S1** text pretraining | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | 42 | **training, 624 / 781 steps** | — | — | — | 7.3 of 20 | 205120 |
| **S2** page pretraining | `firstshot/D` | 100,000 | 1e-4 | 42 | **training, started 12:46** | — | — | — | 0.1 of 20 | 205740 |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 42, 43 | not started | not started | not started | — | 0 of 7 | — |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 42, 43 | not started | not started | not started | — | 0 of 20 | — |
| **Z500** the whole set | owner's choice of start | 453,023 | 1e-4 | 42, 43 | behind an owner checkpoint | — | — | — | 0 of 92 | — |

`ft_Tfull` differs from `ft_D` in **two** declared ways, not one (`docs/firstshot_results.md:238-242`): 4,000
text-question rows added (28,000 → 32,000) **and** the training text-chunk limit raised from 256 to 1,024 tokens.
Nothing says which of the two bought its gain; here it serves only as the known positive gate 0 needs.

**Floor of each set** (the same questions given another question's documents, so the slots cannot hold the
answer): uncompressed decoder MRQA **7.5 %** / HotpotQA **4.5 %** (job 204874); the compressed default finetune
MRQA **25.7 %** / HotpotQA **24.0 %** (job 204875) — a compressed model answers a quarter of the questions from
the decoder's own memory, which is where any score must be read from, not from 0.

The HotpotQA gap is wider than the MRQA column shows: `ft_Tfull` 67.5 / 67.6 % against 81.2 % = **13.7 / 13.6 pt**.

In plain words: today the best text-only compressed reading is **72.7 %** of MRQA questions and **67.6 %** of
HotpotQA questions answered, against **80.7 %** and **81.2 %** for the same decoder reading the text uncompressed
— a gap of 7 to 14 pt, far outside the 2-pt bar. Whether more pretraining or a larger question finetune closes it
is exactly what the rungs above will say.

---

## Table 3 — the fixed reference

| field | value |
|---|---|
| model directory | **not decided yet** — gate 3 picks the healthy rung with the highest MRQA + HotpotQA at both seeds |
| launcher line | `expmon launch --exp textonly --stage <arm> --time <measured> scripts/textonly/ft_to.sbatch <arm> <seed>` |
| rows / lr / seeds | to be filled by gate 3 |
| both sets' judge accuracy, gap to uncompressed | to be filled by gate 3 |
| compression | 8 text tokens per slot, 53.3 slots per question |
| GPU-h | to be filled by gate 3 |
| read code (md5) | `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` (the six printed by every eval job, reference job 204778) + `paired_judge b1b5135d` (CPU tool, recorded in each pairing file) |
| git SHA | filled at gate 3 |

In plain words: there is no reference model yet. It will be whichever rung answers best on both sets at both
seeds, and from then on a new recipe is compared with **that read**, never with a number quoted from elsewhere.

---

Sources: `campaign_textonly/CAMPAIGN.md` (the law), `campaign_textonly/STATE.md` (live state),
`expQ/textonly/gate0/instrument.txt` and `expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (gate 0 output),
`docs/firstshot_results.md:142,148,228-231` (the adopted reads). Live page: `expmon display --exp textonly`.
