# Text-only PISCO — the reference read (campaign `textonly`)

**What this is.** One fixed text-only waypoint: a compressed model trained on plain text only, read on two
public question sets with today's judge, so a new training-set recipe can be tested here before anyone spends
page GPU-hours on it. Owner's words (`campaign_textonly/QUESTION.md:4-5`): *"we need waypoint to compare. and
text-only maybe a easy one to have"*.

**The question.** On plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

**Status 2026-12-25 (wake 5): the campaign has its first scores, and they are startling. The rung with NO
pretraining — the paper's finetune alone, a full epoch over 99,936 question rows — answers 37.8 % of MRQA
questions and 29.3 % of HotpotQA questions. That is 42.9 pt and 51.9 pt below the same decoder reading the text
uncompressed, and only 12.1 pt / 5.3 pt above the recorded floor (the score a compressed model gets when its
slots hold the WRONG documents). Pretraining is not a refinement on this path; without it the slots carry little.
This is one seed and one arm: the comparison that decides it (text pretraining − no pretraining) needs arm S1's
read, which is running now, and both seeds.** Spend 21.8 of 185 GPU-h on finished cells, about 21 more in
flight; 10 of 30 cells used. Nothing needs the owner.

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

Measured speed, for sizing later runs: **40.1 seconds per optimiser step** at effective batch 128 on one A100
(smoke 204967), confirmed on two full cells — arm F 781 steps in 8 h 38 min = **39.7 s/step**, arm S1 in
8 h 40 min = **40.0 s/step**. One 100,000-row finetune = 781 steps = **8.6 to 8.7 GPU-h**. A full three-part
judge read (both sets, three parts in one job) measured **3 h 27 min = 3.45 GPU-h** (job 205741).

**Health of the two trained rungs, reported because a score alone can hide a bug.** Both ran 781 / 781 optimiser
steps = **99,936 rows seen = 1 epoch**, 0 NaN / 0 out-of-memory / 0 traceback, config check **0 unexpected**,
model written, and a training loss ending below its own first logged point (the law's "collapse" case does not
apply). Arm F (job 205119): loss 1.418 → 1.207, final mean 1.27. Arm S1 (job 205120): loss 0.774 → 0.577, final
mean 0.625, grad-norm 0.036–0.054 throughout. A training loss is **not** a result and decides nothing here.

**Health of the first read (arm F seed 42, job 205741).** Three parts, three distinct files, 1,500 / 1,500 rows
judged on each, `judge_unparseable` **0** on each, **0** `exceeds` in the log, mean answer length 202 / 205 / 188
characters, **0 of 4,500** answers above 1,200 characters. The six eval-code md5s it printed are identical to the
reference read's (job 204778), so its files pair with every adopted read.

---

## Table 2 — the ladder and the finetune sizes

Compression is the same in every row: **8 text tokens per slot, 53.3 slots per question**.
Uncompressed decoder on the same questions: **MRQA 80.7 %**, **HotpotQA 81.2 %**. The owner's good-enough bar is
a gap of **≤ 2 pt** to that decoder. Rows above the rule are reads already on disk that every new rung is paired
against; rows below it are this campaign's own rungs.

| model (what it is) | start | rows of question finetune | lr | seed | MRQA judge accuracy ↑ (%, full system, one chunk) | MRQA ↑ (%, 256-token chunks — the deciding read) | HotpotQA judge accuracy ↑ (%, 10 paragraphs) | MRQA gap to uncompressed ↓ (pt, its best read) | HotpotQA gap ↓ (pt) | GPU-h | job |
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
| **F — no pretraining** | new model from the config | 100,000 | 1e-4 | 43 | training, started 16:49 | — | — | — | — | 0.0 of 20 | 205956 |
| **S1 — text pretraining** | `archq3/pt_text_5M_spread` | 100,000 | 1e-4 | 42 | **trained; read running** | **read running** | **read running** | — | — | 8.7 + 3.5 | 205120 / read 205955 |
| **S2 — page pretraining** | `firstshot/D` | 100,000 | 1e-4 | 42 | training, 4 h in of ≈ 8.7 | — | — | — | — | 4.0 of 20 | 205740 |
| **Z28** smaller finetune | `firstshot/D` | 28,000 | 1e-4 | 42, 43 | not started | not started | not started | — | — | 0 of 7 | — |
| **L** lower learning rate | `firstshot/D` | 100,000 | 2e-5 | 42, 43 | not started | not started | not started | — | — | 0 of 20 | — |
| **Z500** the whole set | owner's choice of start | 453,023 | 1e-4 | 42, 43 | behind an owner checkpoint | — | — | — | — | 0 of 92 | — |

**Arm F's three paired differences** (`expQ/textonly/gate1/armF_s42_pairings.txt`, n 1,500 each; these are
*reported*, they decide no gate — gate 1 is decided by S1 − F and S2 − S1 at both seeds):

| comparison (set, read) | difference (pt) | 95 % CI | McNemar p | won / lost |
|---|---|---|---|---|
| arm F − `ft_D_s42`, MRQA 256-token chunks | **−32.3** | [−35.0, −29.6] | .000 | 61 / 545 |
| arm F − July text-only model, MRQA one chunk | **−20.0** | [−22.7, −17.1] | .000 | 103 / 403 |
| arm F − July text-only model, HotpotQA 10 paragraphs | **−35.2** | [−38.2, −32.3] | .000 | 80 / 608 |

**New measurement — the chunk-length mismatch is not what holds arm F down.** Arm F reads the **same both
ways**: 37.7 % as one chunk of up to 4,096 tokens, 37.8 % in the 256-token chunks it trained on (+0.1 pt). The
July text-only model loses 8.8 pt on the one-chunk read (57.7 vs 66.5) and today's default page finetune is also
flat (71.2 / 70.1). So arm F's low score is not a read artefact.

**Where arm F fails, by question source** (chunked MRQA, 250 questions each): DuoRC **9.6 %** and RACE
**16.0 %** — the two sources that need the passage — against TextbookQA **71.2 %** and BioASQ **66.0 %**, where
the decoder can answer from its own knowledge. The pattern says the same thing as the floor: with no
pretraining, the slots are carrying little of the passage after one epoch.

In plain words: the best text-only compressed reading on record is still **72.7 %** of MRQA questions and
**67.6 %** of HotpotQA questions, against **80.7 %** and **81.2 %** uncompressed — a gap of 7 to 14 pt, far
outside the 2-pt bar. This campaign's first own rung, the paper's finetune with no pretraining at all, lands far
under that at **37.8 %** and **29.3 %**. Whether pretraining is what buys the difference is the next read.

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
| read code (md5) | `eval_seq a0a2a212`, `eval_mnt 900ddc3e`, `eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007` (the six printed by every eval job, reference job 204778, re-confirmed by job 205741) + `paired_judge b1b5135d` (CPU tool, recorded in each pairing file) |
| git SHA | filled at gate 3 |

In plain words: there is no reference model yet. It will be whichever rung answers best on both sets at both
seeds, and from then on a new recipe is compared with **that read**, never with a number quoted from elsewhere.

---

Sources: `campaign_textonly/CAMPAIGN.md` (the law), `campaign_textonly/STATE.md` (live state),
`expQ/textonly/gate0/instrument.txt` and `expQ/textonly/gate0/gate0d_chunked_mrqa.txt` (gate 0 output),
`expQ/textonly/gate1/armF_s42_pairings.txt` (arm F's pairings),
`docs/firstshot_results.md:142,148,228-231` (the adopted reads). Live page: `expmon display --exp textonly`.
