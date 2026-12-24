# The text-only reference — campaign textonly

**What this file is for.** PISCO compresses a document into a small number of slots ("`<MEM>` tokens") and the
decoder answers from those slots instead of the text. This campaign asks, on plain text only: **which training
steps does a compressed model actually need, and how many question rows must its finetune see?** The answer is
meant to become **one fixed text-only reference model** — recipe, scores and cost — that any new training-set
idea is tested against before anyone spends GPU-hours on page images.

Status: **wake 1, 2026-12-25.** Gate 0 (feasibility) is half read; nothing is trained yet. Tables 2 and 3 are
empty on purpose — they are filled when the gates decide.

Regime of every number below: judge accuracy in [0, 1] from the Qwen3-8B rubric judge, pt = 0.01, answer cap 512
tokens, n 1,500 questions per set, paired per question, 95% bootstrap interval + exact McNemar test. Compression
is held at **8 tokens per slot, 53.3 slots per question** throughout.

---

## Table 1 — gate 0, feasibility (does this campaign's instrument work at all?)

| check | what it measures | n (paired questions) | number measured | bar | verdict |
|---|---|---|---|---|---|
| 0(a)-1 known positive, seed 42 | difference in judge accuracy (pt) between two recorded models on HotpotQA — extra-text-rows finetune minus default finetune | 1,500 | **+9.7 pt** [+7.6, +11.7], McNemar p .000, 204 won / 59 lost | re-derive the recorded +9.7 pt within ±0.1 pt | **PASS** (difference 0.0 pt) |
| 0(a)-2 known positive, seed 43 | same difference at the second seed | 1,500 | **+9.1 pt** [+6.9, +11.2], p .000, 202 / 65 | re-derive the recorded +9.1 pt within ±0.1 pt | **PASS** (difference 0.0 pt) |
| 0(a)-3 null control | one file paired against itself (must show nothing) | 1,500 | **+0.000 pt** [+0.000, +0.000], 0 discordant | exactly 0.0 | **PASS** |
| 0(a)-4 blocking positive, MRQA | uncompressed decoder minus the compressed default finetune | 1,500 | **+9.5 pt** [+7.1, +11.7], p .000, 234 / 92 | ≥ +5 pt | **PASS** |
| 0(a)-5 blocking positive, HotpotQA | uncompressed decoder minus the compressed default finetune | 1,500 | **+23.4 pt** [+20.8, +26.1], p .000, 426 / 75 | ≥ +10 pt | **PASS** |
| 0(b) train/test overlap, MRQA | share of the 1,500 test questions that also appear in the published finetune set (worst of 28,000 / 100,000 / all 453,023 rows) | 1,500 | **2 questions = 0.13 %** | ≤ 1 % → state as a limit; > 10 % → stop the campaign | **PASS** (stated as a limit) |
| 0(b) train/test overlap, HotpotQA | same | 1,500 | **0 questions = 0.00 %** | as above | **PASS** |
| 0(b) train/test overlap, long-text repeat set | same, on `longdoc_text_1500` | 2,246 | **0 questions = 0.00 %** | as above | **PASS** — the set is usable as the repeat set |
| 0(c) is the no-pretraining path alive? | a 20-step model built from the config with no start checkpoint: finite loss, 0 NaN, model saved, architecture identical to the other rungs, ≥ 90 % non-empty answers on 50 rows | — | **running** (job 204967) | fail drops arm F only | pending |
| 0(d) does the deciding MRQA read see a known training difference? | the same known positive as 0(a)-1, but read in 256-token chunks (the regime every arm trains in) | 1,500 | **running** (job 204966) | 95 % interval above 0 | pending |

**In plain words.** The measuring instrument works: it reproduces two known training differences to the decimal,
it reports exactly nothing when there is nothing to report, and it still sees the large gap between the
uncompressed decoder and a compressed model. The published question set this campaign trains on is effectively
disjoint from both test sets (at worst 2 questions in 1,500), so scores here are not inflated by memorised
questions — that overlap is recorded as a limit, and no row was rewritten. Two feasibility cells are still on
the machines.

Evidence: `expQ/textonly/gate0/instrument.txt` (gate 0(a), CPU, 0 GPU-h); job 204838 and
`expQ/textonly/gate0/smoke_overlap.json` (gate 0(b), CPU, 0 GPU-h); git b793a96.

---

## Table 2 — the ladder and the finetune sizes

Empty: no cell has trained yet. It will carry one row per rung × seed × question set, with judge accuracy,
the paired difference to its control (pt, 95 % CI, McNemar p, won / lost), the seed floor, the uncompressed
decoder on the same questions, the **gap to uncompressed** against the owner's 2-pt good-enough bar, the
compression column (8 tokens per slot, 53.3 slots per question), mean answer length, share of answers at the
cap, GPU-hours and the health verdict.

Fixed points it will be read against, all already on disk:

| reference model | what it is | MRQA judge accuracy ↑ | HotpotQA (10 paragraphs) judge accuracy ↑ |
|---|---|---|---|
| uncompressed decoder (no compression) | the ceiling, same questions | **.8067** | **.8120** |
| extra-text-rows finetune, seeds 42 / 43 | best compressed model on record | **.735 / .725** | **.675 / .676** |
| default finetune, seeds 42 / 43 | today's standard compressed model | **.7120 / .7147** | **.5780 / .5847** |
| swapped-document floor, uncompressed | each question given another question's documents | **.075** | **.045** |
| swapped-document floor, compressed | same, default finetune | **.257** | **.240** |

The floor rows matter: a compressed model answers about a quarter of these questions from the decoder's own
memory, with no usable document at all. Any gain must be read against that, not against zero.

---

## Table 3 — the fixed reference (the deliverable)

Empty: written when gates 1 and 2 have closed. It will name one model directory, its committed launcher line,
rows seen, learning rate, both seeds, both sets' judge accuracy, the paired difference to the uncompressed
decoder and the gap to it, 8 tokens per slot / 53.3 slots per question, mean answer length, GPU-hours, the seven
eval-code md5s and the git SHA. A later recipe is then compared with it on that read — never with a number
quoted from somewhere else.
