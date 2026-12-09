# Campaign longread — answer cap 512, then a long-input finetune

Rewritten (never appended) whenever a gate decides. Last rewrite: 2026-12-10 05:58. Law: `campaign_longread/CAMPAIGN.md`.

**Where it stands.** Nothing about the science is measured yet. The training data and the launcher pass every
feasibility check; the full finetune and the yardstick evals both wait for the owner (`campaign_longread/BLOCKED.md`).

Regime of every number below: Qwen3-8B rubric judge accuracy in [0, 1] (↑ better), pt = .01, greedy, answer cap
512 tokens, compression 8 tokens per `<MEM>` slot ≈ 120 slots per page, paired per question.

## 1. The yardstick at answer cap 512 (arm C) — not measured yet

| model | set | n | judge accuracy ↑ at cap 512 | same, cap 32 ↑ | answers at the cap ↓ | uncompressed, same questions ↑ | compression |
|---|---|---|---|---|---|---|---|
| control finetune s42 | house documents | 1,500 | waits | .649 (job 194990) | waits | waits | 8 tok/slot, ~120 slots/page |
| control finetune s43 | house documents | 1,500 | waits | .645 | waits | waits | same |
| both controls | photos, text, 10 / 40 pages | 1,500 / 1,500 / 1,407 / 1,407 | waits | — | waits | waits | same |

Why it waits: the three evals died three times on GPU nodes rebooted 2026-12-09/10 (CUDA "Error 802", no code
fault); a 4th launch on healthy nodes needs the owner's yes.

## 2. Is a long-input finetune feasible? (arm F) — yes

| check | bar | measured | job |
|---|---|---|---|
| compressed-slot count equal on both sides | every row | 3,000 / 3,000 long rows | 195788 |
| `<MEM>` slots per long row ↑ | median ≥ 1,000, max ≥ 4,000 | median 2,395, max 4,843 (10 / 20 / 40 pages: 1,198 / 2,396 / 4,791) | 195788 |
| decoder prompts over 6,144 tokens ↓ | 0 | 0 (longest 5,134) | 195788 |
| untouched rows equal to the control's input | 200 / 200 | 200 / 200 | 195788 |
| answer-page depth in a long row | 5-15% per tenth | 9.6-10.8% | 195788 |
| peak GPU memory, one A100 80 GB ↓ | no out-of-memory | 58.6 GiB | 195790 |
| loss at steps 10 / 20 | finite | .555 / .522 (control .575 / .535) | 195790 |
| projected wall, 437 steps = 1 epoch of 28,000 rows ↓ | ≤ 18 h | 15.8 h (130.5 s per step) | 195790 |

What it means: the decoder can be shown rows of up to ~4,800 slots (today's finetune: at most 488) on one GPU in
under a day, with the other 25,000 rows exactly as the control saw them. The 20-step smoke ran on the real row mix
(the trainer shuffles rows), not "40-page rows first"; that reading goes to the owner.

## 3. The long-input gate (arm T) — not started

| arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI, sign p) | house docs / photos / text vs control | uncompressed ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 42 | waits for the owner | | | | | | | | |

Gate: Δ_drop ≥ +3 pt with the CI above 0 at both seeds, no guard set losing ≥ 1 pt. Δ_drop is computed by
`scripts/longdoc/length_effect.py --strip_bucket` (the 10- and 40-page files tag question ids `__p10` / `__p40`).
