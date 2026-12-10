# Campaign longread — answer cap 512, then a long-input finetune

Rewritten (never appended) whenever a gate decides. Last rewrite: 2026-12-10 19:10. Law: `campaign_longread/CAMPAIGN.md`.

**Where it stands (2026-12-11 02:40).** The yardstick at answer cap 512 is measured on the three house sets. On the
10- and 40-page sets, control s43 and control s42's 10-page set are done; control s42's 40-page set restarted after
two preemptions (ends ≈ 05:40); their health check follows. The long-input finetune, seed 42, is at 0.55 epoch
(ends ≈ 09:20); its evaluation is queued to start when it ends. Nothing about the long-input question is measured yet.

Regime of every number below: Qwen3-8B rubric judge accuracy in [0, 1] (↑ better), pt = .01, greedy, answer cap
512 tokens unless a column says 32, compression 8 tokens per `<MEM>` slot ≈ 120 slots per page, paired per question.

## 1. The yardstick at answer cap 512 (arm C)

| model | set | n | judge accuracy ↑ at cap 512 | same model, cap 32 ↑ | answers at the cap ↓ | uncompressed, same questions, cap 512 ↑ | compression: slots per question (8 tokens per slot) |
|---|---|---|---|---|---|---|---|
| control finetune s42 | house documents | 1,500 | .650 | .649 | 0 / 1,500 | .824 | 431 |
| control finetune s43 | house documents | 1,500 | .646 | .645 | 1 / 1,500 | .824 | 431 |
| control finetune s42 | house photos | 1,500 | .686 | .684 | 0 / 1,500 | .707 | 53 |
| control finetune s43 | house photos | 1,500 | .679 | .679 | 2 / 1,500 | .707 | 53 |
| control finetune s42 | house text | 1,500 | .718 | .717 | 0 / 1,500 | .807 | 53 |
| control finetune s43 | house text | 1,500 | .719 | .719 | 0 / 1,500 | .807 | 53 |
| uncompressed decoder | house documents / photos / text | 1,500 each | .824 / .707 / .807 | .809 / not comparable (ran at 451,584 px) / .807 | 1 / 2 / 0 of 1,500 | — | none |
| uncompressed decoder | 10 / 40 pages of one PDF | 1,407 each | .672 / .659 | — | health cell queued | — | none |
| both control finetunes | 10 / 40 pages of one PDF | 1,407 each | running | — | — | .672 / .659 | ≈ 1,200 / 4,800 |

What it means: raising the answer cap from 32 to 512 tokens moves the control finetunes by at most 0.2 pt and the
uncompressed decoder by +1.5 pt on house documents, so the 32-token cap was not what hid quality on the house sets.
Compressed slots stay 17.4 / 17.8 pt behind the uncompressed decoder on house documents. The uncompressed 10-page
file recorded in November reproduces exactly at cap 512 (1,407 / 1,407 identical answers), so the recorded
uncompressed long-document files are the reference for the gate.

Sources: house cells 195853 / 195854 / 195855, health 195859 (all rows judged, 0 unparseable); cap-32 files
`expQ/rebuild/ft_P_s4{2,3}/eval/` and `expQ/base_qwen35_4b/eval/` (recorded); re-run check 195857.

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
| projected wall, 437 steps = 1 epoch of 28,000 rows ↓ | ≤ 18 h | 15.8 h (130.5 s per step); the full run measures 144 s per step = 17.5 h | 195790, 195856 |

What it means: the decoder can be shown rows of up to ~4,800 slots (today's finetune: at most 488) on one GPU in
under a day, with the other 25,000 rows exactly as the control saw them. The 20-step smoke ran on the real row mix
(the trainer shuffles rows), not "40-page rows first"; the owner accepted that and released seed 42.

## 3. The long-input gate (arm T) — seed 42 training

| arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI, sign p) | house docs / photos / text vs control | uncompressed ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 42 | training: 2,300 of 28,000 rows (0.08 epoch) | | | running | | | .672 / .659 | loss .620 / .531 / .429 at 0.02 / 0.05 / 0.07 epoch (control .575 / .535 / .431) | |

Gate: Δ_drop ≥ +3 pt with the CI above 0 at both seeds, no guard set losing ≥ 1 pt. Δ_drop is computed by
`scripts/longdoc/length_effect.py --strip_bucket` (the 10- and 40-page files tag question ids `__p10` / `__p40`).
