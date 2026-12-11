# Campaign longread — answer cap 512, then a long-input finetune

Rewritten (never appended) whenever a gate decides. Last rewrite: 2026-12-11 10:10. Law: `campaign_longread/CAMPAIGN.md`.

**Where it stands (2026-12-11 10:10).** The yardstick at answer cap 512 is complete on all five sets (arm C). The
long-input finetune, seed 42, finished one epoch with healthy training numbers; its evaluation on the same five sets
started 09:32 and ends ≈ 16:00. Nothing about the long-input question itself is measured yet.

Regime of every number below: Qwen3-8B rubric judge accuracy in [0, 1] (↑ better), pt = .01, greedy, answer cap
512 tokens unless a column says 32, compression 8 tokens per `<MEM>` slot ≈ 120 slots per page, paired per question.

## 1. The yardstick at answer cap 512 (arm C) — done

| model | set | n | judge accuracy ↑ at cap 512 | same model, cap 32 ↑ | answers at the cap ↓ | uncompressed, same questions, cap 512 ↑ | compression: slots per question (8 tokens per slot) |
|---|---|---|---|---|---|---|---|
| control finetune s42 | house documents | 1,500 | .650 | .649 | 0 / 1,500 | .824 | 431 |
| control finetune s43 | house documents | 1,500 | .646 | .645 | 1 / 1,500 | .824 | 431 |
| control finetune s42 | house photos | 1,500 | .686 | .684 | 0 / 1,500 | .707 | 53 |
| control finetune s43 | house photos | 1,500 | .679 | .679 | 2 / 1,500 | .707 | 53 |
| control finetune s42 | house text | 1,500 | .718 | .717 | 0 / 1,500 | .807 | 53 |
| control finetune s43 | house text | 1,500 | .719 | .719 | 0 / 1,500 | .807 | 53 |
| control finetune s42 | 10 / 40 pages of one PDF | 1,407 each | .505 / .419 | not run | 1.1% / 2.9% | .672 / .659 | 1,201 / 4,803 |
| control finetune s43 | 10 / 40 pages of one PDF | 1,407 each | .514 / .444 | not run | 1.1% / 2.5% | .672 / .659 | 1,201 / 4,803 |
| uncompressed decoder | house documents / photos / text | 1,500 each | .824 / .707 / .807 | .809 / not comparable (ran at 451,584 px) / .807 | 1 / 2 / 0 of 1,500 | — | none |
| uncompressed decoder | 10 / 40 pages of one PDF | 1,407 each | .672 / .659 | — | 0.6% / 1.0% | — | none |

What it means:
- Raising the answer cap from 32 to 512 tokens moves the control finetunes by at most 0.2 pt. It raises the
  uncompressed decoder on house documents by +1.5 pt [+0.9, +2.2] (23 questions gained, 0 lost, exact McNemar
  p < .001), all on SlideVQA (+4.4 pt). So the 32-token cap hid little on the house sets.
- Going from 10 to 40 pages costs the control finetunes 8.6 pt (s42) and 7.0 pt (s43), and the uncompressed decoder
  1.4 pt. This gap is what the long-input finetune must shrink by ≥ 3 pt at both seeds.
- Compressed slots stay 17.4 / 17.8 pt behind the uncompressed decoder on house documents, and 21-24 pt behind it
  on 40 pages.
- The uncompressed 10-page file recorded in November reproduces exactly at cap 512 (1,407 / 1,407 identical
  answers), so the recorded uncompressed long-document files are the reference.

Sources: control cells 195853 / 195854, uncompressed 195855, health 195859 (house) and 195988 (long: every row judged,
0 unparseable, slot counts = the audit's 1,689,350 / 6,757,206); cap-32 files `expQ/rebuild/ft_P_s4{2,3}/eval/` and
`expQ/base_qwen35_4b/eval/` (recorded); re-run check 195857.

## 2. Is a long-input finetune feasible? (arm F) — yes

| check | bar | measured | job |
|---|---|---|---|
| compressed-slot count equal on both sides | every row | 3,000 / 3,000 long rows | 195788 |
| `<MEM>` slots per long row ↑ | median ≥ 1,000, max ≥ 4,000 | median 2,395, max 4,843 (10 / 20 / 40 pages: 1,198 / 2,396 / 4,791) | 195788 |
| decoder prompts over 6,144 tokens ↓ | 0 | 0 (longest 5,134) | 195788 |
| untouched rows equal to the control's input | 200 / 200 | 200 / 200 | 195788 |
| answer-page depth in a long row | 5-15% per tenth | 9.6-10.8% | 195788 |
| peak GPU memory, one A100 80 GB ↓ | no out-of-memory | 58.6 GiB | 195790 |
| projected wall, 437 steps = 1 epoch of 28,000 rows ↓ | ≤ 18 h | smoke 15.8 h; the full run took 16.1 h (133 s per step) | 195790, 195856 |

What it means: the decoder can be shown rows of up to ~4,800 slots (today's finetune: at most 488) on one GPU in
under a day, with the other 25,000 rows exactly as the control saw them.

## 3. The long-input gate (arm T)

| arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI, sign p) | house docs / photos / text vs control | uncompressed ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 42 | evaluating (ends ≈ 16:00) | | | −8.6 pt (.505 → .419) | | | .672 / .659 | PASS: 1 epoch = 28,000 rows, 0 NaN, last-10 loss .399 (control .392), config check 0 unexpected | |
| T | 43 | not started: launched only if seed 42's Δ_drop ≥ +1.2 pt | | | −7.0 pt (.514 → .444) | | | .672 / .659 | | |

Gate: Δ_drop ≥ +3 pt with the CI above 0 at both seeds, no guard set losing ≥ 1 pt with its CI wholly below 0.
Δ_drop = (arm p40 − arm p10) − (control p40 − control p10), paired per question, by
`scripts/longdoc/length_effect.py --strip_bucket` (the 10- and 40-page files tag question ids `__p10` / `__p40`).
Its known-positive control passed (arm U's +2.8 / +3.3 pt recovered exactly; self-pair 0; job 195792).
Training curve of seed 42 (held-out loss, 64 rows, lower is better): .383 / .345 / .355 / .340 / .354 at 0.23 / 0.46 /
0.69 / 0.92 / 1.0 epoch; the control's .365 / .360 at 0.23 / 0.46. Loss is not the gate metric.
