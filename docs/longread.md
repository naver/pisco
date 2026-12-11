# Campaign longread — answer cap 512, then a long-input finetune

Rewritten (never appended) whenever a gate decides. Last rewrite: 2026-12-11 15:40. Law: `campaign_longread/CAMPAIGN.md`.

**Where it stands (2026-12-11 15:40).** Seed 42 of the long-input finetune shrinks the 40-page loss: the drop from 10
to 40 pages is 3.7 pt instead of the control's 8.6 pt, so Δ_drop = +4.9 pt [+2.3, +7.5] (bar: +3 pt with the CI above
0, at both seeds). But on the short house documents it scores 2.0 pt below its control, with a CI just below 0
[−3.9, −0.1] (McNemar p .055): by the law's reading that guard fails at seed 42. Seed 43 trains now (≈ 16 h, then
≈ 6 h of evaluation); it decides both the gate and whether the documents loss is real. Two descriptive reads of
seed 42 run beside it (40-page house documents, long text).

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
  p < .001), 22 of the 23 on SlideVQA (+4.4 pt) and 1 on InfoVQA. So the 32-token cap hid little on the house
  sets. Saved output: `expQ/longread/length/C_base_docs_cap512_vs_cap32.txt`.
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

| arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI, sign test) | house documents / photos / text vs control, pt (95% CI) | uncompressed p10 / p40 ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 42 | .525 | .488 | −3.7 pt | −8.6 pt (.505 → .419) | **+4.9 pt [+2.3, +7.5]**, 190 better / 125 worse, p .0003 | **−2.0 [−3.9, −0.1]** (McNemar p .055) / −0.9 [−2.3, +0.6] / −1.5 [−3.1, +0.1] | .672 / .659 | PASS (training: 1 epoch = 28,000 rows, 0 NaN, last-10 loss .399 vs control .392, config check 0 unexpected; eval: every row judged, 0 unparseable, answers at the cap ≤ 1.5%, slot counts = audit) | drop bar met; documents guard fails at this seed; gate needs seed 43 |
| T | 43 | training (started 2026-12-11) | | | −7.0 pt (.514 → .444) | | | .672 / .659 | | |

What it means (seed 42 only, one seed is not a result yet):
- The long-input finetune helps most where it was aimed: +6.9 pt at 40 pages [+4.8, +9.1] (171 / 74 questions),
  +2.0 pt at 10 pages [−0.1, +4.1]. The uncompressed decoder still leads by 17 pt at 40 pages (.659 vs .488).
- The price is on short house documents: −2.0 pt, mostly InfoVQA (−3.6 [−7.2, 0.0]); MP-DocVQA −1.4, SlideVQA −1.0.
  Text −1.5 and photos −0.9 have CIs that include 0.
- Compression is the control's: 8 tokens per slot, ≈ 120 slots per page (1,201 / 4,803 slots per question at 10 / 40
  pages, 431 on house documents).

Gate: Δ_drop ≥ +3 pt with the CI above 0 at both seeds, no guard set losing ≥ 1 pt with its CI wholly below 0.
Δ_drop = (arm p40 − arm p10) − (control p40 − control p10), paired per question (n 1,407), by
`scripts/longdoc/length_effect.py --strip_bucket`; its known-positive control passed (arm U's +2.8 / +3.3 pt recovered
exactly; self-pair 0; job 195792). Guards by `scripts/paired_judge.py` (10,000 bootstrap resamples). The control's
house-documents file was re-read at today's code (.650, same as recorded). Outputs: `expQ/longread/length/T_s42_*`.
Jobs: training 195856, evaluation 196288.
Training curve of seed 42 (held-out loss, 64 rows, lower is better): .383 / .345 / .355 / .340 / .354 at 0.23 / 0.46 /
0.69 / 0.92 / 1.0 epoch; the control's .365 / .360 at 0.23 / 0.46. Loss is not the gate metric.

## 4. Descriptive rows (decide nothing) — running

Seed 42 and its control on (a) house documents padded to 40 pages with pages of other documents of the same source,
shuffled (built like the training long rows; tells "did not learn long rows" from "did not carry over to one PDF"),
and (b) the long text set `longdoc_text_1500` (4k-32k tokens; uncompressed beside it: recorded file 192266). Job 196322.
