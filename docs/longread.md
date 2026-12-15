# Campaign longread — answer cap 512, then a long-input finetune

Rewritten (never appended) whenever a gate decides. Last rewrite: 2026-12-15 19:40 (final, campaign closed). Law: `campaign_longread/CAMPAIGN.md`.

**Final verdict (2026-12-15, owner option A of 2026-12-14): not passed, a trade-off.** The long-input finetune does
what it was built for, at both seeds: going from 10 to 40 pages costs it 3.7 pt instead of its control's 8.6 / 7.9 pt,
so Δ_drop = **+4.9 pt [+2.3, +7.5]** (seed 42) and **+4.2 pt [+1.6, +6.7]** (seed 43); bar +3 pt with the CI above 0
at both seeds: met. The same holds on mixed documents (text and image pages, a set nobody tuned on): **+5.1 pt
[+2.5, +7.8]** at seed 42. The price: on the short house documents (4 pages) it scores **2.0 / 1.9 pt below** its
control at both seeds; at seed 42 that CI lies wholly below 0 [−3.9, −0.1], so by the law's guard rule the arm
**does not pass**. Photos and text hold. Nothing is switched on. Both models stay on disk as a long-document option
(section 5).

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

## 3. The long-input gate (arm T) — read at both seeds

| arm | seed | p10 ↑ | p40 ↑ | p40 − p10 ↑ | control's p40 − p10 ↑ | Δ_drop (95% CI, sign test) | house documents / photos / text vs control, pt (95% CI) | uncompressed p10 / p40 ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 42 | .525 | .488 | −3.7 pt | −8.6 pt (.505 → .419) | **+4.9 pt [+2.3, +7.5]**, 190 better / 125 worse, p .0003 | **−2.0 [−3.9, −0.1]** (McNemar p .055) / −0.9 [−2.3, +0.6] / −1.5 [−3.1, +0.1] | .672 / .659 | PASS (training 1 epoch = 28,000 rows, 0 NaN, last-10 loss .399 vs control .392, config check 0 unexpected; eval every row judged, 0 unparseable, answers at the cap ≤ 1.5%, slot counts = audit) | drop bar met; documents guard FAILS → arm not passed (owner: a trade-off, kept as an option) |
| T | 43 | .521 | .484 | −3.7 pt | −7.9 pt (.523 → .444, control re-read) | **+4.2 pt [+1.6, +6.7]**, 172 better / 119 worse, p .002 | −1.9 [−4.1, +0.3] (McNemar p .098) / −0.5 [−2.1, +1.1] / −0.2 [−1.6, +1.2] | .672 / .659 | PASS (training 1 epoch = 28,000 rows, 0 NaN, last-10 loss .405 vs control .400, config check 0 unexpected; eval every row judged, 0 unparseable, answers at the cap ≤ 2.4%, slot counts = audit) | drop bar met; guards held (documents just) |

What it means:
- The gain sits where it was aimed: at 40 pages the finetune scores +6.9 pt [+4.8, +9.1] (seed 42) and +4.0 pt
  [+1.9, +6.0] (seed 43) above its control; at 10 pages +2.0 / −0.2 pt (CIs include 0). The uncompressed decoder still
  leads by 17 pt at 40 pages (.659 vs .488 / .484).
- The price is a small loss on short house documents at both seeds (−2.0 / −1.9 pt). It is spread over many
  questions (129 / 147 lost, 32 lost at both seeds where 13 would be expected by chance), not on one source (seed 42:
  InfoVQA −3.6; seed 43: SlideVQA −4.2 [−7.2, −1.2]). Answers are not longer or shorter (median 1 word, mean 2.4-2.6
  words on both sides).
- Compression is the control's: 8 tokens per slot, ≈ 120 slots per page (1,201 / 4,803 slots per question at 10 / 40
  pages, 431 on house documents).
- Sensitivity, decides nothing: seed 43 is paired with a control re-read at today's code (law: same md5s on both
  sides). Paired instead with the control's recorded November-code files, Δ_drop is +3.3 [+0.7, +5.9] (p .014): the
  re-read moved the control's 10-page score by +0.9 pt [−0.3, +2.2] (1,060 / 1,407 identical answers; its 40-page
  and house-documents files are identical). The cause (GPU node vs code) is not isolated.

Gate: Δ_drop ≥ +3 pt with the CI above 0 at both seeds, no guard set losing ≥ 1 pt with its CI wholly below 0.
Δ_drop = (arm p40 − arm p10) − (control p40 − control p10), paired per question (n 1,407), by
`scripts/longdoc/length_effect.py --strip_bucket`; its known-positive control passed (arm U's +2.8 / +3.3 pt recovered
exactly; self-pair 0; job 195792). Guards by `scripts/paired_judge.py` (10,000 bootstrap resamples) against the
control re-read at the same code (`ctl_P_s4{2,3}_m2`). Outputs: `expQ/longread/length/T_s4{2,3}_*`.
Jobs: training 195856 / 196320, evaluation 196288 / 196321, control re-read 196490.
Held-out training loss (64 rows, lower is better) at 0.23 / 0.46 / 0.69 / 0.92 / 1.0 epoch: seed 42 .383 / .345 /
.355 / .340 / .354; seed 43 .373 / .351 / .326 / .321 / .320. Loss is not the gate metric.
Models: `expQ/longread/T_docpages_v1_s42/model`, `expQ/longread/T_docpages_v1_s43/model`.

## 4. Descriptive rows (decide nothing) — seed 42 against its control

| set | n | long-input finetune ↑ | control ↑ | difference, pt (95% CI, McNemar) | uncompressed ↑ | slots per question |
|---|---|---|---|---|---|---|
| house documents, 4 pages (the guard, for reference) | 1,500 | .630 | .650 | −2.0 [−3.9, −0.1] | .824 | 431 |
| house documents padded to 40 pages (36 pages of other documents, shuffled) | 1,500 | .604 | .601 | +0.3 [−1.7, +2.3], 120 / 116 | not run | 4,306 |
| long text, 4k-32k tokens (`longdoc_text_1500`) | 2,246 | .401 | .415 | −1.4 [−2.8, +0.0], p .068 | .594 | 1,731 |
| long text, 4k tokens | 637 | .399 | .432 | −3.3 [−5.8, −0.8] | .612 | |
| long text, 8k tokens | 610 | .402 | .433 | −3.1 [−5.7, −0.5] | .615 | |
| long text, 16k tokens | 588 | .401 | .422 | −2.0 [−4.9, +0.9] | .587 | |
| long text, 32k tokens | 411 | .401 | .350 | **+5.1 [+1.2, +9.0]**, p .013 | .547 | |
| mixed documents, 10 pages (each page text or image) | 1,407 | .455 | .473 | −1.8 [−3.8, +0.1], 90 / 116, p .081 | .654 | 1,000 |
| mixed documents, 40 pages | 1,407 | .434 | .402 | **+3.3 [+1.3, +5.3]**, 125 / 79, p .002 | .631 | 4,005 |
| mixed documents, Δ_drop (40 − 10 pages, finetune minus control) | 1,407 pairs | −2.1 pt | −7.2 pt | **+5.1 [+2.5, +7.8]**, sign 176 / 114, p .0003 | −2.3 pt | |

What it means: on padded house documents the finetune loses 2.6 pt from 4 to 40 pages where the control loses
4.9 pt, so its 4-page loss is gone at 40 pages: consistent with "learned long rows", but no lead there either. On long
text the same pattern: flat at .40 at every length, better than the control only at 32k tokens, worse at 4k-8k. On
mixed documents (a set nobody tuned on, read once at the owner's request) the length gain repeats at the same size as
on PDF pages (+5.1 vs +4.9 pt), with the same shape: ahead at 40 pages, a little behind at 10. The finetune trades
short-input accuracy for long-input robustness, on text, image and mixed documents alike. The uncompressed decoder
still leads by about 20 pt at 40 mixed pages (.631 vs .434).
Jobs: 196322 (padded documents, long text), 198495 (mixed documents: COMPLETED after 7 preemptions, every row judged,
0 unparseable, answers at the cap ≤ 2.8%, slot counts = the audit's 1,406,369 / 5,635,667); uncompressed = recorded
files at cap 512 in `expQ/base_qwen35_4b/eval/` (192266 text, 192289 / 192268 mixed). Outputs
`expQ/longread/length/T_s42_rows_*`, `T_s42_mixed_*`.

## 5. Close-out — what the campaign leaves

- **Models, opt-in only:** `expQ/longread/T_docpages_v1_s42/model`, `expQ/longread/T_docpages_v1_s43/model` — a
  long-document option: about +4-7 pt at 40 pages, about −2 pt on short 4-page documents. Recipe
  `scripts/longread/ft_long.sbatch` on data `data/longread_docpages_v1` (3,000 of the 20,000 document rows grown to
  10 / 20 / 40 pages, gold page at a random depth).
- **Yardstick:** every number of this project now reads at answer cap 512; the 32-token cap hid ≤ 0.2 pt on the
  control finetunes and +1.5 pt on the uncompressed decoder (house documents).
- **Open, for a successor:** keep the long-row gain without the short-document loss (for instance mixing fewer long
  rows, or training long rows only after the short ones); the 20-pt gap to the uncompressed decoder at 40 pages is
  untouched by this campaign.
