# Campaign textslots — page words as extra slots

**The question (owner, 2026-12-24).** Today a page reaches the answer model only as compressed image slots. If the
page's own words are transcribed once, offline, by the uncompressed Qwen3.5-4B and compressed into extra slots beside
the image slots, a model that was never trained to read them already answered +5.0 points better on documents. **Does a
model TRAINED on pages that carry both kinds of slots gain at least 5 points at both seeds, is that gain more than the
same number of extra image slots gives, and what does it cost at indexing time?**

**How every number here is read.** Judge accuracy (share of questions a Qwen3-8B rubric judge marks correct), in
percent, answer cap 512 tokens, pixel budget 1,003,520, 8 tokens per slot, paired question by question
(`scripts/paired_judge.py`: 95% bootstrap interval + exact McNemar). Documents = the 1,500 questions of
`eval_data/mm_docqa_1500_1m`. The reference the campaign must beat is the current finetune chain `ft_P` at seeds 42 and
43; the ceiling is the same decoder reading the pages uncompressed.

Status 2026-12-24 22:35: **gate 0 (feasibility) is open — (a) passed, (b) and (d) are running, (c) waits on (b).**
Nothing is trained yet. No result below is a verdict on the question.

## Table 1 — gate 0, feasibility (does the instrument work before any GPU-hour is spent)

| check | what it re-derives | n (questions or pages) | measured | bar | verdict |
|---|---|---|---|---|---|
| (a) instrument, recorded effect | image+text slots − image slots, untrained, campaign slotcheck rounds 1+2 pooled | 1,000 paired questions | **+5.0 pt** [+2.4, +7.6], McNemar 107 won / 57 lost, p .000 | recorded +5.0 [+2.5, +7.6], ±0.1 pt | **PASS** |
| (a) instrument, per source | same comparison, by document source | 334 / 334 / 332 | InfoVQA **+6.6**, MP-DocVQA **+7.5**, SlideVQA **+0.9** | recorded +6.6 / +7.5 / +0.9 | **PASS** |
| (a) instrument, null | one result file paired with itself | 1,500 paired questions | **+0.000** [+0.000, +0.000] | exactly 0.0 | **PASS** |
| (a) instrument, known positive | uncompressed decoder − `ft_P` seed 42, documents | 1,500 paired questions | **+17.4 pt** [+15.1, +19.7], p .000 (.824 vs .650) | ≥ +10 pt | **PASS** |
| (b) which transcriber | fast vLLM transcriber vs the recorded slow one, same pages, same prompt, same 1,024-token cap | 100 pages | running (job 204834) | word overlap ≥ .90, answer-present within ±3 pt, words per page within ±10%, cap share within ±5 pt | — |
| (c) third question block | 1,250 more pages transcribed, three eval sets built | 500 questions | waits on (b) | own build health, the three blocks disjoint and covering 1,500 questions | — |
| (d) plumbing | 30-question read of the three sets through the arm's own launcher at cap 512 | 3 × 30 questions | running (job 204839) | non-empty answers, no prompt over the limit, image + text slots = image+text slots | — |

Plain words: the measuring instrument is sound. Run on files that were already on disk, it reproduces the recorded
untrained gain of +5.0 points to the decimal and each of its three per-source values, gives exactly zero when a file is
compared with itself, and recovers the large known difference between the uncompressed decoder and today's compressed
chain. Whatever this campaign measures later, the ruler is not the explanation. This check cost 0 GPU-hours.

## Table 2 — the probe and the trained arm (empty: nothing read, nothing trained)

| arm | seed | what is compressed | n pairs | judge accuracy ↑ (%) | reference `ft_P` ↑ (%) | difference (pt, 95% CI, McNemar p) | uncompressed ↑ (%) on the same questions | gap to uncompressed (pt) ↓ (2-pt bar) | compression (tokens per slot, slots per page) | indexing cost per page (s) ↓ | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference `ft_P` | 42 | page images | 1,500 | 65.0 | — | — | 82.4 | 17.4 | 8, 108 image slots | compression only | recorded |
| reference `ft_P` | 43 | page images | 1,500 | 64.6 | — | — | 82.4 | 17.8 | 8, 108 image slots | compression only | recorded |
| P (probe, untrained) | 42, 43 | image, then the page's words | — | not read yet | | | | | 8, 108 + 56 slots (1.52×) | — | gate 1 |
| T (trained) | 42, 43 | image, then the page's words | — | not trained | | | | | 8, 108 + 56 slots (1.52×) | — | gate 2 |

## Table 3 — the guards (empty: nothing read)

Photographs (`mm_naturalqa_1500`), multi-passage text (`text_mrqa_ood_1500`) and HotpotQA at 10 paragraphs
(`text_hotpotqa_1500`) are read at both seeds for every trained arm. A guard losing 2 points or more, with its interval
wholly below zero, blocks a pass however large the document gain.

## Table 4 — the finetune set (empty: not built)

| arm | rows by source | documents per row | steps = 1 epoch | GPU-h |
|---|---|---|---|---|
| T | 20,000 document + 8,000 photograph (unchanged) | 8 | 437 | not built |

## What is settled, and what it costs so far

- The instrument passes all four of its controls (table 1, row (a)), at 0 GPU-hours of the 115 budgeted.
- Measured vLLM transcription speed on 1,003,520-pixel document pages, from a job of another campaign running the same
  program: **0.17–0.26 s per page** including model loading, against **9.4 s per page** for the recorded slow path. If
  the gate-0(b) agreement check passes, transcribing the 85,000 finetune pages projects to well under one GPU-hour
  rather than the 12 budgeted — but the agreement number, not the speed, decides which program is used.
