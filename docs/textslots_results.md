# Text slots — do a page's own words, compressed into extra `<MEM>` slots, make a compressed RAG model answer better?

Campaign `textslots` (armed 2026-12-24, owner's question in `campaign_textslots/QUESTION.md`).
**Status 2026-12-27: CLOSED. Both models are trained and read at both seeds, GATE 2 DOES NOT PASS, the owner's
second line is filled (the same difference re-measured on 3,135 document questions never read before), and the
owner has decided not to fund the last arm (the wrong-words twin, 42 GPU-hours): the campaign closes with the
finding as written, at 57.6 of its 115 GPU-hours.**

**In one line:** training a model on pages that carry their own transcribed words as extra slots lifts judged
answer accuracy on documents by **+2.7 points at one seed and +4.9 at the other** over the reference finetune
(1,500 document questions each, paired) — short of the campaign's pass mark of **+5 points at both seeds** — and
**the training added nothing**: the untrained model already got +3.3 / +3.7 from the same words, and spending the
same slot budget on finer *image* slots (no transcription, +0.002 s per page) gets there too. On a **second,
never-read set of 3,135 document questions** the same difference is **+3.2 / +4.7 points** — the effect is real
and it replicates; it is simply smaller than the mark this campaign had to clear, and free of charge elsewhere.

Regime of every number below: judge accuracy (Qwen3-8B rubric judge, greedy) in **percent**, higher is better;
**pt = 1 percentage point**; answer cap 512 tokens; pixel budget 1,003,520 px per page; 8 tokens per `<MEM>` slot
unless the row says otherwise; every difference is paired per question (bootstrap 95% CI + exact McNemar) by
`scripts/paired_judge.py`. Documents = `eval_data/mm_docqa_1500_1m`, 1,500 questions over InfographicVQA,
MP-DocVQA and SlideVQA, 4 pages per question.

## 1. Gate 0 — is the measurement sound, and is the recipe feasible? (CLOSED, PASS, 0.41 of 6 GPU-h)

| check | n | measured | bar | verdict |
|---|---|---|---|---|
| (a) the paired tester re-derives a recorded effect (page image + words − image alone) | 1,000 questions | **+5.0 pt [+2.4, +7.6]** | recorded +5.0 ±0.1 | PASS |
| (a) a file paired with itself | 1,500 questions | **+0.000 pt** | exactly 0 | PASS |
| (a) blocking known positive: uncompressed decoder − compressed model, documents | 1,500 questions | **+17.4 pt [+15.1, +19.7]** | ≥ +10 pt | PASS |
| (b) fast transcriber vs slow one: word overlap on the same pages | 98 pages | **.977** (median 1.000) | ≥ .90 | PASS |
| (b) …answer string present in the page text | 98 pages | **.76 vs .76 = 0.0 pt** | ±3 pt | PASS |
| (b) …words written per page | 98 pages | **195.4 vs 197.4 = −1.0 %** | ±10 % | PASS |
| (b) …pages stopped by the 1,024-token cap | 98 pages | **10.2 % vs 5.1 % = +5.1 pt** | ±5 pt | **FAIL → one transcriber on both sides** |
| (c) evaluation pages transcribed | 2,051 pages | 0 empty, 7.9 % at the cap, **0.185 s/page** | — | PASS |
| (c) nine evaluation sets built, three question blocks disjoint | 9 × 500 rows | 0 empty, truncation 0, image + text slots = image+text **exactly** | — | PASS |
| (d) plumbing read through the real launchers | 3 × 30 questions | 30/30 answers, 0 over-length prompts | — | PASS |

Gate 0 "PASSED" means the law's prescribed branch was taken at every part, not that every bar was met: check (b)
failed one of its four bars (the fast transcriber stops at the length cap twice as often), and the law's answer to
that failure is to use **one program on both sides** rather than to stop. That also made the whole indexing pass
44× cheaper (0.185 s/page instead of 8.2). The yardstick itself reproduces a known number, gives exactly zero when
it compares a file with itself, and still sees a large known difference.

## 2. The probe (untrained, arm P) and the trained arm (arm T) on documents

"Words" = the page's own text, transcribed offline once per page by the uncompressed Qwen3.5-4B, compressed into
extra `<MEM>` slots beside the page's image slots. Arm P rows change only what the **reference** model is given
(no weights changed). Arm T rows are the two **new finetunes** trained on pages that carry both kinds of slots,
each paired against the reference finetune of the **same seed**.

| arm | seed | what the model is given | n pairs | judge accuracy ↑ (%) | baseline ↑ (%) | difference (pt, 95 % CI, McNemar p, won / lost) | uncompressed ↑ (%) same questions | gap to uncompressed ↓ (pt, 2-pt bar) | slots per question (8 tokens each) | slots per page | indexing cost per page ↓ (s: transcribe + compress) | answers at the 512-token cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P image | 42 | page images only | 1,500 | **65.00** | — (this is the baseline) | — | 82.4 | **17.4** | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 42 | page images **+ the page's words**, untrained | 1,500 | **68.27** | 65.00 (image only, same job) | **+3.27 [+1.3, +5.0]**, p .000, 119 / 70 | 82.4 | **14.1** | 655.0 (430.7 image + 224.3 text) | 163.8 | 0.185 + 0.238 = **0.423** | 0 % | same | gate 1(i) PASS |
| P image at 5 tokens per slot | 42 | page images only, finer slots | 1,500 | **67.80** | 65.00 (image only, same job) | +2.80 [+0.9, +4.6], p .003, 119 / 77 | 82.4 | 14.6 | 687.4 | 171.9 | 0.00 + 0.112 = **0.112** | 0 % | 1,500 judged, 0 unparseable, 0 empty | control |
| **T image+text** | **42** | **trained on both kinds of slots, read with both** | **1,500** | **67.67** | **65.00** (reference finetune, image slots) | **+2.67 [+0.4, +4.8]**, p .019, 159 / 119 | 82.4 | **14.7** | 655.0 | 163.8 | 0.185 + 0.238 = **0.423** | 0.04 % | 1,500 judged, 0 unparseable, 0 empty | **gate 2 FAILS (bar +5)** |
| T image only | 42 | the trained model on pages with **no** transcription | 1,500 | **61.27** | 65.00 (reference finetune, same input) | **−3.73 [−5.8, −1.7]**, p .000, 95 / 151 | 82.4 | 21.1 | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0.04 % | same | reported — the training **costs** the image-only path |
| P image | 43 | page images only | 1,500 | **64.53** | — | — | 82.4 | 17.9 | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0.07 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 43 | page images **+ the page's words**, untrained | 1,500 | **68.20** | 64.53 (image only, same job) | **+3.67 [+1.9, +5.5]**, p .000, 125 / 70 | 82.4 | **14.2** | 655.0 | 163.8 | 0.185 + 0.238 = **0.423** | 0 % | same | gate 1(i) PASS |
| P image at 5 tokens per slot | 43 | page images only, finer slots | 1,500 | **68.00** | 64.53 (image only, same job) | +3.47 [+1.7, +5.3], p .000, 118 / 66 | 82.4 | 14.4 | 687.4 | 171.9 | 0.00 + 0.112 = **0.112** | 0 % | 1,500 judged, 0 unparseable, 0 empty | control |
| **T image+text** | **43** | **trained on both kinds of slots, read with both** | **1,500** | **69.47** | **64.53** (reference finetune, image slots) | **+4.93 [+2.7, +7.1]**, p .000, 174 / 100 | 82.4 | **12.9** | 655.0 | 163.8 | 0.185 + 0.238 = **0.423** | 0.01 % | 1,500 judged, 0 unparseable, 0 empty | **gate 2 FAILS (bar +5)** |
| T image only | 43 | the trained model on pages with **no** transcription | 1,500 | **63.13** | 64.53 (reference finetune, same input) | −1.40 [−3.5, +0.7], p .210, 117 / 138 | 82.4 | 19.3 | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0.01 % | same | reported |
| **pooled, both seeds** | 42+43 | **T image+text over the reference's image slots** | **3,000** | **68.57** | 64.77 | **+3.80 [+2.2, +5.3]**, p .000, 333 / 219 | 82.4 | **13.8** | 655.0 vs 430.7 | 163.8 | **+0.313** | 0.03 % | — | second line only, decides nothing |
| pooled, both seeds | 42+43 | T image only, over the reference's image slots | 3,000 | 62.20 | 64.77 | **−2.57 [−4.0, −1.1]**, p .001, 212 / 289 | 82.4 | 20.2 | 430.7 | 107.7 | 0.110 | 0.03 % | — | reported |
| pooled, both seeds | 42+43 | the untrained words (arm P), over image slots | 3,000 | 68.23 | 64.77 | **+3.47 [+2.2, +4.6]**, p .000, 244 / 140 | 82.4 | 14.2 | 655.0 vs 430.7 | 163.8 | **+0.313** | 0.03 % | — | gate 1(i), for comparison |
| pooled, both seeds | 42+43 | the cheaper knob alone: image at 5 vs at 8 tokens per slot | 3,000 | 67.90 | 64.77 | **+3.13 [+1.9, +4.4]**, p .000, 237 / 143 | 82.4 | 14.5 | 687.4 vs 430.7 | 171.9 | **+0.002** | — | — | free comparison |

**The three comparisons that explain the verdict** (each paired per question, same seed, same questions):

| what is compared | seed 42 (pt) | seed 43 (pt) | reads as |
|---|---|---|---|
| **training vs not training on the words**: arm T image+text − arm P image+text | **−0.60 [−2.6, +1.5]**, p .596 | **+1.27 [−0.8, +3.3]**, p .244 | the finetune bought **nothing** over reading the same words untrained |
| **the words vs the same slot budget spent on image**: arm T image+text − reference at 5 tokens per image slot | **−0.07 [−2.4, +2.1]**, p .952 | **+1.53 [−0.5, +3.5]**, p .171 | at a matched slot budget the words are worth **nothing measurable** |
| **do the words still carry inside arm T?**: arm T image+text − arm T image only | **+6.40 [+4.5, +8.3]**, p .000 | **+6.33 [+4.4, +8.1]**, p .000 | yes — the trained model does read its text slots; it has simply become **worse without them** |

Per source, arm T image+text − the reference's image slots, pooled over both seeds (deciding nothing):
InfographicVQA **+6.3 pt [+3.6, +9.3]**, MP-DocVQA **+6.1 pt [+3.4, +8.8]**, SlideVQA **−1.0 pt [−3.3, +1.3]**.
Same shape as the untrained probe: the gain is in text-dense pages, the slides gain nothing.

Identity check (a bar, not a report): the image-only re-read of the **reference** model reproduces the recorded
reference file on **1,500 of 1,500 answers = 100.0 %** at both seeds (bar 99 %), so the 2026-12-11 evaluation-code
change is a no-op on this path and the rebuilt question blocks carry the same pages as the recorded set.

Plain words: the trained model does use the page's words — strip them and it loses 6.4 points. But the reference
model already used them just as well without ever being trained on them, so a 43-GPU-hour finetune moved the
headline by 0.6 points down at one seed and 1.3 up at the other, neither separable from noise. And the whole gain
is still available from a knob that costs 0.002 s per page instead of 0.317: give the page image finer slots.

## 3. The second line the owner asked for — a repeat on 3,135 questions never read before (reports, decides nothing)

The owner's rule of 2026-12-24 is for **future** campaigns: a change passes when the two seeds **pooled** gain at
least **+2 pt** with **both seeds positive**, measured on the larger document test. This campaign's own mark
(+5 pt at each seed) is unchanged and is what decided gate 2 above. The three figures below are reported beside
that verdict, exactly as `CAMPAIGN.md:70-74` requires. Same comparison throughout: **arm T read with image slots
+ the page's words** minus **the reference finetune of the same seed read with image slots only**.

| questions | n pairs | arm T ↑ (%) | reference ↑ (%) | difference (pt, 95 % CI, McNemar p, won / lost) | passes "pooled ≥ +2 pt, both seeds positive"? |
|---|---|---|---|---|---|
| (a) the law's 1,500 document questions, seed 42 | 1,500 | 67.67 | 65.00 | **+2.67 [+0.4, +4.8]**, p .019, 159 / 119 | positive |
| (a) …seed 43 | 1,500 | 69.47 | 64.53 | **+4.93 [+2.7, +7.1]**, p .000, 174 / 100 | positive |
| **(a) …pooled over both seeds** | **3,000** | **68.57** | **64.77** | **+3.80 [+2.2, +5.3]**, p .000, 333 / 219 | **YES** |
| (b) the repeat set, 3,135 NEW questions, seed 42 | 3,135 | 65.10 | 61.91 | **+3.19 [+1.8, +4.6]**, p .000, 324 / 224 | positive |
| (b) …seed 43 | 3,135 | 66.12 | 61.47 | **+4.66 [+3.3, +6.2]**, p .000, 344 / 198 | positive |
| **(b) …pooled over both seeds** | **6,270** | **65.61** | **61.69** | **+3.92 [+2.9, +4.9]**, p .000, 668 / 422 | **YES** |
| (c) all 4,635 questions (1,500 + 3,135), seed 42 | 4,635 | 65.93 | 62.91 | **+3.02 [+1.9, +4.2]**, p .000, 483 / 343 | positive |
| (c) …seed 43 | 4,635 | 67.21 | 62.46 | **+4.75 [+3.5, +5.9]**, p .000, 518 / 298 | positive |
| **(c) …pooled over both seeds** | **9,270** | **66.57** | **62.69** | **+3.88 [+3.1, +4.7]**, p .000, 1,001 / 641 | **YES** |

The repeat set is `eval_data/bigeval_docqa_imgtext_new`: 3,135 document questions from the original
InfographicVQA and MP-DocVQA splits, built for the larger document test, **disjoint from the 1,500 the campaign
decided on** and read here for the first time (jobs 206674 / 206675). Its control needed no GPU-hour: the
reference finetunes were already read over a 5,000-question superset on 2026-12-24 (jobs 204783 / 204784,
`expQ/lowrate/m_s4{2,3}/`), and all 3,135 ids are inside it. Per source, pooled over both seeds:
InfographicVQA **+3.5 pt [+1.8, +5.1]** (n 3,010), MP-DocVQA **+4.4 pt [+3.1, +5.6]** (n 3,260).

| what to know before reading those numbers | number |
|---|---|
| questions judged, per read | 3,135 of 3,135; `judge_unparseable` **0**; 0 empty answers; 0 and 2 answers over 1,200 characters; 0 `exceeds` in the log |
| slots per question (8 tokens each) | arm T **727.6** vs the reference's **448.1** = **1.62×** |
| indexing cost per page ↓ (s) | **+0.343** for the words (0.189 transcribe + 0.154 extra compression) against **+0.002** for the finer-image-slot knob |
| cost of the two reads | **3.01 GPU-h** (1:29:29 + 1:31:08, both COMPLETED 0:0, no requeue; 3.6 projected) |
| the six evaluation-code md5s | equal on both sides and equal to the frozen reference (`b46cb720` / `ef3c2b35` / `02bc8748` / `2a1cc007` / `a0a2a212` / `900ddc3e`) |
| **no slide questions in this set** | the repeat set is InfographicVQA + MP-DocVQA only. On the law's 1,500, SlideVQA was the one source the words did **not** help (−1.0 pt), so (b) measures the effect where it exists |
| the two sides of (b) are **different jobs** | same code, same model files, read 2026-12-24 and 2026-12-26. `docs/batching_diagnosis.md` allows a 0.5–0.7 pt systematic between reads of unlike batch shape, so treat (b)'s interval as that much looser. The law's (a) does not have this caveat: both sides come from one job |

Plain words: the words do help, repeatably, by about **4 points** — the effect is not a fluke of the 1,500
questions the campaign was judged on. It is still **below the +5-at-each-seed mark this campaign had to clear**,
still **not bought by the training** (the untrained model got the same), and still **matched by a cheaper knob**
(finer image slots, +0.002 s per page instead of +0.343).

## 4. The guards — does anything else get worse? (arm T − the reference finetune, same seed)

Bar: no guard may lose ≥ 2 pt with its 95 % interval wholly below 0. **No guard fails.**

| guard | seed | n pairs | arm T ↑ (%) | reference ↑ (%) | difference (pt, 95 % CI, McNemar p, won / lost) | verdict |
|---|---|---|---|---|---|---|
| photographs `mm_naturalqa_1500` | 42 | 1,500 | 67.33 | 68.60 | −1.27 [−2.7, +0.3], p .113, 55 / 74 | within the bar (interval includes 0) |
| photographs `mm_naturalqa_1500` | 43 | 1,500 | 68.40 | 67.93 | +0.47 [−1.1, +1.9], p .608, 72 / 65 | flat |
| multi-passage text `text_mrqa_ood_1500` | 42 | 1,500 | 72.07 | 71.80 | +0.27 [−1.6, +2.1], p .832, 102 / 98 | flat |
| multi-passage text `text_mrqa_ood_1500` | 43 | 1,500 | 72.47 | 71.87 | +0.60 [−1.3, +2.4], p .575, 106 / 97 | flat |
| HotpotQA, 10 paragraphs per question | 42 | 1,500 | 64.27 | 60.27 | **+4.00 [+2.0, +6.0]**, p .000, 149 / 89 | gains |
| HotpotQA, 10 paragraphs per question | 43 | 1,500 | 65.47 | 60.87 | **+4.60 [+2.6, +6.7]**, p .000, 156 / 87 | gains |

Plain words: photographs and single-passage text are unchanged; multi-paragraph text question answering gains
about 4 points at both seeds. Training on rows that hold 8 chunked documents instead of 4 whole ones is the one
change plausibly behind that, and this campaign cannot separate it from the words — it is a lead, not a result.

## 5. The training set and the two finetunes (COMPLETE)

| step | what | size | state | cost (GPU-h) |
|---|---|---|---|---|
| transcription | every page of the 20,000 document finetune rows, first 4 pages each, same program / prompt / pixel budget / 1,024-token cap as the evaluation side | 19,380 distinct pages, 0 empty, 13.4 % at the cap | done, job 205160, 0.189 s/page | **1.30** of the 12 budgeted |
| row build | each page rewritten as image **then** its own transcription, every other column copied | 20,000 of 20,000 rows, 80,000 page slots, 691.9 `<MEM>` slots per row, longest decoder prompt 1,152 tokens | done, job 205246, CPU | 0 |
| 20-step start-up test | the real data path, seed 42 | 1,280 rows | passed, job 205317: 0 NaN / OOM / traceback, config check 0 unexpected | 1.15 |
| finetune, seed 42 | arm T: the reference recipe with the three settings the row format forces (8 documents per row, chunked documents, a 1,152-token decoder window) | 28,000 rows = 437 steps = **1 epoch** | **done**, job 205425, COMPLETED 0:0 in 21:28:59, train_loss 0.3676, 0 NaN / OOM / traceback, config check 7 differences / **0 unexpected** | **21.48** |
| finetune, seed 43 | the same, `hf_training.seed` 43 | 28,000 rows = 1 epoch | **done**, job 205426, COMPLETED 0:0 in 21:40:44, train_loss 0.3663, same health list | **21.68** |
| gate-2 reads | nine evaluation sets per seed: three image blocks, three image+text blocks, then the three guards | 7,500 questions per seed | **done**, jobs 206245 / 206247, all nine `rc=0`, 0 unparseable, 0 empty, 0 over-length, 3 and 1 answers of 7,500 above 1,200 characters | **5.00** for the pair (3 preemption requeues; the launcher resumed from its per-set markers, so the final attempts were only 0.61 h each) |
| second-line repeat reads | `eval_data/bigeval_docqa_imgtext_new`, 3,135 NEW document questions, both seeds — reports, decides nothing | 3,135 questions per seed | **done**, jobs 206674 / 206675, COMPLETED 0:0 in 1:29:29 / 1:31:08, 3,135/3,135 judged each, 0 unparseable, 0 empty | **3.01** |

Training on text slots costs **2.00× the reference finetune's time per step** (177 s against 88.7, like for like
over steps 100→200 at the same evaluation and save cadence). Campaign spend, everything this campaign may start now done: **57.6 of 115 GPU-h** (gate 0 0.41 · the untrained
probe 3.56 · transcription 1.30 · smokes 1.18 · the two finetunes 43.16 · the two nine-set reads 5.00 · the two
repeat reads 3.01). The remaining 57 GPU-h go back unspent: the owner released arm N's 42 of them on 2026-12-27
without funding it.

## 6. Are the pass marks themselves sound? (bar audit, owner REQUEST 2026-12-26, 0 GPU-h)

The owner's instruction, 2026-12-25: *"the bar threshold is often too high: you need to have a look at the
literature whenever possible to fix it."* Every pass mark of this law **not yet judged at the time of the audit**,
against published gains for that kind of change, what this project has measured at two seeds, and the noise at the
number's own n.

**ANSWERED by the owner on 2026-12-27 ("do as recommended"):** from that date every pass mark of this law is
written **pooled over the two seeds with both seeds positive** — gate 2 PASS = pooled ≥ +4 pt, PROMISING =
pooled +2 to +4 pt, gate 3 = pooled ≥ +2 pt. **Gate 2 is not re-read**: its data landed before the answer and this
law forbids re-reading a bar after its data, so its verdict stays **DOES NOT PASS** at +2.67 / +4.93 pt
(pooled +3.80 pt), by the owner's own instruction. Noted for the successor campaign and changing nothing here:
under the pooled wording the same +3.80 pt would have fallen in the **PROMISING** band (+2 to +4), not PASS —
which is why the audit was worth running even though it arrived too late to change this verdict.

| pass mark, as written | n per seed | 95% half-width of a paired difference (pt) | published gain for this kind of change (paper, where) | measured in pisco at two seeds (pt, documents) | verdict of the audit |
|---|---|---|---|---|---|
| **gate 2 — PASS = +5 pt with the interval above 0 at BOTH seeds** | 1,500 | **±1.9 to ±2.0**; per-seed standard error 1.0, pooled 0.77; a re-read of the same model changes 0 of 1,500 verdicts | **DocVLM** (CVPR 2025, arXiv 2412.08746), the page's OCR text compressed into 64 learned queries on a frozen VLM: DocVQA **+6.8 pt** (Qwen2-VL 84.4 → 91.2) and **+30.6 pt** (InternVL2 56.0 → 86.6) at 448 px (abstract / Table 1). Single runs, no seed replicate, no paired interval, ANLS not a judge. Whole-recipe compression knobs elsewhere: 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152) | the **untrained** version of this exact change on this exact chain: **+3.3 / +3.7** (gate 1); **the trained version, measured here: +2.7 / +4.9**. Other trained changes here: rebuild **+3.3 / +2.1**, qv **+2.6 / +0.7**, textarm's text rows **+1.7 / +2.2**, firstshot **−0.9 / 0.0**. Only OSCAR-style question-dependent compression ever cleared +5 at both seeds (**+12.0 / +5.6**), a ruled-out direction | **ABOVE A SOUND GAIN, as a decision rule.** "+5 at each seed" passes a change truly worth +5 about **25%** of the time, +6 **70%**, +7 **95%**. Recommendation to the owner: the same ambition pooled — **≥ +4 pt pooled with both seeds positive** (true +5 passes 90%). **Under that pooled form this arm’s +3.80 pt would still not pass**; under the owner's 2026-12-24 future-campaign rule (**pooled ≥ +2, both seeds positive**) it would |
| **gate 3 — arm T − arm N ≥ +3 pt at both seeds → the WORDS; inside ±2 pt → the SLOTS** | 1,500 | ±1.9 to ±2.0 per seed, 1.5 pooled | no published wrong-text control of this kind found | the words against an equal slot budget spent on finer image slots: **+0.47 / +0.20** untrained (gate 1(ii)) and **−0.07 / +1.53** trained (section 2) | **ABOVE A SOUND GAIN, same form** (+3 at both seeds = a 25% test), and its ±2 pt "it is the slots" band sits *inside* the per-seed half-width. **Now largely moot**: the slot-matched image control already answers gate 3's question for 0 extra GPU-hours |

One structural point, not specific to this campaign: a mark of the form *"the point estimate clears +X at both
seeds"* passes a change truly worth exactly +X about **one time in four**, at any test size — each seed's estimate
falls below its own true value half the time. A bigger test does not fix it; pooling the seeds does.

## What decides next

**Gate 2 is read at both seeds and does not pass.** Arm T − the reference finetune on the law's 1,500 document
questions: **+2.67 pt [+0.4, +4.8] at seed 42 and +4.93 pt [+2.7, +7.1] at seed 43**, against a pass mark of
≥ +5 pt at both seeds. It also falls 0.3 pt short of the law's PROMISING floor (+3 at both seeds). No guard
fails. The owner's second line, which reports and decides nothing here, is now complete at both seeds and on
**4,635 questions per seed**: **+3.9 pt pooled** with both seeds positive, which **passes** his 2026-12-24
future-campaign rule of pooled ≥ +2 pt (section 3).

**The question the campaign was asked is answered, and the answer is no.** A model trained on pages that carry
their own words does **not** gain 5 points at both seeds. Three findings stand behind that, each paired and
replicated at two seeds:

1. **The training bought nothing.** The reference model, never trained on text slots, already gained +3.3 / +3.7
   from the same words. Arm T minus that untrained read is **−0.6 / +1.3 pt**, both intervals straddling 0, for
   **43 GPU-hours**.
2. **The words are matched by a cheaper knob.** Spending the same slot budget on finer *image* slots (no
   transcription at all, **+0.002 s per page** instead of **+0.343**) lands within **−0.1 / +1.5 pt** of arm T.
3. **Training on both kinds of slots costs the image-only path**, −2.6 pt pooled: a page with no transcription
   is now read worse than the reference reads it. Any chain that adopted this recipe would have to transcribe
   **every** page, forever.

What the campaign did find, and did not ask for: multi-paragraph text question answering (HotpotQA at 10
paragraphs) **gains +4.0 / +4.6 pt** at both seeds. Arm T's rows hold 8 chunked documents instead of 4 whole
ones, and this campaign cannot separate that change from the words. It is a lead for a new law, not a result.

**The last owner decision is taken, and the campaign is closed** (2026-12-27, "do as recommended"): the
42 GPU-hours of arm N — the wrong-words twin, which would have separated "the page's words" from "the extra
slots" — are **not spent**. The slot-matched image control had already measured that separation at
**−0.1 / +1.5 pt** for 0 extra GPU-hours, so arm N would only have bought a tighter interval around a number
already near zero. Nothing of this campaign runs or is queued; **57.6 of 115 GPU-hours** and **21 of 32 cells**
were used, and the remaining 57 GPU-hours go back unspent.

**What a successor should take from here** (each number paired, two seeds, judged by the same frozen judge):

| finding | number | what it costs | where it goes next |
|---|---|---|---|
| a page's own words as extra slots do help documents, repeatably | **+3.8 pt pooled** on the law's 1,500 questions, **+3.9 pt pooled** on 3,135 never-read ones | +0.32 to +0.34 s per page at indexing, 1.5× the slots | a candidate default **only** if its cost is acceptable; it clears the owner's standing pooled ≥ +2 pt rule |
| training on those words adds nothing over reading them untrained | **−0.6 / +1.3 pt** for 43 GPU-h | 43 GPU-h | do not re-train this recipe; read the words with the existing model instead |
| the same slot budget spent on finer **image** slots gets there too | **−0.1 / +1.5 pt** apart from the words | **+0.002 s** per page | the cheaper knob, already available, nothing to train |
| training on both kinds of slots makes the image-only path worse | **−2.6 pt pooled** | every page must be transcribed, forever | a chain that adopts text slots cannot fall back to images alone |
| multi-paragraph text question answering gained | **+4.0 / +4.6 pt** at both seeds | — | a **lead, not a result**: arm T's rows hold 8 chunked documents instead of 4 whole ones, and this campaign cannot separate that from the words. It needs its own law |
