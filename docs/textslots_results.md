# Text slots — do a page's own words, compressed into extra `<MEM>` slots, make a compressed RAG model answer better?

Campaign `textslots` (armed 2026-12-24, owner's question in `campaign_textslots/QUESTION.md`). **Status 2026-12-25:
nothing is trained yet. The untrained screen is finished and it PASSED, so the two finetunes are funded and their
data is being built.**

**In one line:** a page's own words, written once by the model itself and handed to the compressor as extra slots,
are worth **+3.5 points of judged answer accuracy** (pooled over two seeds, 1,500 document questions each, no
training) — but **spending the same slot budget on the page image alone buys +3.1 of those points**, so the words'
own contribution over that cheaper knob is **+0.3 points** and costs **+0.31 s of indexing per page**.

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

## 2. The probe (arm P) — the same trained model, read three ways (CLOSED, gate 1 PASS)

No weights changed between these rows: one reference finetune per seed reads the same 1,500 questions with
different inputs. "Words" = the page's own text, transcribed offline, compressed into extra slots. Every
difference inside a seed is between two files of the **same job**, read with the same evaluation code.

| arm | seed | what the model is given | n pairs | judge accuracy ↑ (%) | baseline ↑ (%) | difference (pt, 95 % CI, McNemar p, won / lost) | uncompressed ↑ (%) same questions | gap to uncompressed ↓ (pt, 2-pt bar) | slots per question (8 tokens each) | slots per page | indexing cost per page ↓ (s: transcribe + compress) | answers at the 512-token cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P image | 42 | page images only | 1,500 | **65.00** | — (this is the baseline) | — | 82.4 | **17.4** | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 42 | page images **+ the page's words** | 1,500 | **68.27** | 65.00 (image only, same job) | **+3.27 [+1.3, +5.0]**, p .000, 119 / 70 | 82.4 | **14.1** | 655.0 (430.7 image + 224.3 text) | 163.8 | 0.185 + 0.238 = **0.423** | 0 % | same | **gate 1(i) PASS** |
| P image at 5 tokens per slot | 42 | page images only, finer slots | 1,500 | **67.80** | 65.00 (image only, same job) | +2.80 [+0.9, +4.6], p .003, 119 / 77 | 82.4 | 14.6 | 687.4 | 171.9 | 0.00 + 0.112 = **0.112** | 0 % | 1,500 judged, 0 unparseable, 0 empty | control |
| P image+text − image at 5 tokens per slot | 42 | the words' own contribution | 1,500 | 68.27 | 67.80 | **+0.47 [−1.5, +2.5]**, p .696, 121 / 114 | — | — | 655.0 vs 687.4 | — | **+0.311** | — | same | gate 1(ii) PASS |
| P image | 43 | page images only | 1,500 | **64.53** | — | — | 82.4 | 17.9 | 430.7 | 107.7 | 0.00 + 0.110 = **0.110** | 0.07 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 43 | page images **+ the page's words** | 1,500 | **68.20** | 64.53 (image only, same job) | **+3.67 [+1.9, +5.5]**, p .000, 125 / 70 | 82.4 | **14.2** | 655.0 | 163.8 | 0.185 + 0.238 = **0.423** | 0 % | same | **gate 1(i) PASS** |
| P image at 5 tokens per slot | 43 | page images only, finer slots | 1,500 | **68.00** | 64.53 (image only, same job) | +3.47 [+1.7, +5.3], p .000, 118 / 66 | 82.4 | 14.4 | 687.4 | 171.9 | 0.00 + 0.112 = **0.112** | 0 % | 1,500 judged, 0 unparseable, 0 empty | control |
| P image+text − image at 5 tokens per slot | 43 | the words' own contribution | 1,500 | 68.20 | 68.00 | **+0.20 [−1.8, +2.2]**, p .893, 113 / 110 | — | — | 655.0 vs 687.4 | — | **+0.311** | — | same | gate 1(ii) PASS |
| **pooled, both seeds** | 42+43 | words over image at 8 tokens per slot | 3,000 | **68.23** | 64.77 | **+3.47 [+2.2, +4.6]**, p .000, 244 / 140 | 82.4 | **14.2** | 655.0 vs 430.7 | 163.8 | **+0.313** | 0.03 % | — | gate 1(i) |
| **pooled, both seeds** | 42+43 | words over image at 5 tokens per slot | 3,000 | **68.23** | 67.90 | **+0.33 [−1.0, +1.7]**, p .674, 234 / 224 | — | — | 655.0 vs 687.4 | — | **+0.311** | — | — | gate 1(ii) |
| **pooled, both seeds** | 42+43 | the cheaper knob alone: image at 5 vs at 8 tokens per slot | 3,000 | **67.90** | 64.77 | **+3.13 [+1.9, +4.4]**, p .000, 237 / 143 | 82.4 | 14.5 | 687.4 vs 430.7 | 171.9 | **+0.002** | — | — | free comparison |

Per source, image+text − image, pooled over both seeds (deciding nothing): InfographicVQA **+4.9 pt [+2.5, +7.3]**,
MP-DocVQA **+4.9 pt [+2.7, +7.3]**, SlideVQA **+0.6 pt [−1.2, +2.4]**. The slides gain nothing: their pages are
already short and picture-like, and the words add little the image slots do not carry. Per source, the words over
the cheaper knob: InfographicVQA **+2.7 pt [+0.2, +5.2]**, MP-DocVQA **−1.8 pt [−4.4, +0.8]**, SlideVQA +0.1 pt —
so what is left of the words after the slot budget is paid for is an infographic effect, and it is not separated
from noise at this size.

Identity check (a bar, not a report): the image-only re-read reproduces the recorded reference file on
**1,500 of 1,500 answers = 100.0 %** at both seeds (bar 99 %), so the 2026-12-11 evaluation-code change is a no-op
on this path and the rebuilt question blocks carry the same pages as the recorded set. Every pairing above is
therefore between two files read with the same code, and the recorded-file comparison gives the same numbers.

Plain words: the words help, and they help about as much as the recorded untrained read said they would. The
awkward number is the third row of each seed: giving the page image *finer* slots — no transcription, no extra
pipeline, +0.002 s/page — buys +3.1 of the +3.5. The campaign trains anyway because its law funds training on
these two bars, but the thing being tested from here is whether **training** on the words extracts more from them
than reading them untrained does.

## 3. The guards (photographs, multi-passage text, HotpotQA)

Not read yet: guards are read at gate 2, on the trained arm. Nothing is trained.

## 4. The training set and the two finetunes (built; both cells running)

| step | what | size | state 2026-12-26 03:30 | cost (GPU-h) |
|---|---|---|---|---|
| transcription | every page of the 20,000 document finetune rows, first 4 pages each, same program / prompt / pixel budget / 1,024-token cap as the evaluation side | 19,380 distinct pages, 0 empty, 13.4% at the cap | **done**, job 205160, 0.189 s/page | **1.30** of the 12 budgeted |
| row build | each page rewritten as image **then** its own transcription, every other column copied | 20,000 of 20,000 rows, 80,000 page slots, 691.9 `<MEM>` slots per row, longest decoder prompt 1,152 tokens | **done**, job 205246, CPU | 0 |
| 20-step start-up test | the real data path, seed 42 | 1,280 rows | **passed**, job 205317: 0 NaN / OOM / traceback, config check 0 unexpected | 1.15 |
| finetunes | arm T, seeds 42 and 43: the reference recipe with the three settings the row format forces (8 documents per row, chunked documents, a 1,152-token decoder window) | 28,000 rows = 437 steps = 1 epoch each | **running** (jobs 205425 / 205426), ≈ 85% of one epoch at 03:30, 0 NaN / OOM / traceback, end ≈ 05:25 | projected **43.2** for the pair (177 s/step = 2.00× the reference finetune) |
| gate-2 reads | nine evaluation sets per seed: three image blocks, three image+text blocks, then the three guards | 3,000 + 4,500 questions | **queued on `afterok`** (jobs 206245 / 206247), start the minute each finetune ends | ≈ 4.7 for the pair |

## 5. Are the pass marks themselves sound? (bar audit, owner REQUEST 2026-12-26, 0 GPU-h)

The owner's instruction, 2026-12-25: *"the bar threshold is often too high: you need to have a look at the
literature whenever possible to fix it."* Every pass mark of this law **not yet judged**, against published gains
for that kind of change, what this project has measured at two seeds, and the noise at the number's own n. Gate 0
and gate 1 are judged and are not re-opened. **No bar was changed by this audit** — one owner question is open
(`campaign_textslots/BLOCKED.md`).

| pass mark, as written | n per seed | 95% half-width of a paired difference (pt) | published gain for this kind of change (paper, where) | measured in pisco at two seeds (pt, documents) | verdict of the audit |
|---|---|---|---|---|---|
| **gate 2 — PASS = +5 pt with the interval above 0 at BOTH seeds** | 1,500 | **±1.9 to ±2.0**; per-seed standard error 1.0, pooled 0.77; a re-read of the same model changes 0 of 1,500 verdicts | **DocVLM** (CVPR 2025, arXiv 2412.08746), the page's OCR text compressed into 64 learned queries on a frozen VLM: DocVQA **+6.8 pt** (Qwen2-VL 84.4 → 91.2) and **+30.6 pt** (InternVL2 56.0 → 86.6) at 448 px (abstract / Table 1); text-only supplement, raw OCR words 76.4 vs 85.5 for 64 compressed encodings (Table 7). Single runs, no seed replicate, no paired interval, ANLS not a judge. Whole-recipe compression knobs elsewhere: 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152) | the **untrained** version of this exact change on this exact chain: **+3.3 / +3.7** (gate 1). Trained changes here: rebuild **+3.3 / +2.1**, qv **+2.6 / +0.7**, textarm's text rows **+1.7 / +2.2**, firstshot **−0.9 / 0.0**. Only OSCAR-style question-dependent compression ever cleared +5 at both seeds (**+12.0 / +5.6**), a ruled-out direction | **ABOVE A SOUND GAIN, as a decision rule.** "+5 at each seed" passes a change truly worth +5 about **25%** of the time, +6 **70%**, +7 **95%**. Recommendation to the owner: the same ambition pooled — **≥ +4 pt pooled with both seeds positive** (true +5 passes 90%) |
| **gate 3 — arm T − arm N ≥ +3 pt at both seeds → the WORDS; inside ±2 pt → the SLOTS** | 1,500 | ±1.9 to ±2.0 per seed, 1.5 pooled | no published wrong-text control of this kind found | our own nearest measurement: the words against an equal slot budget spent on finer image slots = **+0.47 / +0.20** (gate 1(ii)); the slot budget alone (rate 4) buys **+3.7 / +3.6** | **ABOVE A SOUND GAIN, same form** (+3 at both seeds = a 25% test), and its ±2 pt "it is the slots" band sits *inside* the per-seed half-width, so landing there means "cannot tell". Recommendation: ≥ +2 pt pooled with both seeds positive |

Sound, nothing asked: the three **cost guards** at gate 2 (a loss counts only with its interval wholly below 0 —
without that clause a −2 pt photograph bar could never be met against a 1.5 / 3.3 pt seed floor); the **second line**
at gate 2 (pooled ≥ +2 pt, both seeds positive) which is the owner's own 2026-12-24 rule and decides nothing here;
the **health bars**, which are pass conditions, not scores.

One structural point, not specific to this campaign: a mark of the form *"the point estimate clears +X at both
seeds"* passes a change truly worth exactly +X about **one time in four**, at any test size — each seed's estimate
falls below its own true value half the time. A bigger test does not fix it; pooling the seeds does.

## What decides next

**Gate 1 PASSED at both seeds** and funded the two finetunes: (i) image+text − image ≥ +3 pt with the interval
above 0 at both seeds — **met, +3.3 and +3.7**; and (ii) image+text − image at 5 tokens per slot ≥ 0 pt at both
seeds with the pooled interval not wholly below 0 — **met, +0.5 and +0.2, pooled +0.3 [−1.0, +1.7]**.

**Gate 2** is the decision, read at the next wake once jobs 206245 / 206247 finish: arm T read with text slots
against the reference finetune at the same seed, 1,500 document questions, both seeds. **As the law stands**,
PASS = **≥ +5 pt with the interval above 0 at both seeds** and no guard (photographs, multi-passage text, HotpotQA)
losing ≥ 2 pt with its interval wholly below 0; +3 to +5 pt at both seeds is PROMISING and goes to the owner as one
question. Section 5 asks the owner whether that mark should instead be the pooled form of the same ambition; until
he answers, the mark above is what decides, and the pooled figure is reported beside it. Reported, deciding nothing
in this law: the same difference on the owner's larger document test (3,135 new questions) and pooled over both
sets, each against the bar his new rule sets for future campaigns (pooled two-seed difference ≥ +2 pt, both seeds
positive).
