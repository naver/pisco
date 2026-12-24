# Text slots — do a page's own words, compressed into extra `<MEM>` slots, make a compressed RAG model answer better?

Campaign `textslots` (armed 2026-12-24, owner's question in `campaign_textslots/QUESTION.md`). **Status 2026-12-25:
nothing is trained.** The untrained probe (arm P) is read at both seeds; one control read is still queued, and only
when it lands does the campaign decide whether to fund the two finetunes.

**In one line:** a page's own words, written once by the model itself and handed to the compressor as extra slots,
are worth **+3.3 / +3.7 points of judged answer accuracy** (seeds 42 / 43, 1,500 document questions each, no
training) — but **spending the same slot budget on the page image alone buys almost all of it** (+2.8 points), so
the words' own contribution over that cheaper knob is **+0.5 points** at the one seed measured so far.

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

Plain words: the yardstick reproduces a known number, gives exactly zero when it compares a file with itself, and
still sees a large known difference. The fast transcriber writes the same text as the slow one but stops at the
length cap twice as often, so — rather than mixing two programs — **the fast one writes both sides**, which also
made the whole indexing pass 44× cheaper (0.185 s/page instead of 8.2).

## 2. The probe (arm P) — the same trained model, read three ways

No weights changed between these rows: one reference finetune per seed reads the same 1,500 questions with
different inputs. "Words" = the page's own text, transcribed offline, compressed into extra slots.

| arm | seed | what the model is given | n pairs | judge accuracy ↑ (%) | baseline ↑ (%) | difference (pt, 95 % CI, McNemar p, won / lost) | uncompressed ↑ (%) same questions | gap to uncompressed ↓ (pt, 2-pt bar) | slots per question (8 tokens each) | slots per page | indexing cost per page ↓ (s: transcribe + compress) | answers at the 512-token cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P image | 42 | page images only | 1,500 | **65.00** | — (this is the baseline) | — | 82.4 | **17.4** | 430.7 | 107.7 | 0.00 + 0.11 = **0.11** | 0 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 42 | page images **+ the page's words** | 1,500 | **68.27** | 65.00 (image only, same job) | **+3.27 [+1.3, +5.0]**, p .000, 119 / 70 | 82.4 | **14.1** | 655.0 (430.7 image + 224.3 text) | 163.8 | 0.19 + 0.24 = **0.43** | 0 % | same | **gate 1(i) PASS** |
| P image at 5 tokens per slot | 42 | page images only, finer slots | 1,500 | **67.80** | 65.00 (image only, recorded) | +2.80 [+0.9, +4.6], p .003, 119 / 77 | 82.4 | 14.6 | 687.4 | 171.9 | 0.00 + 0.11 = **0.11** | 0 % | same | control |
| P image+text − image at 5 tokens per slot | 42 | the words' own contribution | 1,500 | 68.27 | 67.80 | **+0.47 [−1.5, +2.5]**, p .696, 121 / 114 | — | — | 655.0 vs 687.4 | — | +0.32 | — | same | gate 1(ii), **half measured** |
| P image | 43 | page images only | 1,500 | **64.53** | — | — | 82.4 | 17.9 | 430.7 | 107.7 | 0.00 + 0.11 = **0.11** | 0.07 % | 1,500 judged, 0 unparseable, 0 empty | reference |
| P image+text | 43 | page images **+ the page's words** | 1,500 | **68.20** | 64.53 (image only, same job) | **+3.67 [+1.9, +5.5]**, p .000, 125 / 70 | 82.4 | **14.2** | 655.0 | 163.8 | 0.19 + 0.24 = **0.43** | 0 % | same | **gate 1(i) PASS** |
| P image at 5 tokens per slot | 43 | page images only, finer slots | 1,500 | queued (job 205060) | — | — | 82.4 | — | 687.4 | 171.9 | 0.11 | — | — | gate 1(ii), **missing** |

Per source, image+text − image (deciding nothing): InfographicVQA **+4.2 / +5.6 pt**, MP-DocVQA **+4.4 / +5.4 pt**,
SlideVQA **+1.2 / +0.0 pt** (seeds 42 / 43). The slides gain nothing: their pages are already short and
picture-like, and the words add little the image slots do not carry.

Identity check (a bar, not a report): the image-only re-read reproduces the recorded reference file on
**1,500 of 1,500 answers = 100.0 %** at both seeds (bar 99 %), so the 2026-12-11 evaluation-code change is a no-op
on this path and the rebuilt question blocks carry the same pages as the recorded set.

Plain words: the words help, and they help about as much as the recorded untrained read said they would. The
awkward number is the third row: giving the page image *finer* slots — no transcription, no extra pipeline — buys
+2.8 of the +3.3. Whether the words are worth their indexing pass hangs on the one missing read.

## 3. The guards (photographs, multi-passage text, HotpotQA)

Not read yet: guards are read at gate 2, on the trained arm. Nothing is trained.

## 4. The training set

Not built yet: the 85,000 finetune-page transcriptions are funded only if gate 1 passes both its halves.

## What decides next

**Gate 1** funds the two finetunes (58 GPU-h) only if **both** hold: (i) image+text − image ≥ +3 pt with the
interval above 0 at both seeds — **met: +3.3 and +3.7**; and (ii) image+text − image at 5 tokens per slot ≥ 0 pt at
both seeds with the pooled interval not wholly below 0 — **seed 42 met at +0.5 pt, seed 43 queued (job 205060)**.
Failing (ii) stops the campaign with the finding "the words add nothing a cheaper rate knob does not".
