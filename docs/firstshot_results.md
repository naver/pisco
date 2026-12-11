# First-shot stage 2 — results   (campaign firstshot; rewritten whole whenever a gate decides)

**What this campaign asks.** Does a page-pretraining run (stage 2) rebuilt on **new kinds of page images**
— scans, infographics, app screens, tables, diagrams, charts, video frames, short texts — give compressed
slots that keep more of a page and answer more document questions than today's recipe, with photos and
text questions unharmed? Everything else is held at the recorded fp32 control (`expQ/rebuild/P`): same
start model, same steps, same batch, same learning rate, same task mix. **The data is the one variable.**
A second part (arm T, behind an owner checkpoint) asks whether slots from a **frozen** compressor still
serve text questions.

**Read this before any number below.** Both finetune seeds (42, 43) start from **one** page-pretraining
run — the data shuffle of that run is fixed (`pisco/train.py:192`). So a gain here is *this run's*, and the
seed-to-seed floor quoted in the tables covers finetune noise only, never stage-2 run-to-run variation.
Judge accuracy = share of answers a Qwen3-8B rubric judge marks correct, in [0, 1]; **pt = .01**; answer
cap 512 tokens; 1,003,520-pixel pages; 4 pages per question. Compression rate throughout: **8 tokens per
slot, 107.7 slots per document page** (430.7 per question), photos 52.9, text 53.3.

**Status 2026-12-12 00:30.** Gate 0 is **read and passed in full**, so the campaign may train, and the new
stage 2 (arm D) **is training now** — 1 epoch, 159,353 rows, about 33 hours. No gate-1 or gate-2 number
exists yet; those two tables below are the shape they will be filled into. One side result is already
worth stating: the 2026-12-11 code merge changes nothing on this read path (see the identity row).

## Gate 0 — feasibility (does the new data run through the real collator, and is there room to improve?)

| check | n | number | bar | verdict |
|---|---|---|---|---|
| (a) the seven training sets exist, every row has a target, the real collator reads them (`dryrun.py`, job 196459) | 2,000 sampled rows per source + 4,000 mixed, of 159,353 | 0 rows without a target in every source and in the mixed pass; HEALTH OK | no row without a target | **PASS** |
| (b) training pages overlapping an eval page are dropped (`scripts/dedup/page_hash.py` v3, job 196450) | 300 planted copies | 295 / 300 re-encoded copies found | owner accepted the drop list 2026-12-11 (no stop on overlap) | **accepted** |
| (c) room to improve: today's control model's page word recall on the NEW page types vs its .777 on **held-out** dense PDF pages of the kind it trained on (job 196449) | 267 pages | pooled **.629**; scans .761 (60), charts .653 (60), tables .622 (60), app screens .541 (60), web pages .494 (27) | pooled ≤ .727 and below .727 on ≥ 3 of 5 types | **PASS** (4 of 5 types below) |
| (c-health) plumbing of that recall read | 5 pages | stride 8, non-empty text 5/5 | 5/5 | **PASS** |
| (d) 20-step plumbing smoke of the new stage-2 launcher (job 196713, COMPLETED 0:0, 25 min, homer-010) | 1,280 rows | config check 2 differences, **0 unexpected**; loss 2.102 → 1.673 (ce 1.731 → 1.377, kd .743 → .591), gradient norm ≈ 1.0; no NaN, no out-of-memory (34.2 GB of 120 GB); start-up task mix = the plan exactly | config check lists only the data change; loss finite; no NaN / OOM | **PASS** |
| (gate-1 known positive) recorded fp32 stage 2 − its control on held-out dense PDF pages | 100 pages | **+8.6 pt** [+4.9, +12.7], 68 pages up / 31 down, sign p .00026 | recover +8.6 ± 0.1 pt | **PASS** |
| (gate-1 null control) one recall file paired with itself | 100 and 267 pages | **+0.000** [0, 0] on both files | exactly 0.0 | **PASS** (weak by construction) |
| (gate-2 identity, new) the two control models re-read with today's code vs the recorded reads, house documents | 1,500 × 2 seeds | **1,500 / 1,500 identical answers at both seeds**; judge .6500 vs .6500 (seed 42), .6460 vs .6460 (seed 43) | first 100 answers identical | **PASS** (all 1,500, not 100) |

**What it means.** The new page types are exactly where today's model is weakest: it rebuilds 63 words in
100 of a new-type page against 78 of a held-out dense PDF page of the kind it was trained on, and the gap
is 5 pt or more on four of the five new types. So there is room for the new data to help. The reading
tools are sound: they recover a known +8.6-pt difference to the decimal. And the code merge of 2026-12-11
is inert on this path — two control models re-read after it reproduced all 3,000 recorded answers exactly,
so a number measured after the merge can be compared with one measured before it.
Note (not gating, stated for honesty): all 60 chart pages and 14 other pages of this recall set have a
near-identical page in the training sets, so new-type recall is reported, never used to decide. The
collator dry run sampled 2,000 rows per source, not all 159,353.

## Gate 1 — do the new slots keep more of a page? (before any finetune)

| model | set | n pages | page word recall ↑ | control recall ↑ | new − control (95% CI, pages up/down, sign p) | seed floor | health | verdict |
|---|---|---|---|---|---|---|---|---|
| — | eval gold pages (`mm_docqa_1500_1m`) | 360 | — | — | — (bar: ≥ +3 pt, CI above 0) | 1.9 pt | — | not read (needs arm D) |
| — | held-out dense PDF pages (guard) | 100 | — | .777 | — (broken only if ≤ −2 pt with the CI wholly below 0) | — | — | not read (needs arm D) |
| — | new page types (reported, never gating) | 267 | — | .629 | — | — | — | not read (needs arm D) |

## Gates 2 and 3 — do the new slots answer more questions?

| arm | seed | set | n pairs | judge accuracy ↑ | control ↑ | difference (95% CI, McNemar p) | finetune floor | uncompressed decoder ↑ on the same questions | compression rate | answers at the cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A (new stage 2 → finetune) | 42 | documents `mm_docqa_1500_1m` | 1,500 | — | **.6500** (re-read, today's code) | — (bar ≥ +3 pt, CI above 0) | 0.6 pt | .824 | 8 tok/slot, 107.7 slots/page | — | — | not read |
| A | 43 | documents | 1,500 | — | **.6460** (re-read, today's code) | — | 0.9 pt | .824 | same | — | — | not read |
| A | 42 / 43 | photos `mm_naturalqa_1500` (guard) | 1,500 | — | .686 / .679 (re-read running) | — (breaks if ≤ −1 pt, CI wholly below 0) | 1.5 / 3.3 pt | .707 | 52.9 slots | — | — | not read |
| A | 42 / 43 | text `text_mrqa_ood_1500` (guard) | 1,500 | — | .718 / .719 (re-read running) | — | 0.4 / 1.0 pt | .807 | 53.3 slots | — | — | not read |
| A | 42 / 43 | held-out documents (365 Q), held-out charts (500 Q) — never scored by anyone | 365 / 500 | — | control read running (jobs 196756 / 196757) | — (reported, decides nothing alone) | — | — | — | — | — | not read |
| T-full / T-frozen | 42 / 43 | text (MRQA, HotpotQA) | 1,500 | — | HotpotQA control read running | — (frozen − full ≥ −2 pt) | — | .807 on MRQA | — | — | — | behind the owner checkpoint |

The control numbers are **this campaign's own re-reads** with today's code, not the recorded ones. For the
house document set the two agree to four decimals and answer for answer (identity row above), so the
earlier worry that the 2026-12-11 merge would split the comparison in two is settled for that path.

## Two things that will be reported next to the headline (promised in advance)

1. **Scanned-document overlap.** 10,000 of the new training pages are scanned documents from the same
   collection family as part of the document eval questions; the page-image check only catches near-identical
   pages, not sibling pages of the same source document. The document result will be reported twice: all
   questions, and with those questions set aside.
2. **The gain belongs to the whole data bundle.** The new sets give every page a written description;
   today's control fell back from "describe" to "transcribe" on the rows that had none. So the realised task
   mix changes with the data. The control's realised task counts (its own log, job 194580) will be printed
   beside the new run's, and no claim will name the page types alone as the cause.
