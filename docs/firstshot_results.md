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
cap 512 tokens; 1,003,520-pixel pages; 4 pages per question — **except HotpotQA, which carries 10
paragraphs per question and is read with 10** (owner, 2026-12-14; see "a regime mistake" below).
Page word recall = share of a page's reference words the model rebuilds from its slots alone.
Compression rate throughout: **8 tokens per slot, 107.7 slots per document page** (430.7 per question),
photos 52.9, text 53.3. The owner's "good enough" bar (2026-12-14), reporting only: compressed question
answering counts as *there* only within **2 pt** of the uncompressed decoder on the same questions.

**Status 2026-12-16 06:45.** Gate 0 **passed in full**. The new stage 2 (**arm D**) finished healthy on
2026-12-13. **Gate 1 is read, and it is a trade, not a clean win:** the new slots keep clearly more of
the pages the document evaluation actually uses (**+5.2 pt**, the bar was +3), they keep far more of an app
screen (+19.8 pt), and they keep clearly **less** of a dense PDF page (**−7.8 pt**, which breaks the guard)
and of a chart (−15.7 pt). **Both gate-2 finetunes are now trained and healthy** (jobs 199247 / 199248,
finished 2026-12-16 06:06 and 06:10, 1 epoch each, 0 NaN, loss beside the control's). Their six answer
reads are queued (jobs 199747 seed 42 / 199748 seed 43) and take about two hours each once a GPU frees.
**Nothing is decided for the owner yet: gate 2 is the decision, and no gate-2 answer has been scored.**

## Arm D — the new stage 2, as it ran

| check | bar | measured | verdict |
|---|---|---|---|
| rows seen | 159,296 = 1 epoch of the 159,353-row bundle (2,489 steps × 64) | 159,296, exit code 0, 31 h 57 m on one A100 | **PASS** |
| numerical health | no NaN | 0 NaN in 278 logged loss points | **PASS** |
| loss beside the control's | read beside, not a bar | last-10 mean **.856** vs the control's **.840**; whole-run mean .9327 vs .9296 | as expected |
| realised task mix (4 dataloader workers summed, 143,398 draws) | within 5 pt of the plan | text **.517** (plan .50) · image auto-encode **.208** (.20) · image continuation **.046** (.05) · describe **.137** (.15) · find **.092** (.10) | **PASS**, every task inside 1.7 pt |
| the control's own describe→transcribe fallback | expected to vanish, since every new row has a written description | control: describe **.096**, auto-encode **.283** (on PDF pages describe .071); arm D: describe **.137**, auto-encode **.208** (PDF pages .142) | as designed |

Derivation: `expQ/firstshot/gate1_tools/armD_health.txt` (job 196755, `expQ/firstshot/pt_fs_196755.out`).
The model is at `expQ/firstshot/D/model` and its `config.json` is byte-identical to the control's.

## Gate 0 — feasibility (does the new data run through the real collator, and is there room to improve?)

| check | n | number | bar | verdict |
|---|---|---|---|---|
| (a) the seven training sets exist, every row has a target, the real collator reads them (`dryrun.py`, job 196459) | 2,000 sampled rows per source + 4,000 mixed, of 159,353 | 0 rows without a target in every source and in the mixed pass; HEALTH OK | no row without a target | **PASS** |
| (b) training pages overlapping an eval page are dropped (`scripts/dedup/page_hash.py` v3, job 196450) | 300 planted copies | 295 / 300 re-encoded copies found | owner accepted the drop list 2026-12-11 (no stop on overlap) | **accepted** |
| (c) room to improve: today's control model's page word recall on the NEW page types vs its .777 on **held-out** dense PDF pages of the kind it trained on (job 196449) | 267 pages | pooled **.629**; scans .761 (60), charts .653 (60), tables .622 (60), app screens .541 (60), web pages .494 (27) | pooled ≤ .727 and below .727 on ≥ 3 of 5 types | **PASS** (4 of 5 types below) |
| (c-health) plumbing of that recall read | 5 pages | stride 8, non-empty text 5/5 | 5/5 | **PASS** |
| (d) 20-step plumbing smoke of the new stage-2 launcher (job 196713) | 1,280 rows | config check 2 differences, **0 unexpected**; loss 2.102 → 1.673; no NaN, no out-of-memory; start-up task mix = the plan | config check lists only the data change; loss finite; no NaN / OOM | **PASS** |
| (gate-1 known positive) recorded fp32 stage 2 − its control on held-out dense PDF pages | 100 pages | **+8.6 pt** [+4.9, +12.7], 68 pages up / 31 down, sign p .00026 | recover +8.6 ± 0.1 pt | **PASS** |
| (gate-1 null control) one recall file paired with itself | 100 and 267 pages | **+0.000** [0, 0] on both files | exactly 0.0 | **PASS** (weak by construction) |
| (gate-2 identity, compressed path) the two control models re-read with today's code vs the recorded reads, documents + photos + text (jobs 196714 / 196715) | 1,500 × 3 sets × 2 seeds = 9,000 answers | **every set 1,500 / 1,500 identical answers AND identical judge verdicts — 9,000 of each**; judge seed 42 .6500 / .6860 / .7180 and seed 43 .6460 / .6793 / .7187, each equal to the recorded value; 0 unparseable | first 100 answers identical | **PASS** |
| (gate-2 identity, no-compression path) the uncompressed decoder re-read of the first 100 document questions with today's code vs the recorded ceiling (job 196772) | 100 of the 1,500 document questions; the photos and text no-compression files were **not** re-read | judge **.7900 = .7900**; **100 / 100 judge verdicts identical**, 95 / 100 answer strings identical (5 greedy-generation jitters, none changed its verdict) | first 100 answers identical | **PASS on the verdicts, on documents only** — the recorded document ceiling .824 is used as measured; the photos .707 and text .807 ceilings are carried over untested and are marked *provisional* wherever they appear |

**What it means.** The new page types were exactly where today's model was weakest, so there was room for
the new data to help. The reading tools are sound: they recover a known +8.6-pt difference to the decimal
and give exactly 0.0 when a file is paired with itself. The code merge of 2026-12-11 is inert on **both**
read paths, so a number measured after it may be compared with one measured before. Not gating, stated for
honesty: all 60 chart pages and 14 other pages of the new-type recall set have a near-identical page in the
training sets. The collator dry run sampled 2,000 rows per source, not all 159,353.

## Gate 1 — do the new slots keep more of a page?   **READ 2026-12-15: bar PASSED, guard BROKEN**

Jobs **198524** (bar set), **198525** (guard), **198526** (new page types), all COMPLETED 0:0 on
2026-12-14/15, 100 % of pages rebuilt, slot stride 8 everywhere. Each job held **both** models on **one**
node, because the same model re-read on another node moves by up to 4 pt at n = 100 (campaign
known-issues). So the control's recall below is measured beside arm D's in the same job, not taken from
its recorded file.

| model | set | n pages | page word recall ↑ | control recall ↑ | arm D − control (95% CI, pages up/down, sign p) | seed floor | health | verdict |
|---|---|---|---|---|---|---|---|---|
| arm D | **eval gold pages** (`mm_docqa_1500_1m`, 120 per source) — **the bar set** | 360 | **.749** | .697 | **+5.2 pt** [+2.8, +7.6], 202 up / 121 down, p 7.7e-06 | 1.9 pt | 360/360, stride 8 | **PASS** (bar ≥ +3 pt, CI above 0) |
| — infovqa (infographics) | | 120 | .605 | .529 | **+7.6 pt** [+3.5, +12.0], 86 / 33, p 1.3e-06 | — | — | reported |
| — slidevqa (slides) | | 120 | .848 | .781 | **+6.8 pt** [+2.9, +10.7], 64 / 28, p 2.2e-04 | — | — | reported |
| — mpdocvqa (scanned documents) | | 120 | .793 | .782 | +1.1 pt [−3.2, +6.0], 52 / 60, p .51 | — | — | flat |
| arm D | **held-out dense PDF pages** — **the guard** | 100 | **.699** | .777 | **−7.8 pt** [−11.9, −3.6], 30 up / 69 down, p 1.1e-04 | — | 100/100, stride 8 | **GUARD BROKEN** (broken at ≤ −2 pt with the CI wholly below 0 — both true) |
| arm D | new page types (reported, never gating) | 267 | .666 | .629 | +3.7 pt [−0.4, +7.7], 118 / 101, p .28 | — | 267/267, stride 8 | reported |
| — app screens | | 60 | .740 | .541 | **+19.8 pt** [+10.8, +30.3], 31 / 5, p 1.3e-05 | — | — | reported |
| — scans | | 60 | .823 | .761 | +6.2 pt [−0.4, +13.7], 22 / 25, p .77 | — | — | reported |
| — rendered tables | | 60 | .682 | .622 | +6.0 pt [−1.7, +13.5], 35 / 23, p .15 | — | — | reported |
| — web pages | | 27 | .491 | .494 | −0.2 pt [−9.1, +8.6], 14 / 12, p .85 | — | — | reported |
| — charts | | 60 | .496 | .653 | **−15.7 pt** [−22.8, −8.7], 16 / 36, p 7.8e-03 | — | — | reported |

Files: `expQ/firstshot/gate1_tools/gate1_{docqa,heldout,newtypes}_d_minus_p.txt`.
One more number from the same read: on the eval gold pages the share of pages whose rebuilt text actually
contains the gold answer rises from **198 / 360 (55.0 %)** to **208 / 360 (57.8 %)**.

**Prediction on record, and it was wrong** (written before the cells, kept and marked as the law requires):
"≥ +5 pt on the new page types, about 0 on held-out dense PDF pages; the +3-pt bar on the eval gold pages
is the one at risk." The bar set — the one called at risk — **passed comfortably at +5.2 pt**. The new page
types pooled only **+3.7 pt** and not clearly above 0. And held-out dense PDF pages did **not** stay flat:
they lost **7.8 pt**. The direction of the whole gate was mis-predicted.

**What it means, in plain words.** The new data did not make the slots uniformly better. It moved what they
are good at. Pages that look like the new sources — infographics, slides, app screens — are rebuilt much
more completely. Pages the old recipe specialised in — dense PDF text pages, and charts — are rebuilt less
completely. Scanned documents, which both recipes saw, did not move. **Whether that trade is worth taking
is a question about answers, not about rebuilt words, and only gate 2 answers it.** The guard being broken
is a real warning: it says the new recipe gives something up, and the held-out document question set at
gate 2 is where that would show.

**Prediction for gate 2, written now, before the finetunes report:** house documents (infographics, slides,
scanned pages) gain; **held-out documents, which are dense PDF pages, gain less or lose**; charts do not
gain on recall evidence and may fall. The one that decides is house documents at both seeds.

## Gates 2 and 3 — do the new slots answer more questions?

**Trained, not yet scored.** The two first-shot finetunes are done: job **199247** (seed 42, COMPLETED
0:0 in 10 h 56 m) and **199248** (seed 43, 10 h 53 m), 28,000 rows = **1 epoch** each on one A100. They
differ from the recorded control finetunes `expQ/rebuild/ft_P_s42` / `ft_P_s43` in **one** setting: the
start model is the new stage 2 instead of the control stage 2 (the launcher's config check printed
"3 difference(s), **0 unexpected**", and the saved `config.json` of each new model differs from its
control's in exactly one key, the path of its own start model).

| finetune health check | bar | seed 42 | seed 43 | verdict |
|---|---|---|---|---|
| rows seen | 28,000 = 1 epoch (437 steps × 64) | 437 / 437, exit 0 | 437 / 437, exit 0 | **PASS** |
| numerical health | no NaN | 0 NaN in 63 logged loss points | 0 NaN in 63 | **PASS** |
| last-10 training loss, beside the control's | read beside, not a bar | **.3848** vs control .392 | **.3892** vs control .400 | as expected |
| settings that vary | only the start model | 3 differences, 0 unexpected | 3 differences, 0 unexpected | **PASS** |

**Reading them (queued).** Job **199747** (seed 42) and **199748** (seed 43) each read their model on all
six sets in one job, in this order: house documents, photos, held-out documents, held-out charts, text,
then HotpotQA at 10 paragraphs per question. Same wrapper, same answer cap, same page budget, same node
pool and the same eight code checksums as every control read above, so every set pairs file for file.

| arm | seed | set | n pairs | judge accuracy ↑ | control ↑ | difference (95% CI, McNemar p) | finetune floor | uncompressed decoder ↑ on the same questions | gap to uncompressed (pt) ↓, 2-pt bar | compression rate | answers at the cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A (new stage 2 → finetune) | 42 | documents `mm_docqa_1500_1m` | 1,500 | finetuning | **.6500** (re-read, today's code) | — (bar ≥ +3 pt, CI above 0) | 0.6 pt | .824 | control **17.4** — bar not met | 8 tok/slot, 107.7 slots/page | — | — | not read |
| A | 43 | documents | 1,500 | finetuning | **.6460** (re-read, today's code) | — | 0.9 pt | .824 | control **17.8** — bar not met | same | — | — | not read |
| A | 42 / 43 | photos `mm_naturalqa_1500` (guard) | 1,500 | finetuning | **.6860 / .6793** (re-read = recorded) | — (breaks if ≤ −1 pt, CI wholly below 0) | 1.5 / 3.3 pt | .7073 | control **2.1 / 2.8** — bar not met | 52.9 slots | — | — | not read |
| A | 42 / 43 | text `text_mrqa_ood_1500` (guard) | 1,500 | finetuning | **.7180 / .7187** (re-read = recorded) | — | 0.4 / 1.0 pt | .8067 | control **8.9 / 8.8** — bar not met | 53.3 slots | — | — | not read |
| A | 42 / 43 | **held-out documents**, never scored before (jobs 196756 / 196757) | 365 | finetuning | **.6301 / .6055** | — (reported, decides nothing alone) | — | **.7918** (job 196773) | control **16.2 / 18.6** — bar not met | 107.7 slots/page | 0 unparseable | COMPLETED 0:0 | baseline ready |
| A | 42 / 43 | **held-out charts**, never scored before (jobs 196756 / 196757) | 500 | finetuning | **.3340 / .3460** | — (a chart gain alone never turns a document miss into a pass) | — | **.5420** (job 196773) | control **20.8 / 19.6** — bar not met | 107.7 slots/page | 0 unparseable | COMPLETED 0:0 | baseline ready |
| control / ceiling | 42 / 43 | HotpotQA `text_hotpotqa_1500`, **10 paragraphs per question** (jobs 198529 / 198530 / 198531) | 1,500 | — | **.6027 / .6087** | uncompressed − control s42 **+20.9 pt** [+18.3, +23.7], McNemar p 0.000, 396 base-only vs 82 control-only | — | **.8120** | control **20.9 / 20.3** — bar not met | 53.3 slots | 0 unparseable, 0 exceeds | COMPLETED 0:0 | baseline ready; HotpotQA registers a large known gap |

The control numbers are **this campaign's own re-reads** with today's code, not the recorded ones. On all
three house sets, at both seeds, the two agree answer for answer and verdict for verdict, and on the
no-compression path all 100 probed verdicts agree, so the 2026-12-11 merge does not split the comparison.

**Where compression stands today against the owner's 2-pt bar.** Nowhere near it except on photos. Today's
control sits 17.4 pt below the uncompressed decoder on house documents, 16.2 pt on held-out documents,
20.9 pt on HotpotQA, 20.8 pt on charts — and 2.1 pt on photos, the only set within shouting distance. The
+3-pt bar this campaign is trying to clear would close about one sixth of the document gap.

**Charts: the weakest set, and the new data gives charts little weight.** .334 / .346 is the lowest score
of any set scored here and sits 20.8 pt below the uncompressed decoder. Against that, charts with captions
are **9,674 of the 159,353 new rows = 6.1 %**; counting every chart-like page type (charts + rendered
tables 3,500 + diagrams 2,246 + infographics 2,118) gives **17,538 = 11.0 %**. (The "a third" figure in the
campaign law means something different: **31.0 %** of the rows come from sources the control never saw —
new page types 24,700 + charts 9,674 + navigation frames 5,000 + short texts 10,000 = 49,374. Charts are
one fifth of that third. Correction of an earlier reading of this line: those rows are **not** all without
a deciding evaluation set — 12,118 of them, the 10,000 scans and the 2,118 infographics, are exactly the
sources of the gate-1 bar set and of the document question set. The rows with no deciding set are the
other ~37,000: charts, app screens, rendered tables, diagrams, web pages, navigation frames, short texts.) Gate 1 now adds that
chart *recall* actually fell 15.7 pt. So no chart gain should be expected from this round.

**A regime mistake, corrected and closed (owner, 2026-12-14).** The first HotpotQA reads used 4 paragraphs
per question. That set carries **10**, so 4 cuts the paragraph holding the answer: the uncompressed decoder
scored .383 instead of .812, and the controls .446 / .451. Those three files are **invalid regime, not a
finding**. The re-reads at 10 paragraphs are in the table above and every later HotpotQA read of this
campaign uses 10. The held-out document and chart sets really do carry 4 pages per question and are right
as read.

## Two things reported next to the headline (promised in advance)

1. **Scanned-document overlap.** 10,000 of the new training pages are scanned documents from the same
   collection family as part of the document eval questions; the page-image check only catches near-identical
   pages, not sibling pages of the same source document. The document result will be reported twice: all
   questions, and with those questions set aside.
2. **The gain belongs to the whole data bundle, not to the page types alone.** The new sets give every page
   a written description, so the "describe" task actually ran at its planned share (.137) where the control
   fell back to transcription (.096, and only .071 on PDF pages) and auto-encoded more instead (.283 vs
   .208). Both realised mixes are printed in the arm-D table above. No claim here will name the new page
   types as the sole cause.
