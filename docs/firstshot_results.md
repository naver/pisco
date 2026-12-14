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
Compression rate throughout: **8 tokens per slot, 107.7 slots per document page** (430.7 per question),
photos 52.9, text 53.3.

**Status 2026-12-14 18:30.** Gate 0 is **read and passed in full**. The new stage 2 (**arm D**) **finished**
on 2026-12-13 — a full epoch, 159,296 rows, 32 hours on one A100, exit 0, health passed on every bar. The
three **gate-1** reads (does a slot keep more of a page?) were launched this wake and are the next number.
No gate-2 answer number exists yet: the two finetunes only start after gate 1 is read. Two side results
are complete: the 2026-12-11 code merge changes nothing on either read path, and the three question sets
nobody had scored now have their control and no-compression baselines.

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
| (gate-2 identity, no-compression path) the uncompressed decoder re-read of the first 100 document questions with today's code vs the recorded ceiling (job 196772) | 100 | judge **.7900 = .7900**; **100 / 100 judge verdicts identical**, 95 / 100 answer strings identical (5 greedy-generation jitters, none changed its verdict) | first 100 answers identical | **PASS on the verdicts** — the recorded ceiling (.824 / .707 / .807) stands, nothing regenerated |

**What it means.** The new page types are exactly where today's model is weakest: it rebuilds 63 words in
100 of a new-type page against 78 of a held-out dense PDF page of the kind it was trained on, and the gap
is 5 pt or more on four of the five new types. So there is room for the new data to help. The reading
tools are sound: they recover a known +8.6-pt difference to the decimal. The code merge of 2026-12-11 is
inert on **both** read paths, so a number measured after it may be compared with one measured before.
Note (not gating, stated for honesty): all 60 chart pages and 14 other pages of this recall set have a
near-identical page in the training sets, so new-type recall is reported, never used to decide. The
collator dry run sampled 2,000 rows per source, not all 159,353.

## Gate 1 — do the new slots keep more of a page? (before any finetune)

Reading now — jobs **198524** (bar set), **198525** (guard), **198526** (new page types), launched
2026-12-14. Each job holds **both** models on **one** node, because a page-recall read of the same model
on another node moves by up to 4 pt at n = 100 (campaign known-issues). So the control's recall is being
re-measured beside arm D's, not taken from its recorded file.

| model | set | n pages | page word recall ↑ | control recall ↑ | new − control (95% CI, pages up/down, sign p) | seed floor | health | verdict |
|---|---|---|---|---|---|---|---|---|
| arm D | eval gold pages (`mm_docqa_1500_1m`, 120 per source) | 360 | reading | recorded .697 (re-read beside it) | — (bar: ≥ +3 pt, CI above 0) | 1.9 pt | — | not read |
| arm D | held-out dense PDF pages (**guard**) | 100 | reading | recorded .777 (re-read beside it) | — (broken only if ≤ −2 pt with the CI wholly below 0) | — | — | not read |
| arm D | new page types (reported, never gating) | 267 | reading | recorded .629 (re-read beside it) | — | — | — | not read |

**Prediction on record (written before the cells, kept whatever happens):** ≥ +5 pt on the new page types,
about 0 on held-out dense PDF pages; the +3-pt bar on the eval gold pages is the one at risk, because
those pages are scans and slides and only part of the new data looks like them.

## Gates 2 and 3 — do the new slots answer more questions?

| arm | seed | set | n pairs | judge accuracy ↑ | control ↑ | difference (95% CI, McNemar p) | finetune floor | uncompressed decoder ↑ on the same questions | compression rate | answers at the cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A (new stage 2 → finetune) | 42 | documents `mm_docqa_1500_1m` | 1,500 | — | **.6500** (re-read, today's code) | — (bar ≥ +3 pt, CI above 0) | 0.6 pt | .824 | 8 tok/slot, 107.7 slots/page | — | — | not read |
| A | 43 | documents | 1,500 | — | **.6460** (re-read, today's code) | — | 0.9 pt | .824 | same | — | — | not read |
| A | 42 / 43 | photos `mm_naturalqa_1500` (guard) | 1,500 | — | **.6860 / .6793** (re-read = recorded) | — (breaks if ≤ −1 pt, CI wholly below 0) | 1.5 / 3.3 pt | .707 | 52.9 slots | — | — | not read |
| A | 42 / 43 | text `text_mrqa_ood_1500` (guard) | 1,500 | — | **.7180 / .7187** (re-read = recorded) | — | 0.4 / 1.0 pt | .807 | 53.3 slots | — | — | not read |
| A | 42 / 43 | **held-out documents**, never scored by anyone (job 196756 / 196757) | 365 | — | **.6301 / .6055** | — (reported, decides nothing alone) | — | **.7918** (job 196773) | — | 0 unparseable | COMPLETED 0:0 | baseline ready |
| A | 42 / 43 | **held-out charts**, never scored by anyone (job 196756 / 196757) | 500 | — | **.3340 / .3460** | — (a chart gain alone never turns a document miss into a pass) | — | **.5420** (job 196773) | — | 0 unparseable | COMPLETED 0:0 | baseline ready |
| T-full / T-frozen | 42 / 43 | HotpotQA `text_hotpotqa_1500`, **10 paragraphs per question** | 1,500 | — | re-reading at the right regime (jobs 198529 / 198530) | — (frozen − full ≥ −2 pt) | — | re-reading (job 198531) | 53.3 slots | — | — | behind the owner checkpoint |

The control numbers are **this campaign's own re-reads** with today's code, not the recorded ones. On all
three house sets, at both seeds, the two agree answer for answer and verdict for verdict, and on the
no-compression path all 100 probed verdicts agree, so the 2026-12-11 merge does not split the comparison.

**The two never-scored sets now have their floor and their ceiling.** On held-out documents today's model
reaches .630 / .606 where the uncompressed decoder reaches .792 — a 16-to-19-point gap, the same shape as
the house document set. On held-out **charts** the gap is far wider: .334 / .346 against .542. Charts are
the weakest thing these slots do, and a third of the new training rows are chart-like, so this is the set
where the new data has the most to prove.

**A regime mistake, corrected (owner, 2026-12-14).** The first HotpotQA reads used 4 paragraphs per
question. That set carries **10**, and every recorded HotpotQA number uses 10, so 4 cuts the paragraph
holding the answer: the uncompressed decoder scored .383 instead of its recorded .752, and the controls
.446 / .451. Those three files are **invalid regime, not a finding**; HotpotQA is being re-read at 10
paragraphs for both controls and for the uncompressed decoder, and every later HotpotQA read of this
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
