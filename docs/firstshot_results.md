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

**Status 2026-12-18 14:30 — CAMPAIGN COMPLETE AND CLOSED. BOTH PARTS OF THE OWNER'S QUESTION ARE
ANSWERED, and both answers are no.** Every gate is read at both seeds; no cell is left to run; ≈ 116 of the
140 authorised GPU-hours were spent.
Gate 0 passed in full. The new stage 2 (**arm D**) finished healthy. **Gate 1 passed its bar**: the new
slots rebuild the pages the document evaluation uses **+5.2 pt** more completely. **Gate 2, the gate that
decides part 1, FAILS**: the two finetunes started from that stage 2 answer document questions **−0.9 pt**
(seed 42) and **0.0 pt** (seed 43) against their controls, where the bar was **+3 pt with the interval
above 0 at both seeds**. Photos and the main text set are unchanged, so nothing was broken; HotpotQA loses
about 2.4 pt at both seeds. **The finding worth keeping is why**: rebuilding a page better and answering a
question about it better are not the same thing, and this round separates them for the first time with
both known-positive controls in place (below, "the headline"). **Part 2 (arm T, a FROZEN compressor) is
read at BOTH seeds and FAILS too**: with the compressor frozen, multi-hop HotpotQA answers lose **4.6 pt**
(seed 42) and **4.5 pt** (seed 43) against the identical finetune that let the compressor keep learning,
both intervals wholly below 0 against a bar of ≥ −2 pt; single-passage MRQA loses **2.3 pt** at seed 42 and
**1.2 pt** at seed 43 (n 1,500 paired per set per seed). What freezing costs is concentrated, at both
seeds, in the questions that need two passages joined (**−5.7 pt**) and is absent in those that do not
(**−0.3 / +0.3 pt**). Freezing does train 21 % faster; that is what those points buy.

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

**Prediction for gate 2, written before the finetunes reported, and how it came out.** It said: house
documents gain; held-out documents (dense PDF pages) gain less or lose; charts do not gain. **Half right.**
Held-out documents did come out below house documents (−3.0 / −0.3 pt against −0.9 / 0.0 pt), and the
direction of the recall trade carried into the answers. But **house documents did not gain at all**, so the
prediction's main clause is wrong and is kept here marked. Charts were predicted not to gain and gained
slightly (+3.2 pt at seed 42, +1.4 pt at seed 43) — also wrong, in the harmless direction.

## Gate 2 — do the new slots answer more questions?   **READ 2026-12-16: FAIL at both seeds**

Jobs **199747** (seed 42) and **199748** (seed 43), each reading its model on all six sets in **one** job,
COMPLETED 0:0 in 1 h 46 m and 1 h 47 m on homer-018. Same wrapper, answer cap, page budget, node pool and
the same eight code checksums as every control read, so every set pairs file for file with its control.

**Health, both jobs:** every row judged on every set (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500),
`judge_unparseable` **0** on all twelve files, **0** `exceeds` in either log, and at most 2 of 1,500
answers longer than 1,200 characters (**≤ 0.13 %** anywhere near the 512-token cap; the bar is 5 %). The
answers are short — 10 to 36 characters on average per set — so the cap is not shaping any score here.

**Blocking known positive, recovered:** on the same 1,500 document questions the uncompressed decoder
beats the control by **+17.4 pt** [+15.1, +19.7], McNemar p 0.000 (bar ≥ +10 pt). The pairing registers
real differences, so this gate decides.

| arm | seed | set | n pairs | judge accuracy ↑ | control ↑ | arm A − control (95 % CI, McNemar p) | finetune floor | uncompressed decoder ↑ on the same questions | gap to uncompressed (pt) ↓, 2-pt bar | compression rate | answers at the cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 42 | **documents** `mm_docqa_1500_1m` — **the gate** | 1,500 | .6407 | .6500 | **−0.9 pt** [−2.9, +1.0], p .391 | 0.6 pt | .8240 | **18.3** — bar not met | 8 tok/slot, 107.7 slots/page | 0 / 1,500 | 0 unparseable, 0 exceeds | **MISS** (bar ≥ +3 pt, CI above 0) |
| A | 43 | **documents** — **the gate** | 1,500 | .6460 | .6460 | **0.0 pt** [−1.9, +2.0], p 1.000, 115 won / 115 lost | 0.9 pt | .8240 | **17.8** — bar not met | same | 0 / 1,500 | 0 unparseable, 0 exceeds | **MISS** |
| A | 42 | photos `mm_naturalqa_1500` (guard) | 1,500 | .6913 | .6860 | +0.5 pt [−1.1, +2.2], p .596 | 1.5 pt | .7073 *(provisional)* | 1.6 — **bar met** | 52.9 slots | 2 / 1,500 | 0 unparseable | guard **holds** |
| A | 43 | photos (guard) | 1,500 | .6813 | .6793 | +0.2 pt [−1.6, +1.9], p .881 | 3.3 pt | .7073 *(provisional)* | 2.6 — bar not met | 52.9 slots | 0 / 1,500 | 0 unparseable | guard **holds** |
| A | 42 | text `text_mrqa_ood_1500` (guard) | 1,500 | .7120 | .7180 | −0.6 pt [−2.3, +1.1], p .569 | 0.4 pt | .8067 *(provisional)* | 9.5 — bar not met | 53.3 slots | 0 / 1,500 | 0 unparseable | guard **holds** |
| A | 43 | text (guard) | 1,500 | .7147 | .7187 | −0.4 pt [−2.1, +1.2], p .693 | 1.0 pt | .8067 *(provisional)* | 9.2 — bar not met | 53.3 slots | 1 / 1,500 | 0 unparseable | guard **holds** |
| A | 42 | held-out documents `heldout_docs_1m` (reported) | 365 | .6000 | .6301 | −3.0 pt [−7.4, +1.6], p .242 | — | .7918 | 19.2 — bar not met | 107.7 slots/page | 0 / 365 | 0 unparseable | reported |
| A | 43 | held-out documents (reported) | 365 | .6027 | .6055 | −0.3 pt [−4.7, +3.8], p 1.000 | — | .7918 | 18.9 — bar not met | 107.7 slots/page | 0 / 365 | 0 unparseable | reported |
| A | 42 | held-out charts `heldout_charts_1m` (reported) | 500 | .3660 | .3340 | **+3.2 pt** [+0.6, +5.8], p .020 | — | .5420 | 17.6 — bar not met | 107.7 slots/page | 0 / 500 | 0 unparseable | reported |
| A | 43 | held-out charts (reported) | 500 | .3600 | .3460 | +1.4 pt [−1.4, +4.2], p .427 | — | .5420 | 18.2 — bar not met | 107.7 slots/page | 0 / 500 | 0 unparseable | reported |
| A | 42 | HotpotQA `text_hotpotqa_1500`, 10 paragraphs/question | 1,500 | .5780 | .6027 | **−2.5 pt** [−4.3, −0.7], p .013 | — | .8120 | 23.4 — bar not met | 53.3 slots | 0 / 1,500 | 0 unparseable | **loses** |
| A | 43 | HotpotQA, 10 paragraphs/question | 1,500 | .5847 | .6087 | **−2.4 pt** [−4.2, −0.6], p .011 | — | .8120 | 22.7 — bar not met | 53.3 slots | 0 / 1,500 | 0 unparseable | **loses** |

**Verdict: gate 2 FAILS.** The bar was documents ≥ +3 pt with the interval above 0 **at both seeds**;
measured −0.9 and 0.0. The law's fallback reading, PARTIAL (*wider coverage, no document gain*), is not
available either: it requires held-out charts ≥ +3 pt with the interval above 0 at **both** seeds and no
guard broken — charts clear it at seed 42 (+3.2) but not at seed 43 (+1.4), and HotpotQA, a text set,
loses with its interval wholly below 0 at both seeds. The two named guards, photos and MRQA text, hold.

**The second cut the law required** (`expQ/firstshot/gate2_tools/cut_overlap.txt`). Setting aside the
document questions whose gold page has a near-identical page among the finetune's training pages — 5 of
1,500 house questions, 4 of 365 held-out questions — moves every difference by **at most 0.3 pt**: house
documents −0.9 → −0.9 (seed 42) and 0.0 → −0.1 (seed 43). Page overlap explains nothing here.

## The headline — better page rebuilding did not become better answers

This is what the round actually bought, and it is worth more than the failed gate. Gate 1 measured the new
slots rebuilding **+5.2 pt** more of the very pages the document questions are asked about. Gate 2
measures no answer gain on those questions. The two yardsticks come apart. Joining the two reads question
by question (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`, zero GPU, stdlib only):

| the 360 gold pages gate 1 scored | n pairs | arm A − control, judge accuracy (95 % CI, McNemar p), seed 42 | seed 43 |
|---|---|---|---|
| **pages the new slots rebuild BETTER** (recall up) | 202 | −0.5 pt [−5.9, +5.0], p 1.000 | +3.0 pt [−2.0, +7.9], p .345 |
| pages the new slots rebuild WORSE (recall down) | 121 | −10.7 pt [−18.2, −4.1], p .007 | −0.8 pt [−7.4, +5.0], p 1.000 |
| all 360 scored pages | 360 | −4.2 pt [−8.1, −0.3], p .053 | +0.8 pt [−3.1, +4.4], p .775 |
| the other 1,140 document questions (no recall read) | 1,140 | +0.1 pt [−2.2, +2.5], p 1.000 | −0.3 pt [−2.4, +2.2], p .882 |

This is a metric this campaign built, so the law requires it to recover a known positive before it says
anything. **Two do, on exactly these 360 questions:**

| known positive the split must recover | n | measured | reading |
|---|---|---|---|
| the uncompressed decoder − the control, paired per question | 360 | **+15.6 pt** [+10.8, +20.3] | the subset registers real differences |
| inside the control model alone: pages it rebuilds best − pages it rebuilds worst (median split of its own page word recall) | 180 vs 180 | **+11.7 pt** [+2.2, +21.7] bootstrap 95 % CI, label-permutation p **.027** | page recall does predict answerability |
| the same control without any split: correlation between the control's page word recall and its answer being right | 360 | **r = +0.145**, permutation p **.0025** | same conclusion, no threshold chosen by hand |

The two halves of the median split are *different questions*, so no paired per-question test exists for
it; that is why it carries a two-sample interval and a permutation p, and why the split-free correlation
over all 360 is reported beside it (both added 2026-12-16 after a read-only check asked for an interval).

**What both seeds support, and only that:** on the 202 pages whose rebuilding improved, the answer
difference is −0.5 and +3.0 pt, the interval straddling 0 at both seeds. At n 202 the interval is about
±5 pt, so a gain of 2–3 pt could still be hiding; what is excluded is a gain of the size the recall gain
would suggest. The −10.7 pt on worse-rebuilt pages at seed 42 is **one seed only** (seed 43 gives −0.8)
and is not claimed as a result.

**In plain words.** The compressed slots now carry more of a page's words, and they still answer no more
questions about it. Writing more of the page into the slots is not the bottleneck. Whatever limits
compressed document question answering — 17 to 19 pt below reading the page uncompressed — is not how much
text survives compression, so it will not be fixed by feeding the page-pretraining stage better or broader
page images. That closes the cheapest remaining hypothesis about the training data, which is exactly what
the owner bought with this one shot.

## Where compression stands against the owner's 2-pt bar

Unchanged by this round, and the new chain does not change it. Gap to the uncompressed decoder on the same
questions, arm A seed 42 / 43: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**,
HotpotQA **23.4 / 22.7**, charts **17.6 / 18.2**, text **9.5 / 9.2** — and photos **1.6 / 2.6**, the only
set at or near the bar (photos and text ceilings are *provisional*: those two no-compression files were
never re-read with today's code; the document ceiling was, on 100 rows, verdict for verdict).

Arm T narrows two of those gaps and freezing widens them again (same 1,500 questions, same judge):
MRQA **7.2 / 8.2 pt** for T-full (seeds 42 / 43) against **9.5 / 9.4 pt** for the frozen twin; HotpotQA
**13.7 / 13.6 pt** for T-full against **18.3 / 18.1 pt** frozen. Nothing in this campaign reaches the 2-pt
bar except photos.

## Gate 3 / arm T — READ AT BOTH SEEDS: **a frozen compressor costs text accuracy. GATE 3 FAILS.** (2026-12-18)

Arm T asks the second half of the campaign's question: do slots from a **frozen** compressor still serve a
task that compressor was never finetuned on (text questions)? The owner's answer at the checkpoint was
**yes** (REQUEST 2026-12-16 20:14). The law runs it in two steps. Both have now answered.

**Step 1 — was there anything to transfer?** Before comparing a frozen compressor with a trained one,
the extra text training rows have to change something. Step 1 trains the *un*frozen version (T-full) and
asks whether it beats arm A, the same finetune without those rows. **It does, at both seeds, carried by
HotpotQA.**

| arm | seed | question set | n pairs | judge accuracy ↑ (%, full system) | baseline = arm A ↑ (%) | difference (pt, 95% CI, McNemar p) | uncompressed decoder ↑ (%) same questions | gap to uncompressed (pt) | answers over 1,200 characters ↓ | health |
|---|---|---|---|---|---|---|---|---|---|---|
| T-full | 42 | MRQA out-of-domain, 4 passages | 1,500 | **73.5** | 71.2 | **+2.3** [+0.6, +3.9] p .014 (107 win / 73 lose) | 80.7 | 7.2 | 0.00 % | PASS |
| T-full | 42 | HotpotQA, 10 paragraphs | 1,500 | **67.5** | 57.8 | **+9.7** [+7.6, +11.7] p .000 (204 win / 59 lose) | 81.2 | 13.7 | 0.07 % | PASS |
| T-full | 43 | MRQA out-of-domain, 4 passages | 1,500 | **72.5** | 71.5 | +1.0 [−0.7, +2.7] p .284 (93 win / 78 lose) | 80.7 | 8.2 | 0.07 % | PASS |
| T-full | 43 | HotpotQA, 10 paragraphs | 1,500 | **67.6** | 58.5 | **+9.1** [+6.9, +11.2] p .000 (202 win / 65 lose) | 81.2 | 13.6 | 0.00 % | PASS |

The law's precondition is "above 0 with its interval above 0 on MRQA **or** HotpotQA" — met at both seeds
(at seed 43 by HotpotQA alone; MRQA's +1.0 pt interval straddles 0). **The known positive is recovered at
both seeds**, so the pairing registers real differences: the uncompressed decoder is **+7.2 pt** above
T-full at seed 42 and **+8.2 pt [+6.1, +10.3]** at seed 43 on the same 1,500 MRQA questions (bar ≥ +5 pt).

**Two changes sit inside that gain, not one.** T-full differs from arm A in the two ways the law declares:
4,000 text-question training rows added (28,000 → 32,000 rows = 1 epoch either way) **and** the training
text-chunk limit raised from 256 to 1,024 tokens, which stops a 1,126-token passage being silently cut.
Both arms of gate 3 carry both changes, so gate 3 itself is unaffected; nothing here says which of the two
bought the +9 pt on HotpotQA. Reported, not claimed apart.

### The gate-3 answer: freezing costs text accuracy

**Bar (set before the cells ran): T-frozen − T-full ≥ −2 pt on MRQA *and* on HotpotQA, with no interval
wholly below 0, at both seeds.** Seed 42 misses on both sets, with both intervals wholly below 0. Seed 43
misses on HotpotQA by the same margin (−4.5 pt, interval wholly below 0) and lands inside the bar on MRQA
(−1.2 pt, interval straddling 0). A pass needed **both sets at both seeds**: HotpotQA fails at both.
The paired tables behind every row: `expQ/firstshot/gate3_tools/gate3_frozen_minus_full.txt`.

| comparison | seed | question set | n pairs | T-frozen judge accuracy ↑ (%) | T-full judge accuracy ↑ (%) | difference (pt, 95% CI, McNemar p) | bar | verdict |
|---|---|---|---|---|---|---|---|---|
| frozen vs trained compressor | 42 | MRQA out-of-domain, 4 passages | 1,500 | 71.1 | 73.5 | **−2.3** [−3.9, −0.8] p .004 (54 win / 89 lose) | ≥ −2 pt, interval not wholly below 0 | **MISS** |
| frozen vs trained compressor | 42 | HotpotQA, 10 paragraphs | 1,500 | 62.9 | 67.5 | **−4.6** [−6.3, −2.8] p .000 (61 win / 130 lose) | ≥ −2 pt, interval not wholly below 0 | **MISS** |
| frozen vs trained compressor | 43 | MRQA out-of-domain, 4 passages | 1,500 | 71.3 | 72.5 | −1.2 [−2.7, +0.3] p .148 (60 win / 78 lose) | ≥ −2 pt, interval not wholly below 0 | **inside the bar at this seed** |
| frozen vs trained compressor | 43 | HotpotQA, 10 paragraphs | 1,500 | 63.1 | 67.6 | **−4.5** [−6.3, −2.6] p .000 (66 win / 133 lose) | ≥ −2 pt, interval not wholly below 0 | **MISS** |

**What it means in plain words.** The compressor that produced the slots was already finetuned on question
answering before arm T started — the untested case the earlier freeze campaign could not reach. Even so,
letting it keep learning during this finetune is worth about **1 to 2 pt on single-passage text questions
and about 4.5 pt on multi-hop questions**. Freezing is not free here. The loss is concentrated where the
task is hardest, and **that split replicates at both seeds almost exactly**: on HotpotQA the frozen twin
loses **−5.7 pt** [−7.9, −3.5] p .000 on the 1,197 "bridge" questions (two paragraphs must be joined) at
*both* seeds, against **−0.3 pt** (seed 42) and **+0.3 pt** [−2.3, +3.0] p 1.000 (seed 43) on the 303
"comparison" questions, which need no joining. Single-passage MRQA is the mild case: −2.3 pt at seed 42,
−1.2 pt at seed 43. **Reading it as one sentence: a frozen compressor still writes slots a decoder can
answer single-passage questions from; what it stops supplying is whatever lets the decoder join two
passages.**

**Gap to the uncompressed decoder** (the owner's "good enough" bar is within 2 pt): T-frozen sits
**9.5 pt** (seed 42) / **9.4 pt** (seed 43) below on MRQA and **18.3 / 18.1 pt** below on HotpotQA, against
T-full's 7.2 / 8.2 and 13.7 / 13.6 — freezing widens the gap on both sets at both seeds.

### The frozen runs themselves are clean

| run | steps / rows / epochs | exit | NaN in logged loss | out-of-memory, traceback | config check | last-10 training loss (vs its control finetune, health only) | final held-out eval loss / Rouge-L ↑ | GPU-h |
|---|---|---|---|---|---|---|---|---|
| T-frozen seed 42 (200696) | 499 / 499 = 31,936 rows = 1 epoch | 0 | 0 of 69 | 0, 0 | 7 differences, **0 unexpected** | .365 vs .392 | .580 / .753 | 9.4 |
| T-full seed 43 (200697) | 499 / 499 = 31,936 rows = 1 epoch | 0 | 0 of 69 | 0, 0 | 6 differences, **0 unexpected** | .368 vs .400 | .568 / .748 | 11.9 |
| T-frozen seed 43 (201138) | 499 / 499 = 31,936 rows = 1 epoch | 0 | 0 of 69 | 0, 0 | 7 differences, **0 unexpected** | .368 vs .400 | .554 / .732 | 9.5 |

**The freeze is proven, not assumed, at both seeds** (the law's extra health bar for the frozen arm).
Three independent checks on each frozen run: the log prints `freeze_compressor=True: froze 506 compressor
+ connector tensors`; the run reports **compressor trainable parameters 0** of 155,978,240 total (every
trainable weight is in the decoder); and both saved weight files are **bit-identical to the start model** —
seed 42 `compressor_state.pt` md5 `a5c6bb02…` / `connector.pt` `6b8d9d23…` against `init_T_s42`, seed 43
`1843e73a…` / `f3bc774d…` against `init_T_s43` (2 of 2 files each). The *unfrozen* twins' connectors have
different md5s (`f39807f0…`, `279d2fa7…`), so the check discriminates. Movement in compressor and connector
is therefore exactly **0.0 %**, and the decoder did train (loss .519 → .365 at seed 42, gradient norms
.03–.09 throughout). The per-module movement report the law also names was run as two zero-GPU CPU cells
(201185 / 201186) and **agrees at both seeds**: in all five frozen groups (compressor LoRA-A, LoRA-B,
token adapter; connector linears, connector norm gain) **0.0 % of entries changed and 0.0000 of the norm
moved**, while the decoder's LoRA-A changed 83.3 % of its entries (0.0078 of its norm) and LoRA-B 83.2 %
(0.0738). Only the decoder adapter trained.

**Freezing is 21 % cheaper to train**: 9 h 23 m and 9 h 27 m against 11 h 54 m for the identical number of
rows, because no gradient flows back through the compressor. Operational note, not a gate — and the 2-to-5
pt it costs on text is what that saving buys.

**Health of the reads.** Jobs 200477 / 201139 / 201140 / 201184: COMPLETED exit 0, 52–57 min each,
**1,500 / 1,500 rows judged on both sets**, judge parse failures **0**, zero "exceeds" lines in the log, at
most 1 of 1,500 answers over 1,200 characters (≤ 0.07 % against a 5 % bar). Every read used the same launch
line and the same eval-code checksums, so the files pair question by question.

**A curiosity worth one line, not a claim:** on MRQA the string-overlap scores move the other way (ANLS
.487 for T-full against .558 for arm A) while the judge moves up. T-full writes longer, more sentence-like
answers; the judge reads them as correct, a character-overlap metric does not. This is why the campaign
decides on the judge and not on ANLS or exact match.

**Why there is no judge-scored preview at step 100.** The campaign's reporting rule asks for a preview read
of a finetune past step 100. Arm T's step-100 checkpoint is kept (`expQ/firstshot/ft_Tfull_s42_step100/`;
the Trainer deletes it at step 300, so its model files were copied out before then), but a judge score read
from it would have nothing to pair with: arm A, the baseline of this comparison, kept only its step-400 and
step-437 checkpoints, so a step-100 arm-T score could only be set beside a fully trained arm-A score — less
training on one side, exactly the confound the campaign's own notes warn about. The matched mid-run check
that *is* available is free: the two training-loss curves at the same number of rows seen.

**The checks the law demands before any arm-T GPU hour were done and clean.** The resolved training config
differs from the reference finetune in 6 keys for T-full and 7 for T-frozen, all of them this arm's
declared factors and nothing else (jobs 200368-200371, `config_check.py`, "0 unexpected"). The prompt-length
pre-check — would letting a text chunk reach 1,024 tokens push any row's decoder prompt over the 1,024
limit, which raises an error mid-finetune? — ran on all 32,000 rows: longest prompt **658** tokens, 99th
percentile 617, **0 rows over** (job 200381), so no limit had to be raised. Both hybrid start models were
built and checksum-checked (jobs 200373 / 200382: 696 of 696 keys swapped, 0 shape mismatches, decoder
tensors differ from the source finetune as intended). The launcher is arm A's finetune launcher with only
the declared changes, and every shared training and eval file has the same checksum as arm A's cells.

**Arm T's budget: 55 GPU-h authorised, 47.4 measured as spent and nothing committed** — two smokes 1.0
(0.57 + 0.47), four finetunes 42.7 (11.9 + 9.4 + 11.9 + 9.5), four reads 3.6 (0.90 + 0.92 + 0.96 + 0.86);
the two module-move cells cost no GPU. Round 1 spent ≈ 69 of its own 85, so the campaign closes at
**≈ 116 of its 140 GPU-h**.


## Two things reported next to the headline (promised in advance)

1. **Scanned-document overlap — done, and it changes nothing.** The 5 house-document and 4 held-out
   document questions whose page has a near-identical page in the finetune's training pages are set aside
   above; every difference moves by at most 0.3 pt. Both chains train on those same rows, so the cut was
   always a robustness check rather than a correction.
2. **The gain belongs to the whole data bundle, not to the page types alone.** The new sets give every page
   a written description, so the "describe" task actually ran at its planned share (.137) where the control
   fell back to transcription (.096, and only .071 on PDF pages) and auto-encoded more instead (.283 vs
   .208). Both realised mixes are printed in the arm-D table above. No claim here names the new page types
   as the sole cause of the recall movement — and no claim needs to, since the recall movement bought no
   answers.
