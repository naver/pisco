# Stage-2 rebuild — results (campaign rebuild)

Rewritten whenever a gate decides. Law: `campaign_rebuild/CAMPAIGN.md`. Live state: `campaign_rebuild/STATE.md`.

**Question:** can a rebuilt stage 2 (pretraining on page images) teach the image slots to keep the page's words?
Arms: K = control (today's recipe, seed 43), S = larger share of page transcription on document pages, W = transcription
of a random window of long pages, P = fp32 trainable weights (lr 3e-5 held), L = finetune with the judged-wrong teacher
labels removed. R2 = the recorded stage 2 every arm starts from; R = its recorded finetunes (s42 / s43).

**Final (2026-12-04, campaign closed): no arm is adopted; one is passed on as a candidate.** Training the stage-2
adapters in fp32 (P) and then finetuning as usual answers more document questions than the same finetune of the
control at both finetune seeds: +3.3 pt at seed 42 (p .003, clears the +3-pt bar) and +2.1 pt at seed 43 (p .049,
under the bar), 1,500 paired questions each. Text holds (−0.5, +0.5). Photos gain over the control (+2.2, +2.7), but
against the recorded finetunes R only +0.7 / −0.6: the control itself lost photos. The owner's verdict (2026-12-04
16:38, option A): P is "consistent with a gain of about 2-3 pt on documents and photos, not confirmed at the bar";
it goes to the pisco chats as a candidate for the next stage-2 recipe (hand-off 227024), nothing switched on.
S, W and L are closed with no pass (owner accepted S's and L's closing, 2026-12-03 17:56). 223.5 GPU-h, 52 runs.

## Gate 1 — do the slots keep the page's words? (read 2026-12-02)

Metric: page word recall ↑ in [0, 1] = share of the words of the page's uncompressed transcription found in the text the
model rebuilds from the page's slots alone (`scripts/longdoc/mem_recall.py`, plain `<AE>` prompt, greedy, 768 new
tokens), paired per page by `scripts/longdoc/recall_pair.py` (bootstrap 95% CI, sign test on pages that moved). All
models of one set were read in ONE job on one node (homer-013). Compression rate: 8 visual tokens per slot; dense pages
116-123 slots per page (mean 119.9), eval gold pages 27-123 (mean 108.7). Bar: change − K ≥ +3 pt with the CI above 0
and above the seed floor, on held-out dense pages AND on eval pages.

| arm | model | set | n pages | recall ↑ | K (control) recall ↑ | change − K (95% CI, pages up / down, sign p) | seed floor \|K − R2\| | text-layer ceiling | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| S transcription share | `expQ/rebuild/S/model` | held-out dense (job 194826) | 100 | .714 | .691 | +2.3 pt [−2.5, +6.9], 64 / 34, p .003 | 0.1 pt | .983 | 100 rows, stride 8 | under the bar |
| S | idem | eval gold pages (194828) | 360 | .698 | .683 | +1.6 pt [−0.6, +3.7], 175 / 146, p .12 | 1.9 pt | — | 360 rows | under the bar, inside the floor |
| S | idem | dense100 (194827) | 100 | .712 | .732 | −1.9 pt [−6.0, +2.2], 58 / 41, p .11 | 1.7 pt | .974 | 100 rows | — |
| **S verdict** | | | | | | | | | | **closed: fails both sets, no finetune** |
| P fp32 weights | `expQ/rebuild/P/model` | held-out dense | 100 | **.777** | .691 | **+8.6 pt [+4.9, +12.7]**, 68 / 31, p .0003 | 0.1 pt | .983 | 100 rows | pass on this set |
| P | idem | eval gold pages | 360 | .697 | .683 | +1.5 pt [−1.0, +3.9], 179 / 141, p .038 | 1.9 pt | — | 360 rows | under the bar, inside the floor |
| P | idem | dense100 | 100 | .791 | .732 | +5.9 pt [+2.9, +8.8], 79 / 18, p 3e-10 | 1.7 pt | .974 | 100 rows | above the floor |
| **P verdict** | | | | | | | | | | **one set of two: the owner released gate 2 (2026-12-02 21:08)** |
| W window targets (guard) | `expQ/rebuild/W/model` | held-out dense | 100 | .708 | .691 | +1.7 pt [−2.3, +5.6], 53 / 47, p .62 | 0.1 pt | .983 | 100 rows | guard held |
| W | idem | eval gold pages | 360 | .676 | .683 | −0.6 pt [−2.7, +1.3], 171 / 141, p .10 | 1.9 pt | — | 360 rows | guard held |
| W | idem | dense100 | 100 | .691 | .732 | −4.0 pt [−7.4, −0.5], 42 / 58, p .13 | 1.7 pt | .974 | 100 rows | **guard broken** (below K by more than the floor) |

Seed floor and readout noise: K − R2 = +0.1 pt [−3.9, +4.4] (held-out dense), +1.7 pt [−2.3, +5.4] (dense100) and
+1.9 pt [−0.3, +4.0], 171 / 144 pages, p .14 (eval gold pages, R2 .664, job 194828; per source infovqa +5.5 [+1.5, +9.5],
mpdocvqa +1.1, slidevqa −0.9), so on eval pages the gains of S (+1.6) and P (+1.5) are inside the seed floor. R2 read twice on dense100 (job 193565, 2026-11-25, and today in 194827): identical
on 100 / 100 pages (0.0 pt). P is read in bf16 like K (its log: "promoted 0 trainable tensors to bfloat16"), so its gain
is not a read-precision effect. Eval gold pages per source, P − K: infovqa +1.0, mpdocvqa +3.8 pt [−0.4, +7.9] (86 / 25
pages, p 5e-9), slidevqa −0.4 (36 / 58, p .03); S − K: infovqa +2.6, mpdocvqa −1.6, slidevqa +3.8 [+0.2, +7.7].

Recall by fifth of the page (reported, decides nothing; `scripts/rebuild/recall_fifths.py`: the transcription's words cut
into 5 parts by position, each part's words looked up in the whole rebuild, so a fifth's number is an upper bound):

| set | model | fifth 1 (top) ↑ | fifth 2 ↑ | fifth 3 ↑ | fifth 4 ↑ | fifth 5 (bottom) ↑ | top − bottom |
|---|---|---|---|---|---|---|---|
| held-out dense | K | .840 | .812 | .770 | .748 | .710 | +.130 |
| held-out dense | P (P − K per fifth) | .900 (+6.0) | .886 (+7.5) | .845 (+7.5) | .815 (+6.8) | .792 (+8.2) | +.108 |
| held-out dense | S | .832 | .820 | .786 | .767 | .734 | +.098 |
| held-out dense | W | .840 | .827 | .785 | .777 | .738 | +.103 |
| eval gold pages | K | .804 | .755 | .722 | .721 | .680 | +.124 |
| eval gold pages | P (P − K per fifth) | .828 (+2.4) | .762 (+0.7) | .743 (+2.1) | .727 (+0.7) | .682 (+0.2) | +.146 |

Share of document image-AE targets cut at 768 tokens during stage 2: K .227, S .226, W .227 (of over-cap rows).

**What it means for the stage-2 recipe:** a larger transcription share (S) and random-window targets (W) do not make
the slots keep more of the page; W even loses 4 pt on one dense set. Training the adapters in fp32 (P, same lr) is the
first change that lifts recall on untrained dense pages, evenly from top to bottom of the page; on the pages of the
evaluation questions the lift is small and not significant. Whether it reaches answers is gate 2's question.

## Gate 1 for W — do window targets make the bottom of a long page recoverable? (read 2026-12-02)

Set `eval_data/rebuild_long100`: 100 untrained pdfa pages of ≥ 1,536 tokens (median 1,744), 116-123 slots per page
(mean 120.2). Readout `scripts/rebuild/cued_recall.py`: the page's LAST 768-token window, its first 16 tokens given in
clear before the slots; recall against the window's own text layer. Content gain = recall with the page's own slots −
recall with another page's slots. Paired by `scripts/rebuild/cued_pair.py` (job 194801).

| model, prompt | n pages | recall own slots ↑ | recall other page's slots | content gain ↑ (95% CI, sign p) |
|---|---|---|---|---|
| W, W prompt (last window) | 100 | .169 | .048 | +12.1 pt [+9.1, +15.1] |
| K, W prompt (last window) | 100 | .165 | .051 | +11.4 pt [+8.6, +14.3] |
| K, continuation prompt (last window; K's best) | 100 | .171 | .044 | +12.7 pt [+10.0, +15.4] |
| known positive: K, continuation, TOP window | 100 | .225 | .077 | +14.8 pt [+11.2, +18.4] (bar ≥ +10: OK) |
| **W − K (content gain)** | 100 | — | — | **−0.6 pt [−3.5, +2.2]**, 47 / 53, p .62 → no pass |

**What it means:** W's training on windows does not make the bottom of long pages any more recoverable than the control
already does; both recover little of a page's last 768 tokens (.17 recall). Arm W is closed.

## Gate 2 for arm P — fp32 stage 2, then the usual finetune (seed 42 read 2026-12-03, seed-43 repeat read 2026-12-04)

P-ft = `scripts/rebuild/ft.sbatch P <42|43>`: the 184778 / 184780 finetune recipe (28,000 rows, 1 epoch, bf16) from
`expQ/rebuild/P/model`; K-ft = the same from `expQ/rebuild/K/model`. So P-ft − K-ft differs only in the stage-2 precision
of the trainable weights. Metric: judge accuracy ↑ (Qwen3-8B rubric, greedy, answer cap 32), paired per question by
`scripts/paired_judge.py` (bootstrap 95% CI, exact McNemar). Compression rate: 8 tokens per slot; documents 107.7 slots
per page (430.7 per question, 4 pages), photos 52.9 slots per photo, text 53.3 slots per question. Bar: documents ≥ +3 pt
with the CI above 0 and above the finetune floor; photos and text must not lose ≥ 3 pt with the CI below 0.

| arm | model | set | n pairs | P-ft judge accuracy ↑ | K-ft (control) ↑ | P-ft − K-ft (95% CI, McNemar P-only / K-only, p) | finetune floor | uncompressed ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| P s42 | `expQ/rebuild/ft_P_s42` (194989 → eval 194990) | documents | 1,500 | **.649** | .616 | **+3.3 pt [+1.2, +5.3]**, 156 / 107, p .003 | 0.6 pt | .809 | 1,500 rows, judge on all, 0 unparseable | **pass** |
| P s42 | idem (194991) | photos | 1,500 | .684 | .662 | +2.2 pt [+0.5, +3.9], 106 / 73, p .017 | 1.5 pt | .717 (451k px) | idem | guard held |
| P s42 | idem (195047) | text (CML 4096) | 1,500 | .717 | .722 | −0.5 pt [−2.2, +1.1], 82 / 90, p .59 | 0.4 pt | .807 | idem | guard held |
| P s43 | `expQ/rebuild/ft_P_s43` (195192 → eval 195194) | documents | 1,500 | .645 | .624 | +2.1 pt [+0.1, +4.2], 140 / 108, p .049 | 0.6 pt (s42) / 0.9 pt (s43) | .809 | 1,500 rows, judge on all, 0 unparseable | **under the bar** |
| P s43 | idem (195296) | photos | 1,500 | .679 | .652 | +2.7 pt [+0.9, +4.4], 104 / 64, p .003 | 1.5 / 3.3 pt | .717 (451k px) | idem | guard held |
| P s43 | idem (195297) | text (CML 4096) | 1,500 | .719 | .714 | +0.5 pt [−1.3, +2.2], 89 / 82, p .65 | 0.4 / 1.0 pt | .807 | idem | guard held |
| **P verdict** | | | | | | | | | | **pass at seed 42, repeat under the bar at seed 43: consistent with a gain of about 2-3 pt, not confirmed (owner, 2026-12-04); candidate hand-off, not adopted** |

Context, decides nothing (a metric this wake designed, no known-positive control): the per-question mean of the two
seeds' P-ft − K-ft differences, 1,500 questions, bootstrap 95% CI: documents +2.7 pt [+1.2, +4.3], photos +2.4 [+1.1,
+3.8], text 0.0 [−1.3, +1.3]. Questions P gets right at both seeds while K-ft misses at both: documents 44 vs 22 the
other way.

Seed 43 per source, P-ft − K-ft: documents infovqa +1.8 [−2.2, +5.6], mpdocvqa 0.0 [−3.4, +3.6], slidevqa +4.6 [+1.4,
+7.6] p .004; photos realworldqa +1.2, textvqa +3.2 [+0.4, +6.0], vizwiz +3.6 [0.0, +7.2]; text every MRQA source within
±2.8 pt. Against the recorded finetune R s43: documents +3.1 pt [+0.9, +5.2] p .006, photos −0.6 [−2.4, +1.3]. Finetune
health (195192): 437 / 437 steps = 28,000 rows, no NaN, config check 3 differences 0 unexpected, 10:59 h, last-10 loss
.400 (K-ft s43 .423), final eval loss .338 (K-ft .361).

Seed 42 per source, P-ft / K-ft / uncompressed: documents infovqa .522 / .490 / .726 (+3.2 [−0.2, +6.8]), mpdocvqa .710 / .668 /
.926 (+4.2 [+0.0, +8.2]), slidevqa .714 / .690 / .774 (+2.4 [−0.8, +5.6]); photos realworldqa −0.6, textvqa +2.8 [+0.4,
+5.4], vizwiz +4.4 [+0.6, +8.4]; text: every MRQA source within ±1.6 pt. Against the recorded finetune R s42: documents
+3.9 pt [+1.7, +6.2] p .001, photos +0.7 [−1.0, +2.5]. Finetune health (194989): 437 / 437 steps = 28,000 rows, no NaN,
config check 3 differences 0 unexpected, 88.7 s/step, last-10 loss .392 (K-ft .420), final eval loss .369 (K-ft .377).

**What it means for the stage-2 recipe:** keeping the trainable weights in fp32 during stage 2 (same lr, same data) is
the only change of this campaign that reaches answers, in the same direction at both finetune seeds: documents +3.3 /
+2.1 pt, photos +2.2 / +2.7 (mostly the control's own photo drop: P-ft vs R +0.7 / −0.6), text flat. It cleared the
+3-pt house bar at seed 42 only, so the owner closed it as "consistent with a gain of about 2-3 pt", not a confirmed
gain, and passed it to the pisco chats as a candidate (hand-off 227024, their choice to use it). Even with it, documents
stay 16 pt under the uncompressed decoder. Cost: the fp32 stage 2 took 38.5 h vs 32.9 h for the control (+17 %).

## Gate 2 for arm L — finetune with the judged-wrong teacher labels removed (decided 2026-12-02)

Change: finetune rows whose teacher label the Qwen3-8B rubric judge scores wrong against the dataset gold are dropped
(a refusal label counts as wrong unless the gold is a refusal). Kept 20,782 of 28,000 rows (documents 14,468 / 20,000,
photos 6,314 / 8,000; job 194777) = 324 optimizer steps; R trained 28,000 rows = 437 steps. Both start from R2, same
recipe, 1 epoch. Metric: judge accuracy ↑ (Qwen3-8B rubric, greedy, answer cap 32), paired per question by
`scripts/paired_judge.py` (bootstrap 95% CI, exact McNemar). Compression rate: 8 tokens per slot; documents 107.7 slots
per page (430.7 per question, 4 pages), photos 52.9 slots per photo, text 53.3 slots per question. Bar: ≥ +3 pt with the
CI above 0 at BOTH seeds and the s42 gain above the finetune floor.

| arm | model | set | n pairs | L judge accuracy ↑ | R judge accuracy ↑ | L − R (95% CI, McNemar L-only / R-only, p) | finetune floor \|K-ft − R s42\| | uncompressed judge accuracy ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| L s42 | `expQ/rebuild/ft_L_s42` (194795 → eval 194802) | documents | 1,500 | .619 | .610 | +0.9 pt [−1.2, +2.9], 134 / 121, p .45 | 0.6 pt | .809 | 1,500 rows, 0 unparseable | under the bar |
| L s43 | `expQ/rebuild/ft_L_s43` (194796 → 194803) | documents | 1,500 | .639 | .615 | +2.4 pt [+0.3, +4.5], 146 / 110, p .029 | — | .809 | idem | under the bar |
| L s42 | idem (194829) | photos | 1,500 | .685 | .677 | +0.9 pt [−0.8, +2.6], 92 / 79, p .36 | 1.5 pt | .717 (451k px) | idem | guard held |
| L s43 | idem (194879) | photos | 1,500 | .691 | .685 | +0.6 pt [−1.1, +2.4], 95 / 86, p .55 | — | .717 | idem | guard held |
| L s42 | idem (194880) | text (CML 4096) | 1,500 | .725 | .718 | +0.7 pt [−1.1, +2.3], 92 / 82, p .50 | 0.4 pt | .807 | idem | guard held |
| L s43 | idem (194881) | text | 1,500 | .736 | .724 | +1.2 pt [−0.5, +3.0], 98 / 80, p .20 | — | .807 | idem | guard held |
| **L verdict** | | | | | | | | | | **closed: no pass** |

Documents per source, L − R: infovqa +1.2 / +4.8 pt (s42 / s43; s43 p .010), mpdocvqa −0.8 / −0.2, slidevqa +2.2 / +2.6.
Finetune loss, mean of the last 10 logs: L .344 / .347 vs R .435 / .436 (fewer hard rows, not a quality read).

**What it means for the recipe:** dropping the judged-wrong labels gives +0.9 and +2.4 pt on documents, under the
+3-pt bar at both seeds, and loses nothing on photos or text. The seed-43 pair that a PROMISING result would ask for is
already in, so there is no repeat. The prediction "L ties R within ±2 pt at both seeds" held at s42 and missed at s43.
Even a pass would not have separated cleaner labels from fewer rows (324 vs 437 steps).

## Finetune floor — the control stage 2 finetuned (K-ft; s42 read 2026-12-02, s43 read 2026-12-04)

K-ft = `scripts/rebuild/ft.sbatch K <42|43>` (the 184778 / 184780 recipe from `expQ/rebuild/K/model`): s42 job 194800,
s43 job 195193, each 437 / 437 steps = 28,000 rows, no NaN, last-10 loss .420 / .423 (R .435 / .436). Floor = |K-ft − R|
per set and seed: the stage-2 seed plus today's code at finetune level; every gate-2 gain must exceed it.

| set | seed | n pairs | K-ft judge accuracy ↑ | R judge accuracy ↑ | K-ft − R (95% CI, McNemar K-only / R-only, p) | floor | uncompressed ↑ | health |
|---|---|---|---|---|---|---|---|---|
| documents (194882) | 42 | 1,500 | .616 | .610 | +0.6 pt [−1.5, +2.7], 144 / 135, p .63 | 0.6 pt | .809 | 1,500 rows, 0 unparseable, 646,042 slots |
| documents (195195) | 43 | 1,500 | .624 | .615 | +0.9 pt [−1.2, +3.0], 129 / 115, p .41 | 0.9 pt | .809 | idem |
| photos (194927) | 42 | 1,500 | .662 | .677 | −1.5 pt [−3.3, +0.3], 78 / 100, p .12 (vizwiz −4.0) | 1.5 pt | .717 | idem |
| photos (195298) | 43 | 1,500 | .652 | .685 | **−3.3 pt [−5.1, −1.4]**, 72 / 121, p .001 | 3.3 pt | .717 | idem |
| text, CML 4096 (194928) | 42 | 1,500 | .722 | .718 | +0.4 pt [−1.2, +2.1], 80 / 74, p .69 | 0.4 pt | .807 | idem |
| text, CML 4096 (195299) | 43 | 1,500 | .714 | .724 | −1.0 pt [−2.7, +0.7], 73 / 88, p .27 | 1.0 pt | .807 | idem |

The control's photos sit under R's at both seeds (−1.5, −3.3 pt): today's stage-2 seed 43 + code costs photos
something that R's stage 2 did not; P-ft lands at R's level on photos (−0.6 pt vs R s43). Untested why.

## Checks gate 1 and gate 2 rely on

| check | what was run | n | result | bar | verdict |
|---|---|---|---|---|---|
| gate 1 can be read on today's code (2026-11-25) | `scripts/rebuild/recall.sbatch` on dense100: R2 (193565), overfit known positive `expQ/slotcheck/o_bf16` (193566), reference vs itself (193567) | 100 pages | R2 .715 (recorded .702), overfit .921 = recorded with 100 / 100 texts identical, reference 1.000 | R2 .702 ± .01 | R2 missed by 0.3 pt = readout noise of a non-confident model; counted as passed by the owner (2026-11-30) |
| launchers train what R trained | `scripts/rebuild/preflight_cpu.sbatch` (193564, 194766) | 40 unit tests; 9 resolved configs | 40 / 40 pass; 0 unexpected config differences | 0 unexpected | pass |
| R's recorded answers come out of today's code | R s42 re-run on the 1,500 documents questions (194768) | 1,500 Q | 1,500 / 1,500 identical, judge .610 = recorded | ≥ 1,493 identical | pass |

Readout noise (2026-11-25): a re-read of a non-confident model like R2 moves pages by sd .20 (28 / 100 pages > 10 pt)
across nodes, about ±4 pt of CI on 100 pages, ±2 pt on 360; the overfit model does not move. Hence one job per set.

## Stage-2 runs (training)

Full runs: 160,000 rows = 2,499 steps = 1 epoch, seed 43, one A100 each, started 2026-11-30 18:04.

| arm (one change vs K) | test run (20 steps) | config check (differences, unexpected) | s/step | full run | full-run loss ↓ (last-10 mean; R2 .880) | document-row task shares at 140,008 rows (image AE / text / cont / desc / find) | health |
|---|---|---|---|---|---|---|---|
| K control | 194562 | 2, 0 | 45.0 | 194577, 32:53 h | .892 | .275 / .501 / .050 / .076 / .098 | OK |
| S transcription share | 194563 | 8, 0 | 42.2 | 194578, 28:59 h | .795 (−11.7 % of .90: below the band; owner accepted, 2026-12-03) | .525 / .250 / .050 / .076 / .100 | OK by owner ruling |
| W window targets | 194564 | 5, 0 | 46.3 | 194579, 30:05 h | .881 | .244 + window .032 / .499 / .050 / .074 / .101 | OK |
| P fp32 weights | 194565 | 3, 0 (full run) | 50.4 | 194580, 38:30 h | .840 | the recipe's mix (not read: P changes no task) | OK |

Desc rows without a chat fall back to image AE in every arm, so K's document shares sit +7.5 / −7.4 pt off the .2 / .15
mix; each arm is read after that shift (S .525 − .075 = .450 vs .45). S's lower loss is consistent with 2.25× the
image-AE share; P's lower loss (−.052 vs K on the last 10 logs) with fp32 updates of the adapters.
