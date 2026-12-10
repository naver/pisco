# Query-dependent compression on today's model (campaign qcomp) — closed 2026-12-10

Rewritten (never appended) whenever a gate decides. Law: `campaign_qcomp/CAMPAIGN.md`.

**Question (owner, 2026-12-09).** If the question is also fed to the compressor (OSCAR style), are a page's memory
slots (`<MEM>` vectors) better for that question, measured fairly? And is the gain worth losing the reusable index?
With question-free compression every page is compressed once and stored; with query-dependent compression every new
question compresses all its pages again.

**Owner direction (2026-12-10 17:24).** The owner wants document compression independent of the question:
question-aware compression is not the direction. So the result below is reported as **the gap that question-free slots
leave**, not as a change to adopt. Nothing is switched on.

**Models.** Start, held fixed: `expQ/rebuild/P/model` (fp32 stage 2 of campaign rebuild). Question-free slots (the
control): its ordinary finetunes `expQ/rebuild/ft_P_s42/model` and `ft_P_s43/model` (28,000 rows, 1 epoch).
Question-aware slots (arm Q): the same finetune with the question in the compressor input
(`+collator_kwargs.query_dependent=true`), read with `QD=1`: `expQ/qcomp/ft_qd_s42/model`, `expQ/qcomp/ft_qd_s43/model`.
Ceiling: the uncompressed decoder (`base`, every page given raw).

**Regime.** Judge accuracy (Qwen3-8B rubric judge, higher is better), paired per question (`scripts/paired_judge.py`,
bootstrap 95% CI, exact McNemar), n 1,500 per set, answer cap 512 tokens (`MNT=512`) on every side. Compression rate
8 tokens per slot everywhere. Readout: `python3 -I scripts/qcomp/gate2_read.py --unpaired photos,text --json
expQ/qcomp/gate2.json` (md5 3c625811), control files from campaign longread (jobs 195853 / 195854, uncompressed
195855), their health job 195859 (9 files: 1,500 rows, all judged, 0 unparseable, ≤ 2 answers at the cap).

## The answer

- **Gate 2 PASS on documents at both seeds.** Question-aware slots beat question-free slots by **+12.0 pt** (seed 42)
  and **+5.6 pt** (seed 43), CIs above 0, far above the 0.4-pt seed floor, with only 2.5% more slots.
- **The gap question-free slots leave:** the uncompressed decoder is +17.4 / +17.8 pt above the control. Question-aware
  slots fill **69%** of it at seed 42 and **31%** at seed 43. The size does not replicate across seeds (the two CIs do
  not overlap); the direction does.
- **The gain lives only in the question:** the same arm-Q model read without the question is **−3.1 / −2.3 pt below
  the control**. A question-aware model cannot keep a reusable index without losing ground.
- **Cost:** no slower to compress, but nothing can be compressed ahead of time: ≈ 0.43 s of GPU work per documents
  question (4 pages), every time a question is asked.
- Photos and text did not lose anything, but their control files ran on edited eval code, so under the law's
  same-code-version rule they are shown and decide nothing.

## 1. Gate 2 — question-aware vs question-free slots, both at cap 512 (the decision)

Uncompressed column: same questions, cap 512, and in brackets its lead over the control (the known-positive check, bar
≥ +10 pt on documents: holds). Slots per question: total `<MEM>`s of the eval file / 1,500.

| seed | set | n pairs | question-aware (arm Q) judge accuracy ↑ | question-free (control) judge accuracy ↑ | difference (95% CI), McNemar Q-only / control-only, p | seed floor | uncompressed judge accuracy ↑ (lead over control) | share of the gap filled | slots per question, Q / control (growth) | compression time per question ↓ Q / control (index reusable) | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | **documents** | 1,500 | **.770** | .650 | **+12.0 pt** [+9.8, +14.2], 240 / 60, p < .001 | 0.4 pt | .824 (+17.4 [+15.1, +19.7]) | 69% | 441.5 / 430.7 (+2.5%) | 429 / 426 ms (no / yes) | OK | **PASS** |
| 42 | · infovqa | 500 | .636 | .522 | +11.4 pt | | .728 | | | | | |
| 42 | · mpdocvqa | 500 | .862 | .710 | +15.2 pt | | .926 | | | | | |
| 42 | · slidevqa | 500 | .812 | .718 | +9.4 pt | | .818 | | | | | |
| 43 | **documents** | 1,500 | **.702** | .646 | **+5.6 pt** [+3.5, +7.7], 168 / 84, p < .001 | 0.4 pt | .824 (+17.8 [+15.5, +20.1]) | 31% | 441.5 / 430.7 (+2.5%) | 429 / 426 ms (no / yes) | OK | **PASS** |
| 43 | · infovqa | 500 | .572 | .502 | +7.0 pt | | .728 | | | | | |
| 43 | · mpdocvqa | 500 | .788 | .696 | +9.2 pt | | .926 | | | | | |
| 43 | · slidevqa | 500 | .746 | .740 | +0.6 pt | | .818 | | | | | |
| 42 | photos (not paired) | 1,500 | .718 | .686 | +3.2 pt [+1.4, +5.1], 122 / 74 | 0.7 pt | .707 (+2.1) | — | 55.9 / 52.9 (+5.8%) | 100 / 100 ms (no / yes) | OK | decides nothing |
| 43 | photos (not paired) | 1,500 | .707 | .679 | +2.7 pt [+1.0, +4.5], 109 / 68 | 0.7 pt | .707 (+2.8) | — | 55.9 / 52.9 (+5.8%) | 100 / 100 ms | OK | decides nothing |
| 42 | text, CML 4096 (not paired) | 1,500 | .767 | .718 | +4.9 pt [+2.9, +7.0], 159 / 85 | 0.1 pt | .807 (+8.9) | — | 55.4 / 53.3 (+3.9%) | 74 / 74 ms | OK | decides nothing |
| 43 | text, CML 4096 (not paired) | 1,500 | .745 | .719 | +2.7 pt [+0.6, +4.7], 141 / 101 | 0.1 pt | .807 (+8.8) | — | 55.4 / 53.3 (+3.9%) | 74 / 74 ms | OK | decides nothing |

Why photos and text are "not paired": a code change (commit 251acd8, an option that is off by default) landed on the
eval scripts at 17:28, four minutes after longread's control cells started. Their documents set had already loaded the
same eval code as arm Q (md5s printed in each cell's log); their photos and text sets loaded the edited files. The law
pairs two cells only on the same md5s, so those two guard sets are shown and decide nothing. The pisco chat that made
the change says it leaves results identical when off (67/67 tests, job 195861); read that way, neither guard loses and
a photo gain would not count anyway (slots +5.8% > 5%).

**What it means:** writing the slots for the question recovers a large part of what compression loses on documents
(up to 69% of the gap to the uncompressed decoder), at almost no extra slots. The amount depends strongly on the seed.
Question-free slots — the owner's direction — leave a gap of about 17-18 pt on documents that this experiment shows is
reachable in principle.

## 2. The same arm-Q model with and without the question (both at cap 512)

Without the question = a reusable index. A gain that held without the question would come from the training alone.

| seed | set | n pairs | with question ↑ | without question ↑ | with − without (95% CI), with-only / without-only | without question − control (95% CI), McNemar p | slots per question, with / without (growth) |
|---|---|---|---|---|---|---|---|
| 42 | documents | 1,500 | .770 | .619 | **+15.1 pt** [+12.9, +17.3], 272 / 46 | **−3.1 pt** [−5.2, −0.9], 111 / 157, p .006 | 441.5 / 430.7 (+2.5%) |
| 42 | · infovqa / mpdocvqa / slidevqa | 500 each | .636 / .862 / .812 | .470 / .690 / .698 | +16.6 / +17.2 / +11.4 pt | −5.2 / −2.0 / −2.0 pt | |
| 43 | documents | 1,500 | .702 | .623 | **+7.9 pt** [+5.9, +9.8], 173 / 55 | **−2.3 pt** [−4.3, −0.3], 99 / 133, p .030 | 441.5 / 430.7 (+2.5%) |
| 43 | · infovqa / mpdocvqa / slidevqa | 500 each | .572 / .788 / .746 | .476 / .704 / .690 | +9.6 / +8.4 / +5.6 pt | −2.6 / +0.8 / −5.0 pt | |
| 42 | text | 1,500 | .767 | .704 | +6.3 pt [+4.4, +8.3], 161 / 66 | (not paired) | 55.4 / 53.3 (+3.9%) |
| 43 | text | 1,500 | .745 | .711 | +3.4 pt [+1.4, +5.3], 135 / 84 | (not paired) | 55.4 / 53.3 (+3.9%) |

Seed gap (paired, same questions): with the question s42 − s43 = +6.8 pt [+5.0, +8.6]; without the question −0.4 pt
[−2.4, +1.7]; the control's own seed gap at cap 512 is +0.4 pt.

**What it means:** the whole gain comes from slots written for the question. Trained that way and read without the
question, the model is 2-3 pt worse than ordinary question-free training, so a question-aware model is not a free
upgrade for a stored index.

## 3. Mixed guard: image + transcription set (both sides at cap 512, this campaign's own controls)

`eval_data/slotcheck_docqa_imgtext_500`: the 500 house questions, each page as its image then its transcription (8 items
per question), unchunked, compressor chunk length 2,048 (above the longest transcription, 1,038 tokens), `TOPK=8`. Both
sides ran before the 17:28 code change, on the same md5s.

| seed | n pairs | arm Q ↑ | control ↑ | difference (95% CI), McNemar Q-only / control-only, p | infovqa / mpdocvqa / slidevqa difference | slots per question, arm Q / control (growth) | verdict |
|---|---|---|---|---|---|---|---|
| 42 (195793 vs 195763) | 500 | .744 | .664 | **+8.0 pt** [+4.4, +11.6], 66 / 26, p < .001 | +5.4 / +13.2 / +5.4 pt | 670.1 / 648.6 (+3.3%) | guard held |
| 43 (195794 vs 195784) | 500 | .686 | .646 | +4.0 pt [−0.2, +8.0], 65 / 45, p .07 | +1.8 / +11.4 / −1.2 pt | 670.1 / 648.6 (+3.3%) | guard held |

**What it means:** with images and their text together, arm Q never loses; same seed pattern as documents.

## Training (finished; health)

Same start model, same seed, same rows in the same order: arm Q differs from the control only by the question in the
compressor input. Training loss = the decoder's answer loss (lower is better), mean of the last 10 logged values;
held-out loss = the trainer's own 64 held-out rows at the end (random rows per run, a rough check).

| seed | rows (epochs) | arm Q training loss ↓, last 10 | control ↓, last 10 | arm Q held-out loss ↓, final | control held-out ↓, final | NaN | wall |
|---|---|---|---|---|---|---|---|
| 42 (195782 vs 194989) | 28,000 (1.0) | .310 | .392 | .252 | .369 | 0 | 10:54 h |
| 43 (195783 vs 195192) | 28,000 (1.0) | .353 | .400 | .348 | .338 | 0 | 10:55 h |

Step-100 preview, seed 42 (job 195795, 6,400 rows = 0.23 epoch, first 300 questions per set): documents with vs
without the question +5.3 pt [+1.3, +9.7]; the finished model on the same 300 questions +8.7 pt, so the compressor kept
learning to use the question after the first quarter.

## Plumbing and fairness checks (all PASS, decide nothing)

- **Gate 1** (jobs 195755, 195765): 20-step smoke (1,280 rows) config check 5 allowed differences, query-dependent
  collator line once, loss .518 / .487 vs control smoke .515 / .519, no NaN; the 6 reads ran on 20 questions each.
- **G0 slot budget and placement** (job 195754, start model, PX 1,003,520, 8 tokens per slot): the question prefix
  adds slots per page —

| set (rows) | pages | slots per page, no question | with question | inflation, median per page (total) | question ×20 (counter check, ≥ 20%) | image slots inside the image grid | text slots on the question | verdict |
|---|---|---|---|---|---|---|---|---|
| documents, finetune rows (20) | 80 | 120.0 | 122.3 | **+1.7%** (+1.9%) | +25.6% | 9,783 / 9,783 | — | PASS (bar 5%) |
| documents, eval set (20) | 80 | 108.5 | 110.7 | +1.9% (+2.0%) | +25.7% | 8,852 / 8,852 | — | reported |
| photos, finetune rows (20) | 20 | 42.1 | 44.9 | +5.3% (+6.4%) | +55.3% | 897 / 897 | — | reported |
| text, eval set (20) | 20 | 56.8 | 58.9 | +4.6% (+3.7%) | +67.1% | — | 47 / 1,177 (4.0%) | reported |

## Cost: what the question costs at question time (arm X, job 195756, one A100, decides nothing)

30 questions per set, all of a question's pages in one compress call, median of 3 runs.

| set | pages per question | compression time per question ↓, no question / with question (ms) | query-time compression ↓, stored index / with the question (ms) | index reusable |
|---|---|---|---|---|
| documents | 4 | 426 / 429 | 0 / 429 | without question yes · with question **no** |
| photos | 1 | 100 / 100 | 0 / 100 | yes · **no** |
| text (CML 4096) | 1 | 74 / 74 | 0 / 74 | yes · **no** |

Superseded: an earlier provisional table paired arm Q with the control's cap-32 files (documents +12.1 / +5.7 pt,
worst case of the cap change +10.8 / +4.5, job 195809); the cap-512 read above replaces it and agrees within 0.1 pt.
