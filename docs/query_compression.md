# Query-dependent compression on today's model (campaign qcomp)

Rewritten (never appended) whenever a gate decides. Law: `campaign_qcomp/CAMPAIGN.md`.

**Question (owner, 2026-12-09).** If the question is also fed to the compressor (OSCAR style), are a page's memory
slots (`<MEM>` vectors) better for that question, measured fairly? And is the gain worth losing the reusable index?
With question-free compression every page is compressed once and stored; with query-dependent compression every new
question compresses all its pages again.

**Models.** Start, held fixed: `expQ/rebuild/P/model` (fp32 stage 2 of campaign rebuild). Control: its ordinary
finetunes `expQ/rebuild/ft_P_s42/model` and `ft_P_s43/model` (28,000 rows, 1 epoch). Arm Q: the same finetune with the
question in the compressor input (`+collator_kwargs.query_dependent=true`), read with `QD=1`. Arm Q models:
`expQ/qcomp/ft_qd_s42/model`, `expQ/qcomp/ft_qd_s43/model`.

**Regime.** Judge accuracy (Qwen3-8B rubric judge, higher is better), paired per question (`scripts/paired_judge.py`,
bootstrap 95% CI, exact McNemar), n 1,500 per set, answer cap 512 tokens (`MNT=512`, campaign longread's cap).
Compression rate 8 tokens per slot everywhere.

**Owner direction (2026-12-10 17:24).** The owner wants document compression independent of the question:
question-aware compression is not the direction. This campaign launches nothing more; it reads gate 2 once, when the
control's cap-512 files exist, and closes. The final table will be framed as the gap that question-free slots leave.

## Status (2026-12-10 17:45)

| step | what it answers | job | state |
|---|---|---|---|
| G0 feasibility | does the question add slots (unfair budget)? do image slots stay on the image? | 195754 | **PASS** |
| X cost | compression time per question, with vs without the question | 195756 | **done** |
| gate 1 | do the query-dependent finetune and its 6 reads run? | 195755, 195765 | **PASS** |
| arm Q finetunes | 437 steps = 28,000 rows (1 epoch), seeds 42 / 43 | 195782, 195783 | **done**, health OK |
| arm Q reads | documents, photos, text, mixed (with the question), documents and text without | 195793, 195794 | **done**, health OK (195797, 195798) |
| control at answer cap 512 | documents, photos, text, uncompressed decoder: campaign longread runs them | 195853, 195854, 195855 (longread) | **running** on homer-016 since 17:2x (4th launch, owner yes 17:11): documents at 1,180-1,400 of 1,500 questions at 17:45; photos and text follow; longread's health check of the 9 files (195859) runs when the uncompressed cell ends |
| gate 2 (the decision) | arm Q − control, same seed, cap 512, both seeds | — | **open**: read once, no GPU, when the 9 files pass health: `python3 scripts/qcomp/gate2_read.py` (applies the gate as the law writes it) |
| arm Z (stage 2 with questions) | would question-aware stage 2 add more? | — | **dropped** by the owner (2026-12-10 17:24) |

## Gate 2 — arm Q reads (2026-12-10; the decision waits on the control's cap-512 reads)

### 1. Arm Q vs the control — provisional: the control was read at the OLD answer cap (32 tokens)

The law compares both sides at cap 512. The control's cap-512 files do not exist yet, so this table pairs arm Q (cap
512) with the control's recorded cap-32 files (jobs 194990 / 195194 and their photo / text twins). Greedy decoding gives
the same first 32 tokens at both caps, so only control answers that reached 30+ tokens at cap 32 can change at cap 512
(counted with the Qwen3.5 tokenizer, job 195809). **Worst case** = every such answer becomes correct at cap 512, and
they are all questions arm Q got right.

| seed | set | n pairs | arm Q judge accuracy ↑ (cap 512) | control judge accuracy ↑ (cap 32) | difference (95% CI), McNemar Q-only / control-only, p | control answers cut at cap 32 | worst-case difference (95% CI) | seed floor (cap 32) | uncompressed ↑ (cap 32) | slots per question, arm Q / control (growth) | compression time per question ↓, arm Q / control (index reusable) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | **documents** | 1,500 | **.770** | .649 | **+12.1 pt** [+9.9, +14.3], 242 / 60, p < .001 | 20 (1.3%) | **+10.8** [+8.7, +12.9] | 0.4 pt | .809 | 441.5 / 430.7 (+2.5%) | 429 / 426 ms (no / yes) | provisional: above the bar even in the worst case |
| 42 | · infovqa | 500 | .636 | .522 | +11.4 pt [+7.4, +15.6], 86 / 29 | | | | | | | |
| 42 | · mpdocvqa | 500 | .862 | .710 | +15.2 pt [+11.2, +19.2], 95 / 19 | | | | | | | |
| 42 | · slidevqa | 500 | .812 | .714 | +9.8 pt [+6.6, +13.2], 61 / 12 | | | | | | | |
| 43 | **documents** | 1,500 | **.702** | .645 | **+5.7 pt** [+3.6, +7.7], 169 / 84, p < .001 | 17 (1.1%) | **+4.5** [+2.5, +6.5] | 0.4 pt | .809 | 441.5 / 430.7 (+2.5%) | 429 / 426 ms (no / yes) | provisional: above the bar even in the worst case |
| 43 | · infovqa | 500 | .572 | .502 | +7.0 pt [+3.4, +10.6], 62 / 27 | | | | | | | |
| 43 | · mpdocvqa | 500 | .788 | .696 | +9.2 pt [+5.2, +13.2], 77 / 31 | | | | | | | |
| 43 | · slidevqa | 500 | .746 | .738 | +0.8 pt [−2.2, +3.8], 30 / 26 | | | | | | | |
| 42 | photos | 1,500 | .718 | .684 | +3.4 pt [+1.6, +5.3], 121 / 70 | 109 (7.3%) | −3.9 [−5.1, −2.7] | 0.5 pt | .717 (451k px) | 55.9 / 52.9 (+5.8%) | 100 / 100 ms (no / yes) | open: the cap change can flip it; a gain would not count anyway (slots +5.8% > 5%) |
| 43 | photos | 1,500 | .707 | .679 | +2.8 pt [+1.1, +4.5], 110 / 68 | 108 (7.2%) | −4.4 [−5.5, −3.3] | 0.5 pt | .717 (451k px) | 55.9 / 52.9 (+5.8%) | 100 / 100 ms | open |
| 42 | text (CML 4096) | 1,500 | .767 | .717 | +5.1 pt [+3.0, +7.1], 164 / 88 | 43 (2.9%) | +2.2 [+0.3, +4.1] | 0.2 pt | .807 | 55.4 / 53.3 (+3.9%) | 74 / 74 ms | provisional: guard holds even in the worst case |
| 43 | text (CML 4096) | 1,500 | .745 | .719 | +2.7 pt [+0.6, +4.7], 140 / 100 | 39 (2.6%) | +0.1 [−1.8, +1.9] | 0.2 pt | .807 | 55.4 / 53.3 (+3.9%) | 74 / 74 ms | provisional: guard holds even in the worst case |

Health of every arm-Q file: 1,500 rows, a judge on every row, 0 unparseable, 0 `exceeds` in the log, answers at the
512 cap 0-2 of 1,500 (bar 5%), `query_dependent` as launched. The uncompressed column is at cap 32 (its own answers are
cut there); at cap 512 longread re-measures it.

**What it means:** on documents, arm Q beats the control by +12 pt (seed 42) and +6 pt (seed 43), and stays above the
+3-pt bar with its CI above 0 at both seeds even if the old cap hid every possible control gain. Seed 42's arm Q
(.770) closes about three quarters of the gap between the control (.649) and the uncompressed decoder (.809, cap 32). Not yet the decision: the law
reads both sides at cap 512, and the photo guard depends on that read.

### 2. The same arm-Q model with vs without the question (both at cap 512)

The without-question read keeps a reusable index. Equal → the compressor ignores the question; a gain that holds without
the question → it comes from the training, not from question-specific slots.

| seed | set | n pairs | with question ↑ | without question ↑ | difference (95% CI), McNemar with-only / without-only | slots per question, with / without (growth) |
|---|---|---|---|---|---|---|
| 42 | documents | 1,500 | .770 | .619 | **+15.1 pt** [+12.9, +17.3], 272 / 46 | 441.5 / 430.7 (+2.5%) |
| 42 | · infovqa / mpdocvqa / slidevqa | 500 each | .636 / .862 / .812 | .470 / .690 / .698 | +16.6 / +17.2 / +11.4 pt | |
| 43 | documents | 1,500 | .702 | .623 | **+7.9 pt** [+5.9, +9.8], 173 / 55 | 441.5 / 430.7 (+2.5%) |
| 43 | · infovqa / mpdocvqa / slidevqa | 500 each | .572 / .788 / .746 | .476 / .704 / .690 | +9.6 / +8.4 / +5.6 pt | |
| 42 | text | 1,500 | .767 | .704 | +6.3 pt [+4.4, +8.3], 161 / 66 | 55.4 / 53.3 (+3.9%) |
| 43 | text | 1,500 | .745 | .711 | +3.4 pt [+1.4, +5.3], 135 / 84 | 55.4 / 53.3 (+3.9%) |

Seed gap (paired, same questions): with the question s42 − s43 = **+6.8 pt** [+5.0, +8.6] (150 / 48); without the
question −0.4 pt [−2.4, +1.7]; the control's own seed gap is +0.3 pt [−1.7, +2.4].

**What it means:** the gain comes from slots written for the question, not from the training alone: read without the
question, arm Q scores .619 / .623, at or a little below the control's .649 / .645 (cap 32). So the index cannot be
kept: the gain needs the question at compression time. How much the compressor learns to use the question depends on
the seed (+15 vs +8 pt): the direction replicates, the size does not.

### 3. Mixed guard: image + transcription set (both sides at cap 512, this campaign's own controls)

`eval_data/slotcheck_docqa_imgtext_500`: the 500 house questions, each page as its image then its transcription (8 items
per question), unchunked, compressor chunk length 2,048 (above the longest transcription, 1,038 tokens), `TOPK=8`.

| seed | n pairs | arm Q ↑ | control ↑ | difference (95% CI), McNemar Q-only / control-only, p | infovqa / mpdocvqa / slidevqa difference | slots per question, arm Q / control (growth) | verdict |
|---|---|---|---|---|---|---|---|
| 42 (195793 vs 195763) | 500 | .744 | .664 | **+8.0 pt** [+4.4, +11.6], 66 / 26, p < .001 | +5.4 / +13.2 / +5.4 pt | 670.1 / 648.6 (+3.3%) | guard held (gain, budget < 5%) |
| 43 (195794 vs 195784) | 500 | .686 | .646 | +4.0 pt [−0.2, +8.0], 65 / 45, p .07 | +1.8 / +11.4 / −1.2 pt | 670.1 / 648.6 (+3.3%) | guard held |

**What it means:** with images and their text together, arm Q never loses; it gains at seed 42 and is positive but not
significant at seed 43, the same seed pattern as documents.

## Training (finished; health)

Same start model, same seed, same rows in the same order: arm Q differs from the control only by the question in the
compressor input. Training loss = the decoder's answer loss (lower is better), mean of the last 10 logged values;
held-out loss = the trainer's own 64 held-out rows at the end (random rows per run, so only a rough check).

| seed | rows (epochs) | arm Q training loss ↓, last 10 | control ↓, last 10 | arm Q held-out loss ↓, final | control held-out ↓, final | NaN | wall |
|---|---|---|---|---|---|---|---|
| 42 (195782 vs 194989) | 28,000 (1.0) | .310 | .392 | .252 | .369 | 0 | 10:54 h |
| 43 (195783 vs 195192) | 28,000 (1.0) | .353 | .400 | .348 | .338 | 0 | 10:55 h |

**What it means:** both runs are healthy. Seed 42's lower losses match its larger gain from the question.

## Step-100 preview, seed 42 (job 195795, decides nothing)

After 6,400 rows (0.23 epoch), on the first 300 questions per set (source-sorted, not a sample): documents with vs
without the question +5.3 pt [+1.3, +9.7] (29 / 13, p .020), text +3.0 pt [−0.3, +6.3]. The finished model on the same 300 documents
questions: .740 vs .653 = +8.7 pt, so the compressor kept learning to use the question after the first quarter.

## Gate 1 — plumbing: PASS (jobs 195755 and 195765, decides nothing)

20-step training smoke (1,280 rows, seed 42) vs the control's smoke 194988 on the same rows: config check 5 allowed
differences, the query-dependent collator line once, loss .518 / .487 (steps 10 / 20) vs .515 / .519, no NaN, 87.4 vs
87.9 s per step. The 6 reads of `scripts/qcomp/eval_q.sbatch` ran on 20 questions each (exit 0, every row judged,
0 unparseable). Nothing here measures quality.

## G0 — slot budget and placement: PASS (job 195754, start model, A100)

Pages built through the finetune / eval path (`MultimodalFineTuningCollator.example_chunks`), PX 1,003,520, 8 tokens
per slot. Inflation = extra slots the question prefix `"Query: <q>\n Document: "` adds to a page.

| set (rows) | pages | slots per page, no question | slots per page, with question | inflation, median per page (total) | question ×20 inflation (counter check, ≥ 20%) | image slots inside the image grid | text slots on the question | verdict |
|---|---|---|---|---|---|---|---|---|
| documents, finetune rows (20) | 80 | 120.0 | 122.3 | **+1.7%** (+1.9%) | +25.6% | 9,783 / 9,783 | — | PASS (bar 5%) |
| documents, eval set (20) | 80 | 108.5 | 110.7 | +1.9% (+2.0%) | +25.7% | 8,852 / 8,852 | — | reported |
| photos, finetune rows (20) | 20 | 42.1 | 44.9 | +5.3% (+6.4%) | +55.3% | 897 / 897 | — | reported, never a stop |
| text, eval set (20) | 20 | 56.8 | 58.9 | +4.6% (+3.7%) | +67.1% | — | 47 / 1,177 (4.0%) | reported, never a stop |

On the full 1,500-question eval files the growth is documents +2.5%, photos +5.8%, text +3.9%, mixed +3.3% (total
slots, arm Q file vs its no-question twin).

**What it means:** on documents the question costs about 2 more slots per page, so a documents gain cannot come from a
bigger slot budget. Image slots never sit on the question; on text, 4% of slots do.

## X — what the question costs at question time (job 195756, one A100, decides nothing)

30 questions per set, all of a question's pages in one compress call, control weights (`ft_P_s42`), median of 3 runs.

| set | pages per question | compression time per question, no question ↓ (ms) | with question ↓ (ms) | query-time compression ↓, stored index / with the question (ms) | index reusable |
|---|---|---|---|---|---|
| documents (4 pages) | 4 | 426 | 429 | 0 / 429 | no question: yes · with question: **no** |
| photos | 1 | 100 | 100 | 0 / 100 | yes · **no** |
| text (one passage, CML 4096) | 1 | 74 | 74 | 0 / 74 | yes · **no** |

**What it means:** the question makes compression no slower. The whole cost is that pages can no longer be compressed
ahead of time: about 0.43 s of extra GPU work per documents question (4 pages), 0.1 s per photo, 0.07 s per text
question, every time a question is asked.
