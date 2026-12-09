# Query-dependent compression on today's model (campaign qcomp)

Rewritten (never appended) whenever a gate decides. Law: `campaign_qcomp/CAMPAIGN.md`.

**Question (owner, 2026-12-09).** If the question is also fed to the compressor (OSCAR style), are a page's memory
slots (`<MEM>` vectors) better for that question, measured fairly? And is the gain worth losing the reusable index?
With question-free compression every page is compressed once and stored; with query-dependent compression every new
question compresses all its pages again.

**Models.** Start, held fixed: `expQ/rebuild/P/model` (fp32 stage 2 of campaign rebuild). Control: its ordinary
finetunes `expQ/rebuild/ft_P_s42/model` and `ft_P_s43/model` (28,000 rows, 1 epoch). Arm Q: the same finetune with the
question in the compressor input (`+collator_kwargs.query_dependent=true`), read with `QD=1`.

**Regime.** Judge accuracy (Qwen3-8B rubric judge, higher is better), paired per question, n 1,500 per set, answer cap
512 tokens (`MNT=512`, campaign longread's cap). Compression rate 8 tokens per slot everywhere.

## Status (2026-12-10 03:55)

| step | what it answers | job | state |
|---|---|---|---|
| G0 feasibility | does the question add slots (unfair budget)? do image slots stay on the image? | 195754 | **PASS** |
| X cost | compression time per question, with vs without the question | 195756 | **done** (table below) |
| gate 1 | do the query-dependent finetune and its 6 reads run? | 195755, 195765 | **PASS** (table below) |
| gate 2 finetunes | arm Q, 437 steps = 28,000 rows (1 epoch), seeds 42 / 43 | 195782, 195783 | running since 03:48, ~11 h |
| gate 2 reads of arm Q | documents, photos, text, mixed (with the question), documents and text without | — | chained to each finetune at the next wake |
| control at answer cap 512 | documents, photos, text, uncompressed decoder: campaign longread runs them | — | **missing**: its 3 jobs died on broken GPU nodes; waits for its owner (hand-off 183140) |
| mixed guard, control side | control on the image + transcription set (500 questions), unchunked | 195763 (s42), 195784 (s43) | s42 done: judge .664; s43 relaunched (node fault) |

## Gate 1 — plumbing: PASS (jobs 195755 and 195765, 2026-12-10, decides nothing)

Training smoke = 20 steps = 1,280 rows of the arm-Q finetune, seed 42; its control is the same smoke of the control
finetune (job 194988: same seed, same rows, no question). Read smoke = the 6 reads of `scripts/qcomp/eval_q.sbatch` on
the smoke model, 20 questions each.

| check | arm Q smoke | control smoke (194988) | verdict |
|---|---|---|---|
| config differences vs the recorded finetune | 5, all on the allow-list (question flag, start model, 2 dtype fields, smoke step count) | — | OK |
| "You are using a query-dependent collator." in the log | 1 | 0 | OK |
| training loss ↓ at step 10 / step 20 | .518 / .487 | .515 / .519 | OK (at or below) |
| gradient norm, step 10 / 20 | .26 / .17, no NaN | .62 / .40 | OK |
| seconds per step (steady) | 87.4 | 87.9 | same |
| 6 reads: exit code, rows, judge on every row, unparseable | 6 × 0, 20 each, yes, 0 | — | OK |
| slots per question, with / without the question (same 20 questions) | documents 390.8 / 379.8 (+2.9%), text 44.1 / 42.0 (+5.0%) | — | as G0 measured |

**What it means:** the finetune and its reads run end to end with the question in the compressor. Nothing here measures
quality: 20 steps and 20 questions are only a plumbing check.

## G0 — slot budget and placement: PASS (job 195754, 2026-12-10, start model, A100)

Pages built through the finetune / eval path (`MultimodalFineTuningCollator.example_chunks`), PX 1,003,520, 8 tokens
per slot. "Slots per page" = `<MEM>` vectors per page (lower = stronger compression). Inflation = extra slots the
question prefix `"Query: <q>\n Document: "` adds to a page.

| set (rows) | pages | slots per page, no question | slots per page, with question | inflation, median per page (total) | question ×20 inflation (counter check, ≥ 20%) | image slots inside the image grid | text slots sitting on the question | verdict |
|---|---|---|---|---|---|---|---|---|
| documents, finetune rows (20) | 80 | 120.0 | 122.3 | **+1.7%** (+1.9%) | +25.6% | 9,783 / 9,783 | — | PASS (bar 5%) |
| documents, eval set (20) | 80 | 108.5 | 110.7 | +1.9% (+2.0%) | +25.7% | 8,852 / 8,852 | — | reported |
| photos, finetune rows (20) | 20 | 42.1 | 44.9 | +5.3% (+6.4%) | +55.3% | 897 / 897 | — | reported, never a stop |
| text, eval set (20) | 20 | 56.8 | 58.9 | +4.6% (+3.7%) | +67.1% | — | 47 / 1,177 (4.0%) | reported, never a stop |

Plumbing: `torch_call` (with `assert_consistent_n_mems`) passed on all 80 rows; the longest finetune decoder prompt
with the question is 622 of 1,024 tokens; one compress call on a mixed batch (documents + photo + text row) returned
577 finite vectors with the question, 560 without.

**What it means:** on documents the question costs about 2 more slots per page (+2%), so a documents score difference
cannot come from a bigger slot budget. Image slots never sit on the question; on text, 4% of slots do. Photo budgets grow
about 5-6%, so a photo GAIN will be checked against the slot growth measured on the full eval files (law, guard rule).

## X — what the question costs at question time (job 195756, 2026-12-10, one A100, decides nothing)

30 questions per set, all of a question's pages in one compress call, control weights (`ft_P_s42`), median of 3 runs.
With question-free compression the pages are compressed once and stored, so at question time the compression cost is 0.
With the question, every question compresses all its pages again.

| set | pages per question | slots per question, no question / with question | compression time per question, no question ↓ (ms) | compression time per question, with question ↓ (ms) | query-time compression ↓ with a stored index / with the question (ms) | index reusable |
|---|---|---|---|---|---|---|
| documents (4 pages) | 4 | 433.6 / 443.6 | 426 | 429 | 0 / 429 | no question: yes · with question: **no** |
| photos | 1 | 52.4 / 56.3 | 100 | 100 | 0 / 100 | yes · **no** |
| text (one passage, CML 4096) | 1 | 52.5 / 54.7 | 74 | 74 | 0 / 74 | yes · **no** |

The unchanged `scripts/bench_compress_cost.py` gives 112.6 ms per documents page at batch 1 (65.3 ms per page at batch
8), the same scale as 107 ms per page above.

**What it means:** the question itself makes compression no slower (+0.6% on documents). The whole cost is that the
pages can no longer be compressed ahead of time: about 0.43 s of extra GPU work per documents question (4 pages), 0.1 s
per photo question, 0.07 s per text question, every time a question is asked.

