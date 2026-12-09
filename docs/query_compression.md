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

## Status (2026-12-10 02:30)

| step | what it answers | job | state |
|---|---|---|---|
| G0 feasibility | does the question add slots (unfair budget)? do image slots stay on the image? | 195754 | **PASS** |
| gate 1 smoke | does the query-dependent finetune run (20 steps = 1,280 rows)? | 195755 | running |
| X cost | compression time per question, with vs without the question | 195756 | running |
| gate 2 | judge accuracy, arm Q − control, both seeds | — | after the smoke: two finetunes (~11 h each) + evals |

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
