# Instruction compression — a fixed instruction on the compressor side (campaign instr)

Rewritten whenever a gate decides. Law: `campaign_instr/CAMPAIGN.md`. Live state: `campaign_instr/STATE.md`.

## The question
Does a **fixed instruction** given to the compressor — the same text for every page and every question, never the
question — make a page's `<MEM>` slots better for answering? The slots stay question-free, so a page is still
compressed once and reused for any question. How much of the question-aware (OSCAR) gain can it get?

The instruction goes where the question went in campaign qcomp: `"Query: <instruction>\n Document: "` before each page
on the compressor side. The decoder still gets the real question. Only the words change, never the frame.

| id | instruction (fixed string) | role |
|---|---|---|
| I0 | "A question will be asked about this document." | format control: same frame, no content |
| I1 | "Keep the key facts, numbers and names of this document." | generic |
| I2 | "Record every number, name and table cell exactly." | numbers first (numeric answers are the weak spot: .542 compressed vs .795 uncompressed) |

The band to read in (recorded, documents, judge accuracy, answer cap 512): OSCAR models with the real question
.770 / .702 (seeds 42 / 43), the same models with no prefix .619 / .623, the ordinary finetunes .650 / .646,
uncompressed decoder .824. Near .62 = the instruction is useless; near .77 = it carries most of the question's gain.

## Status (2026-12-12 08:30)
- **Feasibility check G0 passed** (job 196759, 100 documents questions, OSCAR model seed 42). The instruction can sit
  on the compressor side through new files only (`scripts/instr/`, no shared file edited):
  - the new reader with the row's own question gives the same answers as the house eval with the question: 100 / 100
    answers, slot counts and prompt tokens identical; and 100 / 100 equal to the recorded pre-merge file (job 195793);
  - the decoder prompt does not change except for the instruction's own slots: +2 slots on every page with I1
    (400 / 400 pages), the rest of the prompt identical on 100 / 100 questions;
  - the instruction reaches the compressor: slots per page 92.9 → +2.15% with I1, +33.4% with I1 repeated 20 times.
- Code (`scripts/instr/`): `instructions.py`, `instr_collator.py`, `eval_instr.py`, `read_instr.sbatch`,
  `g0_instr.sbatch`, `g0_check.py`. `ft_instr.sbatch` (round 2) is not written yet.
- Queued: documents reads, 1,500 questions each, for OSCAR seeds 42 and 43 (no prefix / question / I0 / I1 / I2) and
  for the ordinary finetunes seeds 42 and 43 (no prefix / I0 / I1 / I2). One job per model.

## Table 1 — the zero-shot probe (round 1)
Judge accuracy ↑ = share of answers the Qwen3-8B rubric judge marks correct. Differences are paired per question,
95% bootstrap CI, exact McNemar p. Compression: 8 tokens per slot, about 107.7 slots per document page.

| model | prefix | set | n pairs | judge acc ↑ | same model, no prefix ↑ | difference (95% CI, p) | share of the question's gain filled | uncompressed ↑ | slot growth % | answers at cap ↓ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (no read yet) | | | | | | | | | | | | |

Numeric vs non-numeric answers: not read yet.

## Table 2 — the training gate (round 2, behind the owner's go-ahead)
Not started.
