# CODE REVIEW — campaign instr — 2026-12-12_0010   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (6): scripts/instr/eval_instr.py, scripts/instr/g0_check.py, scripts/instr/g0_instr.sbatch, scripts/instr/instr_collator.py, scripts/instr/instructions.py, scripts/instr/read_instr.sbatch

The wake adds a thin wrapper around the document-QA eval that puts a fixed instruction on the compressor side, plus a feasibility check (G0) and two launch scripts. I found no critical bug: the output file names, the record keys and the prompt-consistency checks line up with `eval_mm_4b.sh` and `eval_mm_docqa.py`, so it is safe to run, though I did not confirm the mixed set's code path.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/instr/read_instr.sbatch:46 | The `mixed` set (slotcheck_docqa_imgtext_500, TOPK=8, CML=2048) is read through `eval_instr.py`, which always calls `E.gen_pisco`. I did not confirm that `eval_mm_4b.sh` also uses `gen_pisco` for this set; `eval_mm_docqa.py` has a separate `gen_pisco_mixed`. If the set needs that function, the `I*` reads would use a different generation path than their `none`/`query` twins, and the paired comparison would be skewed. | Before reading the mixed set, check which generator `eval_mm_docqa.py` uses for it and mirror that choice in `eval_instr.py`, or leave `mixed` out of the supported sets. |
