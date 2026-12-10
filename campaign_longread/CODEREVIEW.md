# CODE REVIEW — campaign longread — 2026-12-10_1721   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/longread/health.sbatch
Changed during this wake by someone else, reviewed apart: eval_mm_4b.sh, pisco/mm_collator.py, scripts/eval_mm_docqa.py, scripts/expmon_factors.py, test_mm_collators.py

The wake added a CPU-only health-check launcher (`health.sbatch`). Separately, someone else added a `compress_query` option that turns the question into its own `<MEM>` slots, in the collator, the eval script, the eval launcher and the factors map. I traced the option through training and eval and found no bug.

0 finding(s): 0 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
