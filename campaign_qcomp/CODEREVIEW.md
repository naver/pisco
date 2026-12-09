# CODE REVIEW — campaign qcomp — 2026-12-10_0243   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (6): scripts/qcomp/bench_qd.py, scripts/qcomp/bench_qd.sbatch, scripts/qcomp/ft_qd.sbatch, scripts/qcomp/shakeout.py, scripts/qcomp/shakeout.sbatch, scripts/qcomp/eval_q.sbatch

The change adds six new qcomp scripts: a bench, a feasibility gate, a query-dependent finetune launcher and a six-set eval chain. I read them against the eval path in `eval_mm_docqa.py`, `eval_mm_4b.sh` and the collator's `example_chunks` and found no bug that would crash a run or corrupt a result.

0 finding(s): 0 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
