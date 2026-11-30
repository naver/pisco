# CODE REVIEW — campaign longdoc — 2026-11-30_1730   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/longdoc/build_mmlb.py
Changed during this wake by someone else, reviewed apart: scripts/longdoc/build_mmlb.sbatch, scripts/longdoc/eval_seq.sbatch

The wake adds a builder for a second long-document page set from MMLongBench-Doc, plus two launchers (a CPU build job and a sequential eval wrapper). I read it against `longdoc_build.py` and `eval_mnt.sbatch` and found no bug that would crash the run or corrupt results, so it looks safe to run.

0 finding(s): 0 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
