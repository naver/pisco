# CODE REVIEW — campaign qmem — 2026-12-15_2003   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (6): scripts/qmem/eval_qr.sbatch, scripts/qmem/ft_qr.sbatch, scripts/qmem/restate_build.py, scripts/qmem/restate_build.sbatch, scripts/qmem/restate_read.py, scripts/qmem/restate_strip.py

The change adds arm QR (restate-then-answer) scripts: a data builder that rewrites only the label column, a finetune launcher, an eval launcher that strips the restated question before the judge, and a read-out script. I traced them against eval_mm_4b.sh, eval_mm_docqa.py, paired_judge.py, ft_mm_4b.sh and the source datasets, and found nothing that would crash a run or corrupt a number; I did not run any of it.

0 finding(s): 0 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
