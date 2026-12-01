# CODE REVIEW — campaign rebuild — 2026-12-01_1900   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (5): scripts/rebuild/build_long100.py, scripts/rebuild/cued_pair.py, scripts/rebuild/cued_recall.py, scripts/rebuild/cued_recall.sbatch, scripts/rebuild/long100.sbatch
Changed during this wake by someone else, reviewed apart: scripts/rebuild/l_labels.py, scripts/rebuild/l_labels.sbatch

The change adds a long-page builder, a cued-readout runner and pairing script, and two sbatch launchers for gate 1 of arm W. It also changes l_labels (an unparseable-verdict bar and a gold-refusal option) outside the wake. I found no bug that would crash a run or corrupt a number, so it looks safe to run.

2 finding(s): 0 critical · 2 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/rebuild/cued_recall.sbatch:6 | A job with several passes loads a second 4B PISCO model into host RAM under --mem=10G, and the old model is freed only by `del model` (the collator still holds tokenizer references). The existing recall.sbatch also uses 10G, but it loads one model per job. If W and K passes run in one job the host-RAM peak is higher, and an out-of-memory kill would only show up on the K passes, after the W passes have been written. This is a risk I could not confirm. | Request --mem=16G, as scripts/longdoc/mem_recall.sbatch does, or run W and K in separate jobs. |
| suggestion | scripts/rebuild/cued_pair.py:77 | If a pass has zero rows after the `query_id` join (an empty or mismatched `--limit` plumbing directory), the `/ len(rows)` division raises ZeroDivisionError. The crash happens before any verdict is written. | Skip the pass or exit with a clear message when `rows` is empty. |
