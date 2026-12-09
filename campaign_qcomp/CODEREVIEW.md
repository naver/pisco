# CODE REVIEW — campaign qcomp — 2026-12-10_0743   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/qcomp/health_q.sbatch

The change adds a CPU-only SLURM script that runs the existing `cell_health.py` on every `*.json` in the given eval directories. I found nothing that would crash it or corrupt a number, apart from one fragile spot: a non-result JSON file in an eval directory would abort the whole run.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/qcomp/health_q.sbatch:24 | The loop takes every `*.json` in each eval dir, but `cell_health.py` reads `d["records"]` and `d["summary"]` from each file. If a dir holds any other JSON (a previous health_*.json, a config, a partial or rescore file), it raises KeyError. The run exits non-zero before the `--json` output is written, so no health numbers come out for any file. | Filter the glob to result files (for example skip `health_*`), or make cell_health skip files without `records` instead of crashing. |
