# CODE REVIEW — campaign longread — 2026-12-10_0551   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/longread/dctl.sbatch

The change adds a CPU-only sbatch control. It reruns length_effect.py on arm U's recorded files and checks the result against the recorded D within 0.1 pt, and checks that a file paired with itself gives exactly 0. The argument parsing, JSON keys (mean, n, pos, neg) and exit codes all match length_effect.py, so it is safe to run, and a failure would only make the control report FAIL.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/longread/dctl.sbatch:8 | The SBATCH --output directory expQ/longread is created only by the mkdir inside the script (line 13). If expQ/longread does not exist when the job is submitted, Slurm cannot open the output file and the job fails without a log. I could not list the directory (the search timed out), so this is unconfirmed. | Run mkdir -p expQ/longread before sbatch, or confirm the directory already exists. |
