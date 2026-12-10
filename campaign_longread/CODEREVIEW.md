# CODE REVIEW — campaign longread — 2026-12-10_1851   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/longread/eval_multi.sbatch
Changed during this wake by someone else, reviewed apart: scripts/qmem/ft_qc.sbatch

eval_multi.sbatch runs several eval_seq groups in one job, then health-checks the files that job judged. ft_qc.sbatch copies the control finetune and adds only `compress_query=true`. I found no crash or wrong-number bug, only two health-check risks in eval_multi, so both launchers are safe to run.

2 finding(s): 0 critical · 2 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/longread/eval_multi.sbatch:24 | The health check reads only files that have a `.judge` marker from this job. If a group's judge fails, `eval_mm_4b.sh:91` prints '!! judge failed' but still exits 0. That file gets no marker and is silently left out of health. If every judge fails, F is empty, the health step is skipped and the cell ends with `EXIT CODE 0` and no health at all. | Exit non-zero when the judged-file count is lower than the number of groups that returned rc=0, or at least when it is 0. |
| suggestion | scripts/longread/eval_multi.sbatch:26 | `--cap` uses the job-level `MNT`, defaulting to 512. A group can set `MNT=` as a KEY=VAL token, or the job can leave MNT unset so `eval_mm_4b.sh` runs at 32 and writes files without the `_mnt` suffix. Health then checks every file against the wrong cap, so its cut-answer statistics for those files can be wrong. | Launch with `--env MNT` set to the same value in every group, or have the script refuse a group whose KEY=VAL tokens change MNT. |
