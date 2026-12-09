# CODE REVIEW — campaign longread — 2026-12-10_0421   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/longread/ft_long.sbatch

The wake added one launcher, scripts/longread/ft_long.sbatch. It mirrors scripts/rebuild/ft.sbatch for control P with long-row data and larger collator limits (topk 40, decoder_max_length 6144), and checks the config against the control's own config, so I found no crash or wrong-number risk. It should be safe to run; I read only the two launchers and a grep of the collators and did not open the data or CAMPAIGN.md.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/longread/ft_long.sbatch:30 | The existence checks for the start model and the data directories that rebuild/ft.sbatch has are gone. If data/longread_docpages_v1 or the start model is missing, the job still queues, loads, and only fails inside train.py after the config check passes. A requeue also reopens stdout.txt through tee without append, so the first attempt's log (including the LOSS lines) is overwritten. | Add the `[[ -f $START/config.json ]]` and per-data-dir `-d` checks before launching (skipped in cfg mode), and use `tee -a` for stdout.txt. |
