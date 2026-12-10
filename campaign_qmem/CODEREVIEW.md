# CODE REVIEW — campaign qmem — 2026-12-10_1832   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (6): scripts/qmem/eval_qc.sbatch, scripts/qmem/g0_qslots.py, scripts/qmem/g0_qslots.sbatch, scripts/qmem/identity_read.py, scripts/qmem/probe_question_ae.py, scripts/qmem/probe_question_ae.sbatch

The change adds the qmem gate (G0), a question read-back probe, an eval launcher that runs all sets in one job, and an identity check; all call the current collator and eval APIs correctly. I found no crash or wrong-number risk; one gate threshold may fail spuriously, which is a suggestion only.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/qmem/g0_qslots.py:215 | The known-positive check (d) repeats the question 20 times, but query_chunks cuts the chunk at compressor_max_length (256 for the documents sets). At rate 8 the repeated question is capped near 33 slots, so a question of about 30 or more tokens (4+ slots) gives under 10x. If the median document question is that long, the gate exits 4 (instrument FAIL) although the counter is fine. | Compare against min(20x, the cap-limited expected slots), or repeat the question only up to compressor_max_length before computing the ratio. |
