# CODE REVIEW — campaign longread — 2026-12-10_0251   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (4): scripts/longread/audit_long_rows.py, scripts/longread/audit_long_rows.sbatch, scripts/longread/build_long_rows.py, scripts/longread/build_long_rows.sbatch

The change adds a CPU-only builder that pads a seeded subset of finetune rows with distractor pages (10, 20 or 40 pages), and an auditor that runs the real finetune collator over the result. I read both against the collator, the tokenizer factories, the image-processor loader and the control config; I found no crash or result-corrupting bug, so it looks safe to run.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/longread/audit_long_rows.py:70 | The same-row check compares the arm collator (decoder_max_length 6144) on the built row with the control collator (decoder_max_length 1024, from training_config.yaml) on the source row. A source row whose prompt is over 1024 tokens is truncated by the control but not by the arm, so same_ids will report a mismatch that comes from the length cap rather than from a build error. A low same_ids count could therefore be read as a build bug when it is not. | Report how many of the same-row mismatches have a control prompt of at least 1024 tokens, or compare with the control's decoder_max_length raised to match. |
