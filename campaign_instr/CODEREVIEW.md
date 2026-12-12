# CODE REVIEW — campaign instr — 2026-12-12_1140   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/instr/gate1_stats.py

The change adds one stdlib-only reporting script, `scripts/instr/gate1_stats.py`, which prints gate-1 side numbers (accuracy, growth, gap fill, numeric vs non-numeric) from the eval result JSONs. It only reads result files and is safe to run. I found no bugs, though I did not confirm the name of the instr result files.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/instr/gate1_stats.py:45 | The glob `mm_docqa_*_mnt{cap}_{set}.json` and the `none`/`query` split (starts with `mm_docqa_pisco_`, contains `_qd_`) fit the `eval_mm_4b.sh` suffixes (`_qd`, then `_mnt512`). I could not confirm that `eval_instr.py` writes `mm_docqa_instr-I*_..._mnt512_<set>.json`, because its output name did not show up in my grep. If the name differs, the instr rows are silently dropped from the table. | Check that the file names `eval_instr.py` writes match the glob and the `instr-([^_]+)` label regex, and print a warning when no instr file matches. |
