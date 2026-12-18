# CODE REVIEW — campaign qv — 2026-12-18_2012   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/qgen/gate2_split.py

The change adds a stdlib-only script that reads two judge-scored eval JSON files and prints a paired comparison by answer type (number vs words), plus cap-proxy, slot and page statistics. Its record keys (query_id, answers, prediction, judge, mems_used, n_images, summary.image_compr_rate) match what eval_mm_docqa.py writes, and it touches no training or eval code, so it is safe to run.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/qgen/gate2_split.py:23 | The script joins the two files on query_id alone. If the eval set has duplicate or None query_ids (the eval code uses str(row.get('query_id'))[:12] as a key), later rows overwrite earlier ones. Pairs would then be dropped or misaligned, and n would be lower than expected without any warning. | Print the paired n against each file's record count, and warn when query_ids are not unique. |
