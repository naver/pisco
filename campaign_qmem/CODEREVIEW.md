# CODE REVIEW — campaign qmem — 2026-12-11_1732   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/qmem/round2_build.py

The wake renamed a local variable in `page_keys` (`col` to `imgs`). This fixes a bug where the local `col` shadowed the module-level `col()` helper, so the later `col(split, "docs")` call would have crashed. The fix is correct and safe to run.

1 finding(s): 0 critical · 1 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/qmem/round2_build.py:94 | `page_keys` reads `split.data.column("doc_images")` and indexes it by the row ids in `idx`. This is only correct while `split` has no index mapping (no prior `select` or `filter`). `load_split` returns the raw loaded split, so it holds today. The text set `eval_data/text_mrqa_ood_1500` also needs a `doc_images` column; I could not check that, and a missing column would raise a KeyError in the swap phase. | Keep `page_keys` on unmapped splits only, or read the column with `split["doc_images"]` and skip the text set if it has no such column. |
