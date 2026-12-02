# CODE REVIEW — campaign rebuild — 2026-12-02_1500   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (1): scripts/rebuild/recall_fifths.py

The change adds a stdlib-only report script that computes page word recall by fifth of the page, per model, with a paired bootstrap CI against a base model. I read it against `analyze_mem_recall.norm` and `recall`. The import path, record keys and `None` handling all line up, and I found nothing that would crash or corrupt numbers, so it is safe to run.

0 finding(s): 0 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
