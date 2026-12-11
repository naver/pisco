# CODE REVIEW — campaign qmem — 2026-12-11_1702   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (4): scripts/qmem/attn_probe.py, scripts/qmem/round2.sbatch, scripts/qmem/round2_build.py, scripts/qmem/round2_report.py
Changed during this wake by someone else, reviewed apart: scripts/firstshot/attach.py, scripts/firstshot/check_transcription.sbatch, scripts/firstshot/cpu.sbatch, scripts/firstshot/dryrun.py

The wake adds the round-2 inference probes: question-swap and rebuilt-question set builders, an attention probe, a launcher and a readout. The build script has a name-shadowing bug that crashes the swap phase on its first call, so the smoke and build runs fail until it is fixed. I found nothing else wrong in the wake's files or in the four other loop's first-shot files.

1 finding(s): 1 critical · 0 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| critical | scripts/qmem/round2_build.py:94 | In `page_keys`, `col = split.data.column("doc_images")` makes `col` a local variable holding a pyarrow ChunkedArray, which shadows the module-level helper `col(split, name)`. The next line `docs = col(split, "docs")` then calls the ChunkedArray and raises TypeError ('ChunkedArray' object is not callable). The swap phase calls `page_keys` first, so both the smoke phase (exit 4) and the build phase crash before any set is written, and the dependent read phase never runs. | Rename the local variable (e.g. `imgs = split.data.column("doc_images")`) so `col(split, "docs")` still calls the helper. |

The next wake fixes the critical findings FIRST, or states in STATE.md why one is wrong.
