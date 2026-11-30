# CODE REVIEW — campaign rebuild — 2026-11-30_1800   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (2): scripts/rebuild/l_labels.py, scripts/rebuild/l_labels.sbatch

The change adds an arm-L pipeline that dumps the teacher labels of the finetune rows, judges them with the Qwen3-8B rubric judge and plants 100 known-right and known-wrong control rows per set. It then counts refusals as wrong and builds cleaned datasets. I traced the record keys, the row-count checks, resume behaviour and exit codes against `mmrl_teacher_split.py`, `judge_mm_docqa.py` and `reward.py` and found no crash or number-corrupting bug, so it is safe to run. I did not run it.

2 finding(s): 0 critical · 2 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/rebuild/l_labels.py:101 | The health check does not gate on `judge_unparseable`. `judge_mm_docqa.py` turns an unparseable verdict into 0, and `build` then drops that row. If the judge's JSON parsing fails often on long Docmatix-style answers, many good rows would be silently dropped. The planted rows could still pass. | Fail `check` (or at least print a loud warning) when `judge_unparseable` exceeds a small fraction of the rows, for example 1%. |
| suggestion | scripts/rebuild/l_labels.py:118 | `is_refusal` is a broad regex (`cannot`, `no information`, `not clear`, and others). It also drops rows whose correct teacher label legitimately contains those words, such as long Docmatix answers or golds that are themselves non-answers. The `reward.py` docstring says refusals should be kept when the gold is a non-answer, but `final` overrides every refusal. This could skew the source mix of the cleaned set. | Skip the override when the gold also matches `is_refusal`, or review the per-source refusal counts from the smoke run before the full run. |
