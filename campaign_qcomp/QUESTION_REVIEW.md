# QUESTION REVIEW -- 2026-12-09_1747   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 538704625ad72f92. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** Yes: the planned comparison can settle the question. Two finetunes with the question also fed to the compressor are compared with the two existing ordinary finetunes from the same start, on the same 1,500 document questions per seed, at both seeds, with photo, text and mixed guards and a check that the question does not quietly add slots. One small gap: the timing script, run unchanged, measures one image page with no question and cannot time text, so the cost per question must be timed in the campaign's own wrapper or reported as not measured.

## What decision is this campaign for?
Switch to query-dependent compression (the question also goes into the compressor at finetune and at serving, so each new question means compressing its pages again), or keep today's question-free compression with its reusable index.

## Can an outcome of these arms change it?
**yes**. The question-fed finetune starts from the same checkpoint as the existing ordinary finetunes and uses the same recipe. The only change is the question in the compressor input, and the config check kills a run on any other difference. Both are judged on the same 1,500 document questions at both seeds, with photo, text and mixed guards. A gain of 3 points or more at both seeds would send a candidate to the owner. A tie or a loss keeps question-free compression and closes the costlier stage-2 step.
> **PASS = documents ≥ +3 pt with the CI above 0 and above the seed floor at BOTH seeds**, and neither photos nor text

## What is missing?
- Advice: The cost cell should time compression with the question prefix added, and should also time text passages. The compression benchmark, run unchanged as the law asks, times one image page with no question and cannot time text. So the wrapper under scripts/qcomp must do those two timings itself, or the cost line should say they were not measured. The owner weighs the score against the cost of compressing pages again for every question. The law asks for a cost per question with the question prefix, for documents, photos and text. The benchmark as written gives only a question-free image-page time. The decision can still be taken from a near-equal per-page time times pages per question, so this does not block.
  > Input = one real eval page at each pixel budget: <|vision_start|> <|image_pad|>*N <|vision_end|> followed (scripts/bench_compress_cost.py)
