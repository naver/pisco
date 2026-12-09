Owner, 2026-12-09, pisco chat: "nothing about qury compression?", then "prepare a camp for the query comprssion".

Question: does query-dependent compression (OSCAR style: the question is also fed to the compressor, so the page's
<MEM> slots are written for that question) make the slots better on the current model, measured fairly, and is the
gain worth losing the reusable index (every new question means compressing its pages again)?

What is known:
- Only test so far: 2026-10-13, job 172297 (EXPERIMENTS.md lines ~142-189): question fed at FINETUNE only, on the
  old stage 2 (before the spread slot layout), 500 questions, one seed, old judge prompt: judge .468 vs .488, closed
  "no gain". docs/review_2026-11-18.md lists "query-dependent compression from stage 2" as never validly tested.
  docs/literature_scan_2026-11.md 3.7 and item 5: papers favour question-free slots plus a question-time choice; no
  paper compares the two at equal compute on documents.
- Start checkpoint, held fixed (same as campaign longread, drafted the same day): the fp32 stage 2 of campaign
  rebuild, expQ/rebuild/P/model (hand-off 227024). Its ordinary finetunes are the control and already exist:
  expQ/rebuild/ft_P_s42/model, ft_P_s43/model (scripts/rebuild/ft.sbatch: 28k rows, bs 1 x accum 64, lr 2e-5,
  ~11 h on one A100). Judged at cap 32: documents .649 / .645, photos .684 / .679, text .717 / .719
  (uncompressed decoder .809 / .717 / .807).
- Code: the finetune switch is the Hydra append form `+collator_kwargs.query_dependent=true` (a plain override
  failed once, job 171696). The eval takes env QD=1 since 2026-12-09 (eval_mm_4b.sh: passes --query_dependent to
  scripts/eval_mm_docqa.py, files `_qd`, factor query_dependent=1; default runs byte-identical, stub-tested). The eval
  builds prompts through MultimodalFineTuningCollator.example_chunks, so training and eval add the question the same way.
- Confounds found in the code, to settle BEFORE any arm is judged: (1) on images the question prefix is prepended to
  the image span and counts toward its <MEM> budget (pisco/mm_utils.py:199-203), so a page gets more slots with the
  question than without; on text, preprend_query_to_docs adds it before chunking, so it also takes chunk room and
  slots. (2) Under the spread layout (PISCOConfig.compressor_mem_layout) slots are spread over the whole chunk,
  prefix included, so some slots sit on the question rather than on the page. (3) The 2026-10-12 code path predates
  the spread layout and the 1,003,520 px budget: shake it out (counts equal, no crash) before training.
- Possible tiers: finetune-only from the fp32 stage 2 (cheap, control exists); then, only if that is promising, a
  stage 2 whose rows put a question in the compressor input (stage-2 tasks have no question today; ~35-40 GPU-h plus
  finetunes) — an owner checkpoint between the two.
- Report the cost next to the score: compression time per question with and without the question
  (scripts/bench_compress_cost.py, docs/latency.md), since the method gives up compress-once-store.

Answer cap: the same raised cap as campaign longread (hand-off 8d45d0; eval_mm_4b.sh env MNT, default 32). The control
evals at that cap are the same files for both campaigns (expQ/rebuild/ft_P_s4{2,3}/eval/*_mnt<N>*.json): run once,
reuse, never launch a duplicate while the other campaign's identical cell is queued or running.

Owner rules that bind: one variable per round; judge-scored gates (Qwen3-8B rubric, paired, scripts/paired_judge.py);
every capability tested on text, image and mixed documents; probe before training where a cheap inference probe can
answer; no route-then-expand / raw-page expansion proposals; never compute on the login node. Campaign longread runs at
the same time on the same GPUs.
