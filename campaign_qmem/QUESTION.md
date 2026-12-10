Owner, 2026-12-10, pisco chat. Earlier "prepare a camp for the query comprssion" (2026-12-09) was read as OSCAR
(question fed to the compressor) and campaign qcomp tested that; the owner then said: "oh this is like oscar then !!
but this is not whant i want. i want the document compression independant of the query." Asked what "query
compression" meant, the owner chose: "A (but some part of the prompt may be not compressed)" = compress the question
itself into slots too; then, in a three-question form: which part becomes slots = "The question only"; which part stays
plain text = "Answer instruction" (the chat template and the system prompt that says how to answer); what it is for =
"One uniform design" (every input, documents and question, goes through the same slots, even when short; measured on
our current sets).

Question: can the question itself be given to the decoder as <MEM> slots (compressed on its own, without the
documents; documents compressed without the question, as today), with only the template and the answer instruction in
plain text, at no loss of accuracy against today's plain-text question — and at what tokens-per-slot rate for the
question?

What exists (2026-12-10, uncommitted until the unit tests pass; stub- and unit-tested in the pisco chat):
- `MultimodalFineTuningCollator(compress_query=True, query_compr_rate=N)`: the question becomes ONE text chunk of its
  own, n = len(question tokens) // N + 1 slots (N default = compr_rate 8), appended after the documents' chunks; the
  decoder prompt keeps "Background: Document j: <MEM>... Question: " and the question's words are replaced by its
  <MEM>s; the teacher (KD) prompt keeps the question raw; refused with query_dependent. Off = old batches token for
  token. Finetune switch: the Hydra append form `+collator_kwargs.compress_query=true` (and
  `+collator_kwargs.query_compr_rate=N`), as `query_dependent` needed (job 171696).
- Eval: `scripts/eval_mm_docqa.py --compress_query [--query_compr_rate N]` through the same helper
  (`query_chunks`), so training and eval build the same prompt; `eval_mm_4b.sh` env `QC=1 [QCR=N]` (files `_qc` /
  `_qc<N>`, factors compress_query / query_compr_rate; default runs byte-identical, stub-tested).
- Question length: about 10-15 tokens on the documents set (the question prefix added 1.7-1.9% slots per document
  page in campaign qcomp's G0, job 195754), so at rate 8 a question becomes 2-3 slots: the gain in prompt length is
  negligible; the point is one uniform design, and the risk is losing the exact wording (which number, which entity).

Held fixed, as campaigns longread and qcomp: start = the fp32 stage 2 `expQ/rebuild/P/model`; control = its ordinary
finetunes `expQ/rebuild/ft_P_s42/model`, `ft_P_s43/model` (scripts/rebuild/ft.sbatch, 28k rows, bs 1 x accum 64,
lr 2e-5, ~11 h on one A100). Control evals at the raised answer cap (512) come from campaign longread's arm C
(`expQ/longread/ctl_P_s4{2,3}/eval/`, uncompressed in `expQ/base_qwen35_4b/eval/`): read them, never launch twins.
Campaign qcomp's mixed-set control cells (`eval_data/slotcheck_docqa_imgtext_500`, `expQ/qcomp/ctl_P_s4{2,3}`) may be
read too. Sets: documents `eval_data/mm_docqa_1500_1m`, photos `mm_naturalqa_1500`, text `text_mrqa_ood_1500`
(CML=4096), mixed `slotcheck_docqa_imgtext_500`; PX=1003520; judge Qwen3-8B rubric, paired (scripts/paired_judge.py).

A cheap inference probe exists before any training: evaluate the control finetunes with QC=1 (no training) on the three
house sets — the zero-shot cost of reading the question from slots (stage 1/2 trained text autoencoding, so the
compressor can encode short text; the decoder never read a question from slots).

Owner rules that bind: one variable per round; judge-scored paired gates; every capability tested on text, image and
mixed documents; probe before training; no route-then-expand / raw-page proposals; document slots must stay
question-free (no OSCAR); never compute on the login node. Campaigns longread (running) and qcomp (closing after one
free read) share the repo, GPUs and login.
