Owner, 2026-12-11, pisco chat: "another interesting point: on oscar-type compression, putting the query during
compression help a lot. does it mean compressing with an instruction could help?" — then, to the proposal of a small
campaign (zero-shot probe first, a training round behind the owner's go-ahead): "yes draft it."

Question: does giving the compressor a FIXED instruction (the same text for every page, never the question) make the
page slots better for question answering, keeping compress-once / reuse-for-any-question (the owner's rule: document
slots must not depend on the question)? How much of the question-aware (OSCAR-style) gain can a fixed instruction get?

What is known:
- Campaign qcomp (closed 2026-12-10, `campaign_qcomp/`, `docs/query_compression.md`): question fed to the compressor
  at finetune and eval (`+collator_kwargs.query_dependent=true`, eval env `QD=1`), from the fp32 stage 2
  `expQ/rebuild/P/model`. Documents judge accuracy at cap 512, n 1,500 paired: .770 / .702 (seeds 42 / 43) vs the normal
  finetune .650 / .646 = +12.0 [+9.8, +14.2] / +5.6 [+3.5, +7.7]. The same models read WITHOUT the question: .619 /
  .623 (−3.1 / −2.3 vs the normal finetune): the gain is the question's content, not the format or extra training.
  Models: `expQ/qcomp/ft_qd_s42/model`, `ft_qd_s43/model`. Normal finetunes (the control): `expQ/rebuild/ft_P_s4{2,3}/model`,
  their cap-512 reads in `expQ/longread/ctl_P_s4{2,3}/eval/` (uncompressed decoder in `expQ/base_qwen35_4b/eval/`).
- The weak spot a fixed instruction could target: numeric answers .54 compressed vs .80 uncompressed
  (docs/review_2026-11-18.md).
- How the question enters the compressor today (`pisco/mm_collator.py`, `doc_segments` / `preprend_query_to_docs`):
  "Query: <q>\n Document: " before each image span and each text document; that prefix counts toward the page's <MEM>
  budget (`pisco/mm_utils.py:199`; +1.7-1.9% slots per document page for a ~12-token question, campaign qcomp G0); under
  the spread layout image slots tile the image grid only, text slots spread over the prefix too.
- Code constraint: no edit to shared training / eval files while a campaign has cells running or queued (CLAUDE.md,
  owner 2026-12-10). A zero-shot probe that puts a fixed instruction on the compressor side while the decoder keeps the
  real question needs a NEW script (e.g. `scripts/instr/eval_instr.py` reusing `scripts/eval_mm_docqa.py`'s functions);
  a training arm needs a collator option, which is shared code: a hand-off to the pisco chats, written when no campaign
  runs. Any pairing across commit 9ac6bf7 (2026-12-11 merge) needs one identity cell (known_issues of longread / qmem).

Suggested plan (the owner agreed to its shape; the law decides details):
1. Zero-shot probe, inference only: the OSCAR-trained models with a fixed instruction in place of the question on the
   compressor side (a few instructions: generic "key facts, numbers and names", numbers-first "every number, name and
   table cell exactly", ...), the decoder given the real question; plus the normal finetune with the same instruction
   (control: an untrained compressor may be hurt). Bands: near .62 (no question) = useless, near .77 (question) = large,
   between = partial. Caveat: the OSCAR model never saw a fixed instruction, so a null here is weak, a gain meaningful.
2. Only on the owner's go-ahead: a finetune with ONE fixed instruction in every compressor input vs the normal
   finetune, both seeds (one variable), from the same fp32 stage 2.
3. Later, not in this campaign: several instructions per page, each with its own slots.

Owner rules that bind: one variable per round; judge-scored paired gates (Qwen3-8B rubric, `scripts/paired_judge.py`);
every capability tested on text, image and mixed documents; probe before training; no route-then-expand / raw-page
proposals; document slots stay question-free; never compute on the login node. Live sibling campaigns longread
(seed-43 finetune running) and qmem (round-2 probes) share the repo, GPUs and login.
