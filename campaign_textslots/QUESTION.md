# Question for campaign textslots

The owner's words (pisco chat, 2026-12-24): "text slots first". They answer this choice, put to him the same day in
`docs/eval_power_proposal.md` section 6: "which bet first, text slots (measured +5.0, 1.5× the slots) or decoder
reinforcement learning".

**Each page's own words, transcribed once offline and compressed into extra `<MEM>` slots beside the page's image
slots, gave +5.0 pt on documents with a model that was never trained to read them. Does a model TRAINED on pages that
carry both kinds of slots gain at least 5 pt on documents over the reference finetunes at both seeds, is that gain
more than the same number of extra image slots gives, and what does it cost at indexing time?**

The decision it serves: whether the page transcription becomes part of the default input of the next chains.

## What is already measured (do not re-run; sources to quote)
- The untrained read (campaign slotcheck, check 3, `docs/slot_checks.md` lines 125 to 176; model R seed 42 =
  `expQ/ft_mm_4b_184778/model`, answer cap 32, 8 tokens per slot for images and for text): image + transcription
  .667 against image only .617 = **+5.0 pt [+2.5, +7.6]**, n 1,000 over two reads of 500 new questions each (+4.6,
  +5.4), one model seed. Transcription only: −13.7 pt [−17.1, −10.3]. Slots per question 654 against 431 (1.52×).
  By source: InfoVQA +6.6, MP-DocVQA +7.5, SlideVQA +0.9. The whole gain sits on the 878 questions whose answer
  string is in the transcription (.646 → .703); elsewhere 0.
- That model was finetuned on page images and photographs only: its decoder never saw text slots in the finetune.
- More image slots without training, same questions family (campaign lowrate, `docs/lowrate_inference.md`): the
  reference finetunes read at 4 tokens per slot (2× the slots) gain +3.7 / +3.6 pt on 4-page documents (n 1,500) and
  lose 5 pt at 40 pages. So "more slots" alone is worth about +3.7 pt at 2× the slots: the text-slot gain at 1.52× is
  not yet separated from it (no slot-matched test exists).
- Where the loss is (`docs/lost_questions.md`): of 1,500 questions, 118 are lost by all six compressed finetunes
  (infographics, number answers), 448 flip between seeds; two seeds of one recipe differ on 12 to 16% of verdicts; a
  re-run of the same model changes 0 verdicts.
- What the test can see (`docs/eval_power_proposal.md`, `scripts/evalcheck/power.py`): on 1,500 questions a paired
  difference has SE 1.0 pt per seed, 0.77 pt pooled over two seeds; "+3 pt at both seeds" passes a true +3 pt gain
  25% of the time and a true +5 pt gain 95% of the time.
- The reference chain and control of every campaign since 2026-12-04: stage 2 `expQ/rebuild/P/model` (fp32), its
  finetunes `expQ/rebuild/ft_P_s42/model`, `ft_P_s43/model`: documents .650 / .646 at answer cap 512; uncompressed
  decoder .824 on the same 1,500 questions.
- Costs on record: one finetune of 28,000 rows 10.9 to 11.9 GPU-h per seed; a six-set judged read 1 h 46 m; the
  uncompressed Qwen3.5-4B transcription of a page 9 to 12 s on one A100 with the HF path
  (`scripts/slotcheck/transcribe_pages.py`); a vLLM transcription script exists
  (`scripts/firstshot/teacher_transcribe_vllm.py`, used for 24,700 pages of the first-shot set; its speed is in that
  campaign's logs).
- Tools on disk: `scripts/slotcheck/transcribe_pages.py` + `.sbatch` (blocks of 500 questions, `ROUND=r`),
  `scripts/slotcheck/build_text_sets.py` (builds the image / text / image + text eval sets and audits that nothing is
  cut), `scripts/slotcheck/eval_x.sbatch` (reads them through the shared `eval_mm_4b.sh`: image + text = 8 documents
  per question, `TOPK=8 CHUNK=1 CML=256`). Transcriptions of 2,520 eval pages: `expQ/slotcheck/transcribe/`,
  `expQ/slotcheck/transcribe_r2/`. Finetune launchers: `scripts/firstshot/ft_fs.sbatch`, `ft_T.sbatch`.
- The finetune set: `data/mm_ft_docpages_20k_1m_teacher` (20,000 document questions, 4.24 pages per row, so about
  85,000 page images to transcribe) + `data/mm_ft_natural_8k_teacher` (8,000 photographs, no text to transcribe).
- A larger document test (5,000 questions from the original splits of the same sources) is being built
  (`docs/eval_power_proposal.md` option A, `scripts/bigeval/`); it detects 1.5 pt with one seed, 1.2 with two. Its
  pages have no transcription yet.

## Closed, not to be reopened without new evidence
- Compressing the transcription INSTEAD of the image: −13.7 pt.
- More page transcription as a stage-2 target (campaign rebuild, arm S) and better page rebuilding (campaign
  firstshot: +5.2 pt page word recall, 0 pt on answers): no gain on answers.
- A chain trained at 4 tokens per slot: closed by the owner 2026-12-17 (`docs/lowrate_inference.md` section 8).

## The owner's standing rules that bind this campaign
- One variable per arm; two seeds (42, 43) per training arm; paired Qwen3-8B rubric judge
  (`scripts/paired_judge.py`), answer cap 512. A training loss alone decides nothing.
- Probe before training: the inference-only read comes first (here: the untrained image + text read repeated on the
  CURRENT reference finetunes, both seeds, answer cap 512, all 1,500 questions, next to a slot-matched image-only
  read).
- Documents are compressed WITHOUT the question. No route-then-expand, no raw page in the decoder prompt. The
  transcription is made once per page, offline, by the uncompressed decoder; only its slots reach the answer model.
- Every capability is tested on text, images and mixed documents: report photographs and text sets too (they must
  not lose).
- Any added row is checked against the eval sets (`scripts/dedup/page_hash.py`).
- No edit to `pisco/*.py`, `pisco/configs/`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`,
  `scripts/paired_judge.py`, `eval_mm_4b.sh` while a campaign has cells running or queued: new code goes in new files.
- Never compute on the login node; launch only with `expmon launch --exp textslots`.
- Tables: every column names its metric, unit and direction, next to the uncompressed decoder on the same questions,
  with a compression column (tokens per slot, slots per page) and the gap to the uncompressed decoder. This campaign
  adds one: indexing cost per page (seconds, transcription + compression).

## Not decided by the owner (the draft must mark its choices GUESS)
- The GPU-hour budget. Rough parts: transcribing about 85,000 finetune pages (speed to measure first), two finetunes
  on longer rows, the reads.
- The pass bar. The owner was shown three bars (`docs/eval_power_proposal.md` section 5) and has not chosen; the
  standing bar is +3 pt on documents at both seeds, no set lost.
- Which test decides: the 1,500 questions, or the 5,000-question set once it exists.
- The slot-matched control: an inference-only read of the reference at about 1.5× the image slots (5 or 6 tokens per
  slot), or a trained one. A trained control is a second training arm.
- Which stage is trained on text slots: the question finetune only (cheapest, the decoder learns to read them), or
  stage 2 as well.
- Whether the text slots of a page are capped (a dense page's transcription reaches the 1,024-token cap), and at how
  many slots.
- What stands in for the transcription on photographs (nothing, or the teacher description).
- Whether a cheaper transcriber than the uncompressed Qwen3.5-4B is in scope.
- Sibling drafts in this project that also change the question finetune set: campaign textarm (text questions and
  missing page types, drafted, not armed) and campaign passes (stage-2 passes, drafted). One variable per round: say
  how this campaign stays apart from them.
