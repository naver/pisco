# Question for campaign textarm (widened 2026-12-24)

The owner's words (pisco chat, 2026-12-24): "go, draft the text arm campaign"; then, after seeing what the finetune
holds, "finetuning must not be only pages"; then "widen the finetune".

**The question finetune (stage 3) holds 20,000 document-page rows and 8,000 photo rows: no text row, no table, web
page, screen or diagram row, no slide. Widen it. Which additions raise the answers, on which sets, without costing
documents or photographs: (a) text questions, where 4,000 rows already gave HotpotQA +9.7 / +9.1 pt, and how many;
(b) questions on the page types that are missing? And of the text arm's two changes (the 4,000 rows; the text chunk
limit 256 → 1,024), which one carries its gain?**

The decision it serves: the default finetune set of the next chains.

## What is already measured (do not re-run; sources to quote)
- What the finetune holds, counted (`expQ/evalcheck/stage_data.json`, job 204690): Docmatix generated questions
  10,000 (answers 14.0 words), DocVQA scans 7,000 (2.9 words), infographics 2,000, charts 1,000; photographs 8,000
  (VQAv2 3,000, TextVQA 2,500, A-OKVQA 2,500); 4.24 pages per page row; 224,000 target words in all. Share of
  training answers that contain a reference answer: scans 82%, infographics 74%, charts 51%, photographs 70%.
- The text arm, both changes at once, on the first-shot stage 2 `expQ/firstshot/D/model`:
  `expQ/firstshot/ft_Tfull_s42`, `ft_Tfull_s43` (32,000 rows = the 28,000 + `data/firstshot_text_ft_4k_teacher:4000`,
  `collator_kwargs.compressor_max_length=1024`; `scripts/firstshot/ft_T.sbatch full <seed>`; 11.9 h) against
  `ft_D_s42`, `ft_D_s43` (`scripts/firstshot/ft_fs.sbatch`, 10.9 h), paired, n 1,500, seeds 42 / 43:
  HotpotQA at 10 paragraphs +9.7 [+7.6, +11.7] / +9.1 [+6.9, +11.2] pt; MRQA +2.3 [+0.6, +3.9] / +1.0 [−0.7, +2.7] pt
  (`docs/firstshot_results.md`, gate 3); **documents, read today (jobs 204646, 204647, label textarm): .658 vs .641 =
  +1.7 pt [−0.1, +3.7] and .668 vs .646 = +2.2 pt [+0.5, +3.9]**; photographs and the two held-out sets of those jobs
  are still running (`expQ/firstshot/ft_Tfull_s4x/eval`).
- The 4,000 text rows: 1,638 HotpotQA bridge + 362 comparison (2 gold + 2 distractor paragraphs), 2,000 MRQA
  in-domain (5 sources × 400, one passage); teacher answers hold a reference answer in 82%.
- Where text loses: the slots hold the passage (97% of its words come back from the slots, 12 passages, job 204685;
  300-passage run `expQ/evalcheck/rebuild/*_mrqa.json`, jobs 204693 to 204695), yet answers are under the uncompressed
  decoder by 16 to 26 pt on multi-step questions (HotpotQA bridge, DROP, RACE). So the text loss is on the reading
  side, which the finetune trains.
- The finetune is a small, noisy step (`expQ/evalcheck/stage_weights.json`): it moves the adapters by 7% of what
  stage 1 built (stage 2: 43 to 45%); two seeds end further apart (1.45) than either moved (1.1); each finetune
  fixes 157 to 198 and breaks 93 to 101 of 1,500 document answers; a +2.3 pt lead of one stage 2 before the finetune
  was 0 after it.
- Sources of rows on missing page types, on disk: generated detail questions `data/qgen/merged/qa.jsonl` (509,818
  questions on 129,285 stage-2 images, with a needs-the-image check; used so far only in stage 2, campaign qv); the
  question annotations of the page sets added to stage 2 (tables, web pages, diagrams; `docs/firstshot_dataset.md`).
- Uncompressed decoder on the same questions: documents .824, photographs .707, MRQA .807, HotpotQA .812. The owner's
  "good enough" bar: within 2 pt of it at 8 tokens per slot or fewer; report the gap in every table.
- The text-arm models write longer answers (MRQA ANLS .487 against .558 while the judge goes up): report answer
  length so a length effect is not read as an accuracy effect.

## Closed, not to be reopened without new evidence
- Cleaned finetune labels (campaign rebuild, arm L, `data/rebuild_ft_clean_*`): no gain.
- More of the same finetune rows; more finetune epochs (held-out loss flat from step 100: .365 → .369,
  `expQ/rebuild/ft_P_s42`); other finetune learning rates (1e-4 overfits; the fp32 sweep ended equal).
- Slides: no source we may train on (SlideVQA is under an evaluation-only licence, `docs/data_review.md:143`).
  A slide source is the owner's decision, not the campaign's.

## The owner's standing rules that bind this campaign
- One variable per arm; two seeds (42, 43) per training arm; paired Qwen3-8B rubric judge on the 1,500-question sets
  (`scripts/paired_judge.py`), answer cap 512. A training loss alone decides nothing.
- Documents are compressed WITHOUT the question. No route-then-expand, no raw pages.
- Every capability is tested on text, images and mixed documents.
- Any added row is checked against the eval sets (`scripts/dedup/page_hash.py` for pages; question text for text).
- No edit to `pisco/*.py`, `pisco/configs/`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`,
  `scripts/paired_judge.py`, `eval_mm_4b.sh` while a campaign has cells running or queued: new code goes in new files.
- Never compute on the login node; launch only with `expmon launch --exp textarm`.
- Tables: every column names its metric, unit and direction, next to the uncompressed decoder on the same questions,
  with a compression column (tokens per slot, slots per page).

## Not decided by the owner (the draft must mark its choices GUESS)
- The GPU-hour budget (one finetune of 28,000 to 32,000 rows = 11 to 12 GPU-h; a three-set read ≈ 1.5 GPU-h).
- The bar for "helps" on text and on documents, and for "costs" on documents and photographs.
- Which additions, how many rows of each, and in what order; whether the set grows or stays at 28,000 rows (a
  same-size control separates "wider" from "more rows").
- Whether page-rebuild rows inside the finetune are in scope (they would keep what stage 2 learned; the measurement
  that says whether the finetune loses page content is running, jobs 204691 and 204692,
  `expQ/evalcheck/rebuild/ftD_s42_docqa.json`, `ftP_s42_docqa.json`).
- Whether rows that mix text and a page in one question are in scope (no eval set has such a document today).
