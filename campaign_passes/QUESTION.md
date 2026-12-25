# Question for campaign passes

The owner's words (pisco chat, 2026-12-24): "What should we try beyond dataset? more epochs? LR?" and then, to the
chat's recommendation below, "yes, draft the longer page pretraining campaign".

**Page pretraining (stage 2) shows each of its 160,000 rows once. Does running it for 2 and for 4 passes instead of 1
make the slots hold more of a page (page words rebuilt; numbers rebuilt with their neighbours in order), and does that
gain reach the answers AFTER the finetune (documents judge accuracy, both finetune seeds)?**

The decision it serves: whether the next chains use a longer stage 2, i.e. whether the amount of page pretraining,
not the content of its dataset, is the lever on documents.

## What is already measured (do not re-run; sources to quote)
- The 1-pass model and its control reads exist: first-shot stage 2 `expQ/firstshot/D/model` (159,353 rows, 2,489
  steps, fp32 trainable weights, lr 3e-5, seed 43, launcher `scripts/firstshot/pt_fs.sbatch`, 32.0 h on one A100, job
  196755; checkpoints `checkpoint-2250`, `checkpoint-2489` kept) and its finetunes `expQ/firstshot/ft_D_s42`, `ft_D_s43`
  (`scripts/firstshot/ft_fs.sbatch`, 28,000 rows, 437 steps, 10.9 h each): documents .641 / .646, uncompressed .824.
- Stage 2 is one pass and under-trained by three signs (chat, 2026-12-24, ledger notes of that day):
  (1) training loss by tenth of the run 1.28 → 0.84, still falling (`expQ/firstshot/D/checkpoint-2489/trainer_state.json`),
  flat only where the linear schedule has taken the rate near zero;
  (2) only ~18% of its rows are page transcription (about 30,000 transcriptions in all; 51% of rows are text-only and
  never use a page image; task counts in `expQ/firstshot/pt_fs_196755.out`);
  (3) slot capacity is not the limit: a model over-trained on 100 dense pages rebuilds .921 of their words against
  .702, and answers on those pages go .607 → .922 (`campaign_slotcheck/STATE.md:28`, `campaign_qv/STATE.md:68`).
- Text, for contrast: stage 1 saw 5,000,000 text chunks; from the stage-2 model's slots 97% of a text passage's words
  come back (12 MRQA passages, smoke job 204685; the 300-passage run is jobs 204693 to 204695,
  `expQ/evalcheck/rebuild/*_mrqa.json`). Pages: 70 to 75% of words.
- The read that judges a stage 2 BEFORE any finetune, on 360 gold pages of the document set (all on disk):
  `scripts/longdoc/mem_recall.py` rebuilds the page from its slots; `scripts/evalcheck/binding.py` scores it against
  the uncompressed model's transcription `expQ/rebuild/recall/ref_docqa.json`. Old dataset `p_docqa.json` / new
  dataset `expQ/firstshot/recall/d_docqa.json`: page words 70.4 / 75.4%, numbers rebuilt 67.5 / 73.9%, numbers with
  both neighbours in order 39.0 / 44.9% (new minus old +5.9 pt [+2.8, +8.9]); the check's controls: reference against
  itself 98.7%, values shuffled 6 to 7%.
- A stage-2 model read directly, no finetune, on the 1,500 document questions (`scripts/longdoc/eval_seq.sbatch`,
  MNT=512 PX=1003520): old dataset .580 (job 204653, `expQ/evalcheck/P_s2/eval`), new dataset .603 (job 201221,
  `expQ/qgen/D_s2/eval`), +2.3 pt [+0.1, +4.5].
- **The trap this campaign must not fall in:** that +2.3 pt did not survive the finetune (after it −0.9 / 0.0 pt). The
  finetune lifted the old chain +7.0 pt and the new one +3.7. Two finetune seeds end further apart in weight space
  (1.45) than either moved from its start (1.1) (`expQ/evalcheck/stage_weights.json`). So a small gain before the
  finetune predicts nothing after it; the pre-finetune reads are a cheap gate to STOP early, never the win.
- How much each stage moves the adapters (same file): stage 2 changes the compressor's adapter update by 43 to 45% of
  what stage 1 built, the finetune by 7%.
- Uncompressed decoder on the same questions: documents .824, photographs .707, MRQA .807, HotpotQA .812. The owner's
  "good enough" bar: within 2 pt of it at 8 tokens per slot or fewer; report the gap in every table.
- Earlier bars of the owner on this score: +3 pt on documents at both finetune seeds (campaigns firstshot, qv).

## The owner's standing rules that bind this campaign
- One variable per arm (here: the number of passes); two finetune seeds (42, 43); paired Qwen3-8B rubric judge on the
  1,500-question sets (`scripts/paired_judge.py`), answer cap 512. A training loss alone decides nothing.
- Probe before training: the cheapest reads first (the two kept checkpoints of the 1-pass run cost no training).
- Documents are compressed WITHOUT the question. No route-then-expand, no raw pages.
- Every capability is tested on text, images and mixed documents: a longer stage 2 must not cost text or photographs.
- No edit to `pisco/*.py`, `pisco/configs/`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`,
  `scripts/paired_judge.py`, `eval_mm_4b.sh` while a campaign has cells running or queued: new code goes in new files.
- Never compute on the login node; launch only with `expmon launch --exp passes`.
- Tables: every column names its metric, unit and direction, next to the uncompressed decoder on the same questions,
  with a compression column (tokens per slot, slots per page).
- Train-vs-eval overlap is checked with `scripts/dedup/page_hash.py` whenever rows are added.

## Not decided by the owner (the draft must mark its choices GUESS)
- The GPU-hour budget (one extra pass = 32 GPU-h; one finetune = 11 GPU-h; one three-set read ≈ 1.5 GPU-h).
- How the longer runs are made: fresh runs from stage 1 with one schedule (2 passes = 64 GPU-h, 4 passes = 128), or
  continuing the 1-pass model with a restarted schedule (+32, then +64), or one 4-pass run read at every pass.
- The bars: what rise of the pre-finetune reads lets a finetune start; the pass bar after the finetune.
- Whether the base is the first-shot set alone, or the set with detail questions and value targets (campaign qv).
- Whether these controls are in scope: the same number of steps on NEW pages instead of repeated ones (the PDF source
  holds more pages than the 50,000 used), which separates "more practice" from "memorising the pages"; and the
  owner's other word, "LR": the stage-2 learning rate has never been swept (finetune rates are closed).
