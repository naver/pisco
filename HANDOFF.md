# HANDOFF — PISCO (multimodal)

_Rewritten 2026-12-24 (NCP), branch `arc`. This file is the one board of every open thread. Findings live in the
docs, not here. Science record `EXPERIMENTS.md` (`expmon ledger`). Invariants: `CLAUDE.md`._

## Goal
Compress text, page images, photos and frames into `<MEM>` slots (one slot = 8 tokens of content) so a decoder answers
without the raw input, as close as possible to the uncompressed Qwen3.5-4B. Owner direction: documents are compressed
WITHOUT the question; no route-then-expand or raw-page tricks; a version where the question itself is compressed is
wanted.

**"Good enough" bar (owner, 2026-12-14):** compressed question answering counts as there only when it is within
**2 pt** of the uncompressed decoder on the same questions (judge accuracy), on documents and on long documents, at
8 tokens per slot or fewer. Today: documents −16 to −18, long documents (40 pages) −17 to −24, HotpotQA −14 to −23,
text −7 to −9, photos −2 (the only set at the bar). Retrieval and reranking are the applications where compression
already pays (owner).

## Status (2026-12-24)
All 15 earlier campaigns are stood down. **`campaign_textarm` is ARMED** (2026-12-24 21:35, owner: "yes, commit the
scripts and arm the wider finetune campaign first"): a finetune that is not pages only (which of the text arm's two
changes carries its gain; text rows 4,000 → 12,000; +4,000 rows on tables / web pages / screens / diagrams behind an
owner checkpoint), 120 GPU-h, question review clear, preflight PASS. Its launchers are committed (27fae4c, 08cd209).
**`campaign_textonly` is ARMED** (2026-12-25 01:15, owner: "guesses ok, arm the text-only campaign"): the text-only
ladder, 185 GPU-h, question review clear, preflight PASS (row 1 of Next step).
One campaign of this chat is **drafted, not armed**: `campaign_passes` (page pretraining at 2 and 4 passes; 200 GPU-h set by
the owner, 8 guessed lines left in `campaign_passes/DECISIONS.md`, launchers written and smoke-tested). The other
chat's `campaign_textslots` is armed (row "text slots" below). Smoke leftovers are in `expQ/evalcheck/void/`.

No job of this chat is running (label `evalcheck`: every read has ended).
The other pisco chat (owner, 2026-12-24: "build the 5000 question set, text slots first") works under two labels:
- `bigeval`: the larger document test (row "larger document test" below); every job of it has ended.
- `textslots_prep`: the smoke runs of the launchers of `campaign_textslots` (armed 2026-12-24, label `textslots`).

## Next step
1. **Campaign textonly is ARMED (2026-12-25); it runs itself, state in `campaign_textonly/STATE.md`.** Ladder on one
   100,000-row text finetune at lr 1e-4: no pretraining / text pretraining / page pretraining; then 28,000 rows and
   lr 2e-5 from the page start; the whole set (453,023 rows, 90 GPU-h) only after the owner's go-ahead. Launchers
   `scripts/textonly/` (6996ecf, 696be97), tested under label `evalcheck` (config runs 204830 to 204837, overlap
   204838, 10-step trainings 204840 / 204844, build check 204856). The question review left three suggestions
   (`campaign_textonly/QUESTION_REVIEW.md`). Taken up (owner, 2026-12-25): a known difference re-read in 256-token
   chunks, now gate 0 (d) of the law. Not taken up: a second random start for the no-pretraining arm, the
   learning-rate pair also at 28,000 rows.
2. **Two facts found while testing, now rules of that law (owner, 2026-12-25: "guesses ok"):**
   - *The read condition decides a text-only model's score.* The July text-only model
     (`expQ/ft_100K_4b_5M_144096/model`, trained on passages of at most 256 tokens) scores MRQA .577 when a passage
     is one chunk of up to 4,096 tokens (the recorded read) and .665 in 256-token chunks (`CML=256 CHUNK=1`; paired
     +8.8 pt [+6.9, +11.0]); HotpotQA .645. Today's default finetune is the same both ways (.712 / .701). On MRQA
     the deciding read of the ladder is the chunked one.
   - *The floor.* `scripts/textonly/build_nodoc.py` gives every question another question's documents
     (`expQ/textonly/nodoc/*_shuf`). MRQA: uncompressed .075, default compressed finetune .257 (it answers from the
     decoder's own knowledge; BioASQ .456, TextbookQA .592). HotpotQA: uncompressed .045, default compressed
     finetune .240 (jobs 204874 / 204875). Every table carries its set's floor.
3. Campaign textarm (armed): the annotation version of its held-out page-type set has its builder
   (`scripts/textarm/build_pagetype_annot.py`, smoke 204823 / 204824; no version for app screens: captions only).
   The campaign was told (`expmon handoff news`).
4. Campaign passes: the owner's 8 guessed lines, then `lawcheck`, `review-question`, `preflight`. The owner put the
   wider finetune first; the larger document test (other chat) bears on its +3-pt bar.

## Where we stand
Three stages: text pretraining, page pretraining, question finetune (`docs/review_2026-11-18.md`). Judge accuracy at
8 tokens per slot, about 108 slots per page, answer cap 512, same questions as the uncompressed decoder: documents
.64 to .67 against .824; photos .68 to .69 against .707; text (MRQA) .71 to .73 against .807; HotpotQA at 10
paragraphs .58 to .68 against .812. On 4-page documents the loss is in what one page's slots hold (gold page alone .63 against .84), not
in the decoder, the padding, the answer cap or slot capacity (an overfit run rebuilds 92% of a dense page's words).
Three things measured in December change the picture:
- **A better stage 2 is caught up by the finetune** (2026-12-24, `expQ/evalcheck/`). Before any finetune the
  first-shot dataset is ahead on three sets: documents .603 against .580 (+2.3 pt [+0.1, +4.5]), photographs +1.1,
  MRQA +2.9 [+1.0, +4.8]; page words rebuilt 75.4 against 70.4%. After the finetune: documents −0.9 / 0.0,
  photographs +0.5 / +0.2, MRQA −0.6 / −0.4. The finetuned slots still hold more of the page on the new chain (words
  rebuilt 72.7 against 66.9%; the finetune costs each chain about 3 pt of page words), so what the slots hold is
  not what limits the answers after the finetune.
- **On plain text the slots hold everything, and the answers are still 7 to 14 pt short** (300 MRQA passages,
  `scripts/evalcheck/text_rebuild.py` + `binding.py --ref-field ref`): words rebuilt 97 to 99%, numbers 99 to 100%,
  a number next to its label 99 to 100% (pages: 70 to 75%, 68 to 74%, 57 to 64%). The label-and-value mix-up is a
  page problem. On text the loss is in answering from the slots: the question finetune is the open step there.
- **The three stages differ by orders of magnitude** (`expQ/evalcheck/stage_weights.json`, `stage_data.json`):
  5,000,000 / 160,000 / 28,000 rows, each seen once. Stage 2 changes the compressor's adapter update by 43 to 45% of
  what stage 1 built, the finetune by 7%; two finetune seeds end further apart (1.45) than either moved (1.1). The
  finetune holds 20,000 page rows (half Docmatix), 8,000 photo rows, no text, no slide. The PISCO paper used no
  pretraining and one finetune of about 500,000 text questions (this repo's `finetune.yaml`: lr 1e-4); the July
  text-only run here found the same pattern as today (pretraining size and objective washed out by the finetune).
- **On long documents the decoder is the limit, not the compressor** (campaign lowrate: twice the slots hold more of
  the page and still lose 5 pt at 40 pages).
- **The eval cannot see less than about 2 pt**, and no training change has moved documents by more than about 3 pt.

## Threads

| thread | state | result in one line | where |
|---|---|---|---|
| detail questions + value targets in stage 2 (campaign qv) | closed 2026-12-18, bar missed | documents +2.6 pt [+0.6, +4.6] (seed 42) / +0.7 pt [−1.3, +2.6] (seed 43) against the first-shot finetunes, bar +3 at both seeds; no set lost; charts flat; the gain is not on number answers; before the finetune photographs +6.0 pt, erased by it. The law's wording: "no gain at this weight of the new tasks" | `docs/qv_results.md` |
| first-shot dataset (campaign firstshot) | closed 2026-12-18, both answers no | new stage 2 on 159k rows with new page types: documents −0.9 / 0.0 pt against the fp32 control (bar +3); held-out dense PDF pages −7.8 pt word recall; HotpotQA −2.5 / −2.4 pt. Text arm (+4k text questions and text chunk limit 256 → 1,024 together): HotpotQA +9.7 / +9.1 pt. Its frozen twin: HotpotQA −4.6 / −4.5 pt, all on bridge questions | `docs/firstshot_results.md`, `docs/firstshot_dataset.md` |
| lower rates read at inference (campaign lowrate) | closed by the owner 2026-12-17 | the models trained at 8 tokens per slot read at 4: 4-page documents +3.7 / +3.6 pt, 40 pages −5.0 / −4.7 pt; at 40 pages it loses 13.6 / 10.9 pt to the raw page shrunk to the same token count, so no chain trained at 4 is proposed; at the trained rate compression beats equal-token shrinking by +9 to +23 pt at every length | `docs/lowrate_inference.md`, `docs/training_plan.md` |
| question as slots (campaign qmem) | closed 2026-12-16, no | documents against the plain-text question, seed 42: 8 tokens per slot −6.7 pt, 2 tokens per slot −4.1 pt, restate-then-answer −3.2 pt [−5.3, −1.3]; bar: lower bound above −3 pt. From the Reranking chat (2026-12-24, text reranker, 8 question slots, one seed, mean nDCG@10 on 6 BeIR sets): text question .546, slots .525, slots that also hold the top-3 first-stage documents .541 (not significantly below text), slots plus a generated passage .537, learned expansion .529; on BRIGHT's long questions 8 slots lose 8 points (.241 against .325) | `docs/question_compression.md`; `Reranking/reports/sig_qcomp_expansion_with_text.txt`, `sig_qcomp_bright.txt` |
| long inputs: training (campaign longread) | closed 2026-12-15, a trade-off, not passed | long-input finetune: the 10-to-40-page drop shrinks by +4.9 / +4.2 pt (mixed documents +5.1); at 40 pages .488 / .484 against the control's .419 / .444 and uncompressed .659; price: 4-page documents −2.0 [−3.9, −0.1] / −1.9 pt. **Both models are kept as an opt-in long-document option** (see Models) | `docs/longread.md` |
| fixed instruction on the compressor side (campaign instr) | closed 2026-12-14, no | no instruction reaches +3 pt on documents (+0.2 / +1.5); its words do no better than a content-free sentence; not trained (owner) | `docs/instruction_compression.md` |
| question-aware compression (campaign qcomp) | closed 2026-12-10 | +12.0 / +5.6 pt documents, but read without the question −3.1 / −2.3 pt; not the owner's direction | `docs/query_compression.md` |
| reasoning chains as slots | closed 2026-12-10 | slots let the decoder copy a stated answer (.76), not continue a derivation (.23 against .65 as text) | `docs/latent_reasoning_review.md` |
| stage-2 rebuild (campaign rebuild) | closed 2026-12-04 | only fp32 weights survived (+3.3 / +2.1 pt documents, not confirmed); more transcription, window targets, cleaned labels: no gain | `docs/stage2_rebuild.md` |
| long inputs: diagnosis (campaign longdoc) | closed 2026-12-01 | compression costs 17-18 pt at every length; 40 pages lose 5-6 pt more than 10; position ids are not a cause | `docs/longdoc_diagnosis.md` |
| slot checks (campaign slotcheck) | closed 2026-11-25 | stage 2 is the limit; the page's text added as slots +5.0 pt; padding and the 4-page cut are not causes | `docs/slot_checks.md` |
| frozen compressor (campaigns freeze, qafreeze, firstshot gate 3) | closed 2026-11-14 / 11-19 / 12-18 | a compressor that never saw questions cannot be frozen (−2.8 / −3.5 / −4.1 pt documents); the default finetune's compressor can, on the SAME task and rows (+0.5 / −0.1); on NEW rows it cannot (HotpotQA −4.6 / −4.5 pt). Freezing saves 21% of training time. Never tested: a frozen decoder | `docs/training_plan.md` ("Standing proposal"), `campaign_qafreeze/STATE.md` |
| spread against tail slot layout (campaign spread) | closed 2026-11-19 | spread is better on long text in long chunks (+25 pt on one HotpotQA chunk, +7-10 pt on MRQA, both seeds, every scoring); on ten short chunks the judges tie and EM favours tail; photos equal; 4-page documents +1.7 pt, not resolvable, more pages do not widen it. The vanished reduced-budget document gain is consistent with tail catching up through budget (three stage-2 passes), untested. Spread stays the base layout | `docs/spread_cases.md`, `docs/architecture_review.md` |
| rate, connector, precision | settled 2026-11 | 8 tokens per slot (trained at 16: −7 pt documents); MLP connector kept frozen; fp32 masters at lr 5e-6 equal bf16 | `docs/multimodal_results.md`, `docs/architecture_review.md` |
| long stage-1 chunks (campaign longchunk) | closed 2026-11-16 | 1,024-token chunks lose 4-6 pt on documents | `docs/longdoc_diagnosis.md` |
| early-exit compressor (from the SteerVid paper) | tested 2026-12-16, optional speed switch | slots read at compressor layer 24 of 32 through a refit linear map, no training: judge +0.4 / +0.5 / −0.7 pt on documents / photos / text (all inside the noise), compression time −15 / −19 / −24%; layer 20 loses a little untrained and needs one finetune | `papers/steervid.md`, `scripts/probes/exit_layer.py` |
| Matryoshka / nested slot budgets | full test **parked 2026-12-16** until the new training set; two cheap tests done 2026-12-17 | 60-step finetune, judge on 1,500 document questions, nested minus control: every slot −2.5 pt, every 2nd +4.5 pt, every 4th +6.0 pt. Compressor width probe (MatFormer premise, no training): 75% of the feed-forward neurons −2.1 pt, 50% −10.5 pt: no free width | `docs/matryoshka.md`, `scripts/nested/`, `scripts/probes/width_mask.py` |
| video (LVBench), OpenEQA | parked | generic model at 16 / 32 / 64 / all frames 48.2 / 50.9 / 49.6 / 51.9 against 50.0 for 16 raw frames; the decoder does not exploit a long compressed memory | `docs/hierarchical_video.md`, `docs/multimodal_results.md` |
| which document questions are lost (hand-off `5a1cc1`) | done 2026-12-24, no training | of 1,500 questions, 118 are lost by all six compressed finetunes (7.9 pt of the 17.4 pt gap; infographics and number answers), 448 flip (12.8 pt; 469 of the 526 flipping questions flip between two seeds of one recipe); the same model read again changes 0 verdicts; fixing only the flipping questions tops out at 77.8% against 82.4% uncompressed | `docs/lost_questions.md` |
| accuracy against tokens per page (hand-off `1f4b75`) | done 2026-12-24, the two crossing cells measured (jobs 204704, 204705) | at equal tokens compression beats a shrunken raw page up to between 229 and 345 / about 230 / about 165 tokens per page at 4 / 10 / 40 pages; at its trained rate it saves 2.4× / 1.7× / 1.4× the tokens at equal accuracy; three kinds of cells left, about 15 GPU-h, not launched | `docs/accuracy_vs_tokens.md` |
| bigger test or bigger bets (hand-off `71241a`) | owner decided 2026-12-24: build the larger test, text slots first, **the 5,000 questions decide future campaigns**; **pass bar for future campaigns: pooled difference of two seeds at least +2 pt, both seeds positive** (a true +3 passes 99%, +2 50%, +1 1%); **entry rule: a +3 case measured here by a probe without training**; campaigns armed before keep their law, `textslots` also reports under the new bar | 1,500 questions detect 2.8 pt with one seed, 2.1 with two; today's "+3 at both seeds" passes a true +3 only 25% of the time | `docs/eval_power_proposal.md` |
| larger document test (label `bigeval`) | built, balanced with slides and re-baselined 2026-12-25; **it decides future campaigns** | `eval_data/mm_docqa_5000_bal_1m` = the 1,500 gating questions + the 365 held-out + 3,135 new ones (InfographicVQA 949, MP-DocVQA 1,075, SlideVQA 1,111 one-slide questions), 1,667 / 1,666 / 1,667 per source, same 4-page layout; detects 1.5 pt with one seed, about 1.2 with two (1,500 questions: 2.9 / 2.2); uncompressed .817, reference .663 / .660 (gap −15.3 / −15.6; slides −10, MP-DocVQA −15, infographics −21); the old rows read inside it give the stored files back exactly; 108 infographic / document candidates dropped for a page also in a training set, 0 slide candidates; first version without new slides kept (`mm_docqa_5000_1m`) for the text-slot repeat set `eval_data/bigeval_docqa_imgtext_new` (ready, not read) | `docs/big_document_test.md`, `scripts/bigeval/` |
| text slots (page transcription as extra slots, trained) | campaign `textslots` **armed 2026-12-24 22:11** (owner: "guesses ok, arm the text slots campaign") | untrained read on record +5.0 pt [+2.5, +7.6] at 1.52× the slots; order: checks on the instrument and the transcriber, the untrained read on today's chain next to a slot-matched read (a stop under +3 pt), two finetunes (pass = +5 pt at both seeds), a wrong-words twin behind an owner checkpoint; budget 115 GPU-h; launchers `scripts/textslots/` (commit d95f26d); the question review left 3 pieces of advice, not blocking (`campaign_textslots/QUESTION_REVIEW.md`) | `campaign_textslots/STATE.md`, `campaign_textslots/CAMPAIGN.md` |
| judge human check | waits on the owner | 114 rows in `expQ/judge_study/human_sheet.md` | `scripts/judge_agreement.py … --human` |

## Decisions pending (owner)
1. **The two drafted campaigns** (owner, 2026-12-24: "draft the longer page pretraining campaign and widen the
   finetune"). `campaign_passes`: 9 guessed decisions, budget guess 200 GPU-h, owner checkpoint before 4 passes.
   `campaign_textarm`: 4 guessed decisions, budget guess 120 GPU-h, owner checkpoint before the page-type rows.
   Slides stay out: no source we may train on. Cleaned labels stay closed (campaign rebuild, no gain). Still on the
   table from before: the qv tasks at a heavier weight, the full Matryoshka test (`docs/matryoshka.md`), a
   decoder-side change for long documents.
2. Early-exit compressor: keep the layer-24 exit as an optional speed switch and stop, or spend one finetune on an
   exit at layer 20 (expected −22% compression time on documents, −36% on long text; speed only, no accuracy gain).
   Also open: whether the "video computed once, question added after" variant of SteerVid may be considered for
   hour-long video despite the question-independent rule (`papers/steervid.md`).
3. Git: commit and push of the uncommitted paths on `arc` (`git status`). **Code that trained campaign qv is not in
   git**: `pisco/mm_qa_collator.py`, `pisco/mm_value_collator.py` and their tests. Also untracked: `scripts/dedup/`,
   `scripts/rl/`, and the SteerVid / early-exit work (`papers/steervid.md`, `scripts/probes/`), which stays off the
   public `arc` branch until the owner says so (local branch `steervid-hold`).
4. Campaign close-out, the owner's commands: `expmon campaign disarm --dir campaign_<label>` for the 15 stood-down
   campaigns (their schedule lines remain), and paste each `campaign_<label>/SYNC.md` into `~/.claude/SYNC.md`
   (10 exist: firstshot, instr, longchunk, longdoc, lowrate, qmem, qv, rebuild, slotcheck, spread).
5. The one-row padding guard (`PISCOConfig.one_row_pad_guard`, off): turning it on changes the finetune's photo
   rows, so it is its own arm (parked 2026-11-25).

## Open hand-offs (`expmon handoff list`)
- **Batched page compression differs from one-page compression** (`562d67`, from the Reranking chat, 2026-12-12,
  unanswered): the same page twice in one `compress()` call gives slots with minimum cosine .747 against that page
  compressed alone. Training and the eval compress one page per call, so recorded numbers are consistent. Find the
  cause before any code compresses pages in batches (a page index, the `<MEM>` cache).
- Build the `<MEM>` cache (`1ebc7c`): compress once, train the decoder on stored slots. Useful only for data like
  the compressor's own finetune (frozen compressor thread); it must set `one_row_pad_guard` and avoid batching.
- One-row padding leak in `compress()` (`2de131`): the guard exists, off by default; the finetune's photo rows
  train on the leaked path ("Decisions pending" 5).
- Campaign firstshot lost 18 h to the shared login's usage limit (`fec1e9`): the campaign is closed, nothing left to
  move.
- For the `~/.claude` chat: the weekly-pace hold (`d58256`); the "OAuth session expired" wake cause (`ece992`).

## Key files & commands
- Launch only via `expmon launch --exp <label> …` (one label per campaign; `expmon runs <label>` lists its jobs).
  Partition `gpu` caps 24 queued / 8 running per user; `gpu-be` is preemptible and can sit at zero priority — move a
  stuck job to `-p gpu --constraint gpu_a100`. `expmon launch --parent` records lineage only (NO SLURM dependency): add `scontrol update JobId=<child> Dependency=afterany:<parent>` after submitting a chain.
- **Never compute on the login node**: tests, `pixi run python`, dataset loads go through SLURM
  (`-p gpu-be --gres=gpu:0`). Stdlib `python3` on small JSON (`scripts/paired_judge.py`) is fine. Compute nodes do not
  see the login node's `/tmp`: job scripts live under the repo (`expQ/…`).
- Stage-2 pretrain: `pt_mm_4b.sh <samples> <bs> <accum> merger <init model> <hydra overrides>`, env
  `PT_DATA='path:N,…'`, `PT_OUT`. Task mix `collator_kwargs.p_text / p_image_ae / p_image_cont`,
  `+collator_kwargs.p_desc / p_find`; KL `+model_config_overrides.kd_weight=0.5 +collator_kwargs.teacher_inputs=true`.
- Finetune: `ft_mm_4b.sh <model> <samples> <bs> <accum> <overrides>`, env `FT_DATA`, `FT_OUT`; second seed
  `+hf_training.seed=43`; norm off = `model_config_overrides.connector_out_norm=false`; archq2 fields
  `model_config_overrides.compressor_extra_layers=[18]` / `mem_position_stride=8`.
- Eval: `eval_mm_4b.sh <model> <pisco|base> [limit] [data] [image_rate]`, env `TOPK`, `PX`, `ADAPTER` (fair
  ceiling), `MERGE=1`, `RAW=gold|route1|route2|all`, `RANK=<retriever json>`, `STYLE=expand`, `GOLD=1`, `MQ`, `XD`,
  `DML`, `CFG` (own `_cfg` suffix), `JPROMPT` / `JMODEL` (OpenEQA: `openeqa` / `Qwen/Qwen3-14B`). Judge chained.
  A SLURM requeue (gpu-be preemption) skips the steps the same job id already finished (markers in `<run>/eval/.done/`);
  a new launch always regenerates.
  Tables: `scripts/show_archq.py`, `scripts/show_mm_results.py --ci`, `scripts/openeqa_results.py table`; paired
  stats `scripts/paired_judge.py`.
- Probes: `expQ/archq2/probe_connector.sh <ckpt> [N_ROWS] [REF]`, `expQ/archq2/probe_mem_position.sh`,
  `probe_recall_4b.sh ref|ae_s2|ae_ftcomp` → `scripts/analyze_mem_recall.py`; serving `bench_combo_4b.sh`,
  `bench_compress_4b.sh`.
- Video: `expQ/video/{prep_lvbench,route_ewb,zoom_ewb,mcq_levels,transcribe}.sh`; scripts in `scripts/video/`;
  videos `data/video/lvbench`, frames `data/video/lvbench_frames`.
- Integration checks after touching `pisco/model.py`, `pisco/mm_*.py`, `scripts/eval_mm_docqa.py`:
  `expQ/mm_fix_checks/mm_fix_checks.py` (GPU job), `run_tests_cpu.sh` (`test_positions.py`), `python test_mm_collators.py`.
- Judge tooling: `scripts/build_judge_pool.py` → `scripts/judge_study.py` → `scripts/judge_agreement.py`;
  re-score with `scripts/judge_mm_docqa.py [--prompt rubric|project|openeqa]`.
- Data builders: `build_stage2_v3.sh`, `teacher_desc_4b.sh`, `build_stage2_v4.sh`, `relabel_mm_4b.sh`; eval sets
  `scripts/build_mm_eval{,_retrieved,_longdoc,_openeqa}.py`, `scripts/build_text_eval_hotpot.py`, `scripts/rank_text_docs.py`.
- vLLM env `Reranking/vllm_env` (needs `C_INCLUDE_PATH=/usr/local/cuda/include`, `VLLM_DISABLE_COMPILE_CACHE=1`);
  Habitat env `/beegfs/scratch/user/hdejean/cosmos_nav_test/habitat_env/pixi.toml`.

## Models and data
| path | what |
|---|---|
| `expQ/rebuild/P/model` (fp32 stage 2); `expQ/rebuild/ft_P_s42/model`, `ft_P_s43/model` | **the reference chain: start model and control of every campaign since 2026-12-04** (documents .650 / .646, photos .686 / .679, text .718 / .719 at answer cap 512; "consistent with +2-3 pt, not confirmed") |
| `expQ/firstshot/D/model` (first-shot stage 2); `expQ/firstshot/ft_D_s42/model`, `ft_D_s43/model` | first-shot chain, no gain over the reference (documents .641 / .646, photos .691 / .681); the control of campaign qv |
| `expQ/firstshot/ft_Tfull_s42/model`, `ft_Tfull_s43/model`; `ft_Tfrozen_s42/model`, `ft_Tfrozen_s43/model` | first-shot text arm (+4k text questions, text chunk limit 1,024): **best on text**, HotpotQA .675 / .676, MRQA .735 / .725; read on images 2026-12-24 (jobs 204646 / 204647), paired to the default finetune at the same seed: documents .658 / .668 (+1.7 / +2.2 pt, under the +3 bar), held-out documents +4.4 / +2.2, held-out charts +1.4 / +2.4, photographs −1.1 / −0.3 (no interval clear of 0 at both seeds except HotpotQA); and its frozen-compressor twin (HotpotQA .629 / .631) |
| `expQ/qgen/QV/model` (stage 2 with detail questions + value targets); `expQ/qgen/ft_QV_s42/model`, `ft_QV_s43/model` | campaign qv chain: documents .667 / .653 (the highest on record at seed 42, bar not met), photos .689 / .692, text .727 / .708 |
| `expQ/longread/T_docpages_v1_s42/model`, `T_docpages_v1_s43/model` | **opt-in long-document option** (campaign longread, not the default): at 40 pages .488 / .484 against .419 / .444 for the reference; 4-page documents −2.0 / −1.9 pt. Recipe `scripts/longread/ft_long.sbatch` |
| `data/qgen/merged/qa.jsonl` (509,818 detail questions on 129,285 stage-2 images); `data/qgen/targets/charts_table_verified.jsonl`, `pdfa_numbers.jsonl`, `pages_numbers.jsonl` | the question and value targets of campaign qv (never train on the unverified `charts_table.jsonl`) |
| `expQ/archq3/pt_text_5M_spread/model` | stage 1 (spread layout, 5M text samples): the start of the first-shot stage 2 |
| `data/firstshot_pages` (24,864 new page images), `data/firstshot_short_texts_desc` (10,000 short texts), `data/teacher_desc/firstshot/` | first-shot stage-2 parts (`docs/firstshot_dataset.md`) |
| `data/longread_docpages_v1` | the long-row finetune set of campaign longread (3,000 rows at 10 / 20 / 40 pages) |
| `expQ/ft_mm_4b_184778/model` (s42), `expQ/ft_mm_4b_184780/model` (s43) | bf16 reference chain (2026-11-10): spread layout at full budget (`expQ/archq3/pt_text_5M_spread` → `pt_mm_5M_spread`); documents .610 / .615 at answer cap 32 |
| `expQ/ft_mm_4b_174908/model` (s42), `expQ/ft_mm_4b_176242/model` (s43) | previous best: 173550 recipe + connector norm, tail layout (equal to 184778 / 184780 within noise) |
| `expQ/ft_mm_4b_173550/model` | same without the norm (numbers in `multimodal_results.md`) |
| `expQ/ft_mm_4b_17831{9,20,21,22}/model` | archq2 arms (closed; extra layer 18 / decoder stride 8) |
| `expQ/archq3/pt_text_1M_spread`, `pt_mm_spread`, `pt_mm_base_from1M`, `pt_text_1M_coarse`, `pt_text_5M_spread`, `pt_mm_5M_spread`; `expQ/rate/pt_text_1M_spread_r{16,32}`, `pt_mm_spread_r{16,32}` | archq3 chains: spread stage 1 / stage 2 (reduced and full), tail baseline stage 2, archq3b stage 1 (parked); rate-16 / rate-32 chains |
| `expQ/ft_mm_4b_18353{8,9}` (baseline chain), `18381{4,6}` (spread chain), `18480{6,7}` (rate 16), `18481{7,8}` (rate 32), `18354{8,9}` (fp32 5e-6 regime), `180488/9`, `18356{3,4,5,6}` (connector arms) | archq3 / rate / precision finetunes |
| `eval_data/text_mrqa_ood_1500`, `mm_mcq_1000`, `text_hotpotqa_1500_g3`, `_g10` | external benchmarks of "Position IDs Matter" and the grouped long-chunk sets |
| `expQ/ft_nav_4b/model`, `expQ/ft_nav_base_4b/model` | nav model (rate 16) and its fair-ceiling LoRA |
| `expQ/149907_nle`, `expQ/149908` | text-only 4B→9B / 4B→4B (connector probe) |
| `data/mm_pretrain_{pdfa_1m,wiki_1m,natural,charts}(_desc)`, `data/nav_pretrain(_desc)` | stage-2 sets |
| `data/mm_ft_docpages_20k_1m_teacher`, `data/mm_ft_natural_8k_teacher`, `data/nav_ft_{train,val}_v2` | finetune sets |
| `eval_data/mm_docqa_1500_1m`, `mm_naturalqa_1500` | main eval sets (500 per source; `*_500*` are subsets) |
| `eval_data/mm_docqa_retr{4,10}_1m`, `mm_docqa_longdoc_1m`, `text_hotpotqa_1500`, `nav_ft_val_v2_gold` | hard-test sets |
| `eval_data/openeqa_hm3d_k{16,32,64,all}`; frames `/beegfs/scratch/user/hdejean/open-eqa/data/frames/hm3d-v0` | OpenEQA |
| `expQ/judge_study/` | judge pool, 7 judge outputs, human sheet |

## Don't-break list
- **No edit to training or eval files while a campaign has cells running or queued** (owner rule 2026-12-10, `CLAUDE.md`): new code goes in new files, or waits.
- `path:N` in `data.training_dataset` takes the FIRST N rows of a set; sets built by source are ordered by source.
- Image spans are atomic (never chunk/truncate); pixel row order == image-chunk row order; `bidirectional` + images
  refused, and `bidirectional` + any hybrid (Qwen3.5) compressor refused.
- `<MEM>` count in compressor == decoder (`assert_consistent_n_mems`); chat-task rows mask by prompt length, others by
  `mask_before_mem` (`MultimodalPretrainingCollator.torch_call`). `mask_before_mem` is a no-op in the base
  `PretrainingCollator` (do NOT change).
- A stride > 1 checkpoint must not go through scripts that call `model.decoder.generate` without `position_ids`
  (`bench_mm_latency.py`, `probe_mem_recall.py`, `eval_arc_tasks.py` are legacy-only); always pass an attention mask.
- KD batches: teacher tensors hold only the KD rows (`teacher_kd_rows`); `PISCO.forward` slices the student side.
- `pisco/mm_tasks.py` prompts are shared by training and the vLLM teacher: change them → regenerate `data/teacher_desc`.
- `scripts/judge_prompts.py` is the single copy of the judge prompts (rubric, project, openeqa).
- Speed numbers need merged LoRA: `pisco.model.merge_lora_inplace` (`merge_and_unload` was a silent no-op).
- Any decoder forward with `input_ids` + images leaves `rope_deltas` cached on Qwen3.5; snapshot/restore it
  (`PISCO.kd_loss`, eval `_reset_rope_deltas`). Mixed raw + `<MEM>` prompts inject `<MEM>`s through a forward hook on
  the embedding layer and pass `input_ids`, so Qwen places vision features and M-RoPE itself.
- Qwen3.5-4B has no generation_config.json: keep `PISCO.decoder_eos_ids()` / `eos_token_ids()` in every generate call.
- The eval refuses prompts over `--decoder_max_length` instead of trimming; `--image_max_pixels` defaults to the
  checkpoint's. Every eval with `CFG` or `LIMIT` gets its own result file: never let a shake-out write a default name.
- Compare arms paired on ≥ 500 Q within one eval campaign (answers are GPU-state sensitive); a training change under
  ~.03 on documents needs 2 seeds (`train.py` hardcodes 42).
- SLURM: `afterok` on a job that finished minutes ago fails; depend only on queued jobs; rewire with
  `scontrol update JobId=… Dependency=…`. HF streaming builders must `os._exit`. gpu-be preemptions cost up to 100 steps.
- `*.sh` launchers are gitignored; durable logic lives in `scripts/`, `pisco/configs/` and `expQ/*/`.
- Agent-QA numbers before 2026-07-15 are on buggy labels (`my_qa_fixed.json`). Older open items: [raft] gpt-4.1 relabel
  not launched (needs `OPENAI_API_KEY`); [bidi_ablation] causal 4B→4B finetune 162668 never evaluated.
