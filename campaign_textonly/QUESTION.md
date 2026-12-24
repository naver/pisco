# Question for campaign textonly

The owner's words (pisco chat, 2026-12-24):
- "i think we need to also go back to a text only pisco: to see whether the new recipe(s) for building a training
  set work: we need waypoint to compare. and text-only maybe a easy one to have. we are not clear about the way the
  training steps and datasets should be: am i right?"
- "in pisco paper no pretraining was done, only finetuning."
- "yes, draft the text-only ladder campaign"

**On plain text only, which training steps does a compressed model need to answer as well as the uncompressed
decoder, and how large must the question finetune be? Run the ladder — the paper's finetune alone with no
pretraining, text pretraining plus that finetune, today's page-pretrained model plus that finetune — at 8 tokens per
slot, read on the two text question sets with today's judge, and leave ONE fixed text-only reference (model, recipe,
scores, cost) against which a new training-set recipe is tested before it is tried on pages.**

The decision it serves: (1) which stages the next chains keep (is text pretraining needed? does page pretraining help
or hurt text?), (2) how many rows and which learning rate the question finetune gets (today 28,000 rows at 2e-5 on the
page chain; the paper about 500,000 at 1e-4), (3) the reference every later training-set recipe is compared with.

## What is already measured (do not re-run; sources to quote)
All compressed rows: 8 tokens per slot, answer cap 512, Qwen3-8B rubric judge, n 1,500 per set, seeds 42 / 43.
- Uncompressed Qwen3.5-4B: MRQA `eval_data/text_mrqa_ood_1500` **.807**; HotpotQA at 10 paragraphs
  `eval_data/text_hotpotqa_1500` (TOPK=10) **.812** (`expQ/base_qwen35_4b/eval/`).
- Page pretraining with no question finetune: MRQA .651 (old dataset, `expQ/evalcheck/P_s2/eval`) / .680 (first-shot
  dataset, `expQ/qgen/D_s2/eval`).
- Default finetune (20,000 page rows + 8,000 photo rows, no text; `expQ/firstshot/ft_D_s4x`): MRQA .712 / .715,
  HotpotQA .578 / .585.
- The same finetune + 4,000 text questions and text chunks up to 1,024 tokens (`expQ/firstshot/ft_Tfull_s4x`): MRQA
  .735 / .725, HotpotQA .675 / .676 — still 7 to 8 pt and 14 pt under the uncompressed decoder.
- **The slots hold the text.** 300 MRQA passages rebuilt from the slots (`scripts/evalcheck/text_rebuild.py` +
  `binding.py --ref-field ref`, files `expQ/evalcheck/rebuild/{S1,P,D}_mrqa.json`): words 97.3 / 99.2 / 99.4%, numbers
  99 to 100%, a number next to its label 99 to 100%, for the text-pretraining-only model and the two page-pretrained
  models. So on text the loss is in answering from the slots, i.e. in the question finetune.
- The question finetune erases what page pretraining adds: before it the first-shot dataset is ahead on MRQA by
  +2.9 pt [+1.0, +4.8]; after it −0.6 / −0.4 pt (ledger 2026-12-24, job 204653).
- July 2026 text-only run of this repo (memory `pisco-qwen35-4b-experiments`, `expQ/ft_100K_4b_{1M,2M,5M}_*`):
  text pretraining on 1M / 2M / 5M chunks, then 100,000 text questions of `maxoul/pisco_finetuning_data` at lr 1e-4
  (bs 4 x accum 32, chunks of 256 tokens, one A100, 9.0 h = jobs 144095 / 144096). Pretraining size and objective made
  no difference after the finetune. That model is in the OLD slot layout (no spread positions). Its read on the two
  text sets with today's judge is job **204778** (label evalcheck, stage text_waypoint): ADOPT its result, it is the
  first rung of the ladder; never duplicate it.
- The text-pretraining-only model of today's chain read with no finetune: job 204696 (`expQ/evalcheck/S1/eval`;
  documents .183, MRQA pending): adopt.
- The PISCO paper (arXiv 2501.16075, Findings of ACL 2025): no pretraining, sequence-level distillation from the
  uncompressed decoder's answers; this repo's `pisco/configs/finetune.yaml` = 500,000 rows of
  `maxoul/pisco_finetuning_data`, lr 1e-4, 1 epoch, `model_name_or_path: null`. `pisco/train.py:163-174` builds a new
  model from the config when no start model is given, so a finetune with no pretraining is launchable here. Differences
  from the paper to state, not to remove: one `<MEM>` token type, slots proportional to length (8 tokens per slot, the
  paper 16x with a fixed count), a mandatory connector MLP that starts random.

## What exists on disk
- Start models: none (new model from the config); text pretraining in today's layout
  `expQ/archq3/pt_text_5M_spread/model` (5M chunks of 256 tokens, lr 5e-5, bf16, spread positions stride 8, LoRA r 64);
  page-pretrained `expQ/rebuild/P/model` (old dataset) and `expQ/firstshot/D/model` (first-shot dataset).
- Training questions: `maxoul/pisco_finetuning_data` in the HF cache (`HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache`,
  3.0 GB, offline); `data/firstshot_text_ft_4k_teacher` (4,000 HotpotQA / MRQA rows with teacher labels).
- Test sets: `eval_data/text_mrqa_ood_1500`, `eval_data/text_hotpotqa_1500` (10 paragraphs), `eval_data/longdoc_text_1500`
  (long text documents, a repeat set). The paper's own benchmark (BERGEN) was run in July through `eval_bergen_4b.sh`
  (old PISCO reference Match .592); whether it runs today is not checked.
- Read path: `scripts/longdoc/eval_seq.sbatch MODEL pisco CML=4096 <mrqa set> TOPK=10 <hotpot set>` with
  `--env MNT=512 --env PX=1003520`; pairs by `scripts/paired_judge.py`. Job 204778 shows a text-only checkpoint loads
  in it.
- Cost data: 100,000 text questions = 9.0 GPU-h on one A100 (so 500,000 ≈ 45 GPU-h per run); a two-set text read
  0.9 to 1.0 GPU-h; text pretraining on 5M chunks was 4 A100 x 80.6 h and is NOT to be repeated.

## Rungs the owner asked for (the drafter orders them and prices them; one variable per rung)
1. Reference points already on disk or running (0 new GPU-h): uncompressed, today's chain, the July text-only model.
2. The finetune alone, no pretraining (the paper's recipe, at this repo's architecture and 8 tokens per slot).
3. Text pretraining + the same finetune.
4. Today's page-pretrained model + the same finetune (does page pretraining help or hurt text?).
5. The size of the finetune: the same start at 28,000 / 100,000 / 500,000 rows; and the learning rate 2e-5 against
   1e-4 at one size. This is what transfers to the page chain, whose finetune is 28,000 rows at 2e-5.
A full 500,000-row run at two seeds is 90 GPU-h per rung: the cheap sizes come first and the 500,000-row runs sit
behind an owner checkpoint.

## Checks before any training (feasibility)
- Overlap: no question of `maxoul/pisco_finetuning_data` may be a question of the two test sets (MRQA out-of-domain
  sources, HotpotQA); count it, drop the overlapping rows, or name the limit.
- The finetune with no start model must build, train 20 steps with a finite loss and save a checkpoint that the read
  path loads (the connector starts random; this path has not been run since the multimodal work began).
- The instrument: `scripts/paired_judge.py` must re-derive a recorded difference (the text finetune minus the default
  finetune on HotpotQA = +9.7 / +9.1 pt) and give 0.0 for a file against itself.

## Rules that bind (owner)
- Compression is question-independent (no OSCAR direction); no raw-page or route-then-expand proposals.
- One variable per round; two seeds (42, 43); the score is judge accuracy paired per question, never a loss alone.
- "Good enough" = within 2 pt of the uncompressed decoder at <= 8 tokens per slot: report the gap in every table,
  with the compression column, next to the uncompressed baseline on the same questions.
- No edit to training or eval files while a campaign has cells running or queued (`pisco/*.py`, `pisco/configs/`,
  `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`, `scripts/paired_judge.py`, `eval_mm_4b.sh`): new launchers go under
  `scripts/textonly/` and are written by the pisco chat before arming (as for campaigns passes and textarm);
  outputs under `expQ/textonly/`.
- Never raw sbatch; never the login node for compute.
- Live siblings in the same tree: `textarm` (ARMED 2026-12-24; wider question finetune on the page chain; shares the
  a100s and the wake quota), `passes` and `textslots` (drafted, not armed).
- The 4,000 text rows of `data/firstshot_text_ft_4k_teacher` and campaign textarm's 12,000-row set are that
  campaign's: read them, never rebuild or rewrite them.
