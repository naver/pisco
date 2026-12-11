# Campaign firstshot — question for the law (owner decisions 2026-12-10 / 11)

Full background: `docs/firstshot_dataset.md`. Terms: slot = one `<MEM>` vector (8 tokens of content); stage 2 = page
pretraining; finetune = question answering on 28,000 rows; teacher = the uncompressed Qwen3.5-4B.

## Question
1. Does a stage 2 rebuilt on **new image sources** — everything else exactly the fp32 control `expQ/rebuild/P/model`
   (its overrides: `expQ/rebuild/P/.hydra/overrides.yaml`; start `expQ/archq3/pt_text_5M_spread/model`, task shares
   p_text .5 / image AE .2 / image continuation .05 / describe .15 / find .1, KL .5 with teacher inputs, lr 3e-5,
   160,000 rows, 1,003,520 px, fp32 trainable weights, seed 43) — give slots that keep more of a page and answer more
   document questions, without losing photos or text?
2. (arm T) Do slots from a **frozen** compressor serve a task that compressor was not finetuned on (text questions)?
   Campaign qafreeze passed only on the same task and the same rows.

The owner can afford very few dataset attempts: this is the one shot. One variable for question 1: the data.

## Data (all built by the pisco chat; paths absolute under /beegfs/scratch/user/hdejean/pisco)
| set | rows | path | control P used |
|---|---|---|---|
| PDF pages, every row described | 50,000 | `data/firstshot_pdfa_desc` | 80,000 (half described) |
| Wikipedia screenshots, every row described | 20,000 | `data/firstshot_wiki_desc` | 30,000 (half described) |
| photos | 40,000 | `data/mm_pretrain_natural_desc:40000` | 50,000 |
| new page types: scans 10,000, app screens 4,000, tables 3,500, web pages 3,000, diagrams 2,246, infographics 2,118 | 24,864 minus overlap drops | `data/firstshot_pages_desc` (teacher transcription as `text`, teacher description; 980 looping transcriptions replaced by the description) | none |
| charts with captions | 10,000 | `data/mm_pretrain_charts_desc:10000` | none |
| navigation frames | 5,000 | `data/nav_pretrain_desc:5000` | none |
| short texts, 8-64 tokens (5,000 questions, 5,000 passages) | 10,000 | `data/firstshot_short_texts_desc` | none |
| arm T: text questions (2,000 HotpotQA train with 2 gold + 2 distractor paragraphs; 2,000 MRQA train in-domain, one passage), teacher labels | 4,000 | `data/firstshot_text_ft_4k_teacher` | none |

Teacher transcription checked: word recall .939 (median .994), precision .954 on 200 PDF pages with a true text layer.

## Gates
- **Gate 0, feasibility (no training GPU):** collator dry run `scripts/firstshot/dryrun.py` (no row without a target;
  task counts, describe / find fallbacks, transcription targets over 768 tokens, decoder inputs at the 1,024 limit,
  per source); overlap check `scripts/dedup/page_hash.py` v3 health OK and its confirmed matches dropped; the
  control P's page word recall on `eval_data/firstshot_recall_pages` (scans, web pages, app screens, tables,
  charts; held-out pages, not in the training set); 20-step shake-out of the new stage 2 (finite loss, memory,
  task-count log).
- **Gate 1, slots (before any finetune):** page word recall (`scripts/firstshot/recall.sbatch`, i.e.
  `scripts/longdoc/mem_recall.py` as a tool; paired by `scripts/longdoc/recall_pair.py`) of the new stage 2 against
  P on: eval gold pages (`mm_docqa_1500_1m`, 120 per source; P recall infovqa .529, mpdocvqa .782, slidevqa .781,
  files `expQ/rebuild/recall/p_docqa.json`, `ref_docqa.json`), held-out dense PDF pages (`slotcheck_dense100_heldout`,
  P .777, `p_heldout.json`), and the new-type pages. Owner's bar to propose: eval gold pages +3 pt with the CI above 0;
  held-out dense PDF not below −2 pt (the PDF share drops from 80k to 50k rows).
- **Gate 2, answers:** the P finetune recipe (`scripts/rebuild/ft.sbatch`: 28,000 rows, 1 epoch) from the new stage 2
  at seeds 42 and 43, against `expQ/rebuild/ft_P_s42`, `ft_P_s43`. Paired judge (`scripts/paired_judge.py`, Qwen3-8B
  rubric), answer cap 512, 1,003,520 px, on house documents (`mm_docqa_1500_1m`), photos (`mm_naturalqa_1500`), text
  (`text_mrqa_ood_1500`, CML 4096), and two sets never scored before: `eval_data/heldout_docs_1m` (365 unused
  InfoVQA 218 / MP-DocVQA 91 / SlideVQA 56 questions) and `eval_data/heldout_charts_1m` (ChartQA 63 + PlotQA 437) —
  the control finetunes must be read on these too. Bar to propose: documents ≥ +3 pt, CI above 0, both seeds;
  photos and text: no loss of ≥ 1 pt with the CI wholly below 0; held-out sets reported, same sign expected.
- **Arm T (owner checkpoint first; after gate 2's finetunes):** 28,000 + 4,000 text rows from the new stage 2, two
  ways per seed: T-full (everything trains) and T-frozen (the compressor + connector of the new 28k finetune frozen,
  a fresh decoder adapter from the new stage 2: campaign qafreeze's hybrid init + `freeze_compressor=true`). Text
  passages reach 1,126 tokens: `compressor_max_length` 1,024+ for both T arms (today 256 cuts them silently). Read
  on text (MRQA, HotpotQA `text_hotpotqa_1500`) + documents + photos. Bar: T-frozen − T-full ≥ −2 pt on text, no CI
  wholly below 0, both seeds.

## Rules and context
- Owner rule: no edit to training or eval files while a campaign has cells running (`CLAUDE.md`); new code in new
  files. One variable per arm. Owner checkpoints: before arm T, before any re-run, before spending past the budget.
- Live sibling campaigns: `campaign_longread` (long-input finetune, running), `campaign_qmem` (question as slots,
  running). Do not touch their jobs or files.
- Rough budget (to check): stage 2 ≈ 25 GPU-h (fp32), recall ≈ 6, two finetunes ≈ 24, arm T four finetunes ≈ 48,
  evals ≈ 30 → ≈ 135 GPU-h.
- Dead ends not to retry (campaign rebuild): more transcription share, random-window targets, cleaned finetune labels.
