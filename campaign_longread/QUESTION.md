Owner, 2026-12-09, pisco chat: "both as recommended". The recommendation the owner accepted, word for word:
"start the next campaign? I recommend the long-input finetune, since you already approved it, with fp32 stage-2
weights held fixed. Or first raise the answer cap for the uncompressed decoder, so later comparisons measure it
fairly." "Both" = do the two, the answer cap first.

1. Answer cap (hand-off 8d45d0). The shared eval cuts every answer at 32 tokens (eval_mm_4b.sh), which cuts the
   uncompressed decoder's sentences: on LongDocURL its judge score went .340 at cap 32 -> .717 at cap 256 (campaign
   longdoc, jobs 191634 -> 191669); on text passages 33-47% of uncompressed answers hit the cap. Since 2026-12-09
   eval_mm_4b.sh takes env MNT=N (default 32, byte-identical; another value writes `_mnt<N>` files and the
   `max_new_tokens=<N>` factor; scripts/longdoc/eval_mnt.sbatch is now a pass-through to it). Re-measure the
   yardstick at a raised cap (longdoc used 512: 0.6-2.2% of answers at the cap) for the uncompressed decoder and for
   the models this campaign compares, on the house sets (eval_data/mm_docqa_1500_1m documents, mm_naturalqa_1500
   photos, text_mrqa_ood_1500 text) and on the long-document sets it gates on, before any training arm is judged.
   Old cap-32 numbers stay as recorded; nothing is overwritten.

2. Long-input finetune (hand-off 41c66d, owner "yes" 2026-12-01; full evidence docs/longdoc_diagnosis.md,
   campaign_longdoc/RETRO.md). Compressed models lose 6.5 / 5.3 pt more at 40 pages than at 10 on LongDocURL
   (seeds 42 / 43); today's finetune never shows more than 488 <MEM> slots in a row. Teach the decoder to read long
   inputs: finetune with document rows of 10-40 pages (1,000-5,000 slots). Suggested gate (from longdoc): the new
   finetune's 40-page minus 10-page drop shrinks by >= 3 pt at both seeds vs its control, with no loss >= 1 pt on
   mm_docqa_1500_1m (and the photo / text guards the house uses).

   Held fixed: the fp32 stage 2 of campaign rebuild (hand-off 227024, consistent with +2-3 pt on documents, not
   confirmed): stage-2 model expQ/rebuild/P/model. Its ordinary finetunes already exist and are the natural control:
   expQ/rebuild/ft_P_s42/model, expQ/rebuild/ft_P_s43/model (launcher scripts/rebuild/ft.sbatch, 28k rows, bs 1).
   One variable per round: the long rows are the variable; the start checkpoint, recipe and judge stay.

Owner rules that bind: one variable per round; judge-scored gates (Qwen3-8B rubric, paired, scripts/paired_judge.py);
every capability tested on text, image and mixed documents; probe before training where a cheap inference probe can
answer; no route-then-expand / raw-page expansion proposals; never compute on the login node.
Not in scope (owner asked about it, not decided): query-dependent compression.
