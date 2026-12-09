# QUESTION REVIEW -- 2026-12-09_1751   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 03c9a3a8c7e50f39. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** Yes, this campaign can settle its question. It compares a finetune that shows the decoder 10-40-page document rows against the ordinary finetunes from the same start, on real 40-page PDFs, paired per question at a 512-token answer cap, and it checks the new metric against a known result first. Both fixes from the last review are in the law; the one remaining point is optional: use the eval's existing switch that adds pages from other documents, so the held-out long-row check always runs instead of being skipped.

## What decision is this campaign for?
The owner will decide whether to hand the finetune that shows the decoder long document rows (10-40 pages, 1,000-5,000 compressed slots) to the pisco chats as the candidate finetune recipe, or drop it. The test is whether it shrinks the extra accuracy loss from 10 to 40 pages against the ordinary finetune from the same fp32 stage-2 start, with every number first re-measured at a 512-token answer c

## Can an outcome of these arms change it?
**yes**. The number that gates the campaign is the one the decision needs: the change in the 10-to-40-page drop, long-row finetune minus ordinary finetune. It is paired per question on 1,407 real 40-page PDF questions per seed. Both finetunes start from the same checkpoint, and the ordinary finetunes already exist as the control. The control and the uncompressed decoder are re-scored at the 512-token cap before any training arm is read. The new metric must first reproduce a recorded inference result that
> Δ_drop = (arm p40 − arm p10) − (control p40 − control p10), paired per question, n = 1,407 pairs per seed

## What is missing?
- Advice: For the reported row on held-out long rows, use the house documents set with the eval's existing extra-pages switch (XD=36, TOPK=40, a decoder prompt limit of at least 6,144). Run it on the long-row finetune at seed 42 and on its control, so that the row is never skipped for lack of unused training rows. The law says to skip this row if no rows outside both finetunes exist. Both finetunes use all 20,000 rows of the document training source. The eval already has a switch that pads each question with pages from other documents of the same source and shuffles them. That is exactly how the training long rows are built, and it runs on the house documents set, which neither finetune saw. Without this ro
  > add N pages of other documents of the same source, then shuffle (with_distractors) (scripts/eval_mm_docqa.py)
