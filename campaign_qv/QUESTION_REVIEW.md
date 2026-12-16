# QUESTION REVIEW -- 2026-12-16_2002   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 224f213050868f97. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** The campaign decides whether to adopt a page-pretraining stage that also trains the model to answer detail questions and to write a page's numbers and chart tables, or to keep the current one, and it can decide that: the two question-answering finetunes differ from the already-measured control finetunes only by that pretraining stage, and the deciding read is judge accuracy on the same 1,500 document questions at two seeds, with the control's scores, the uncompressed model's scores and byte-identical evaluation code already on disk. Cheap checks before the costly finetunes (page number recall 

## What decision is this campaign for?
Adopt, or not, a page-pretraining stage that also trains the decoder to answer detail questions and to write a page's values (chart tables, lines holding a number) as the recipe for the next page-pretraining run, instead of keeping the current first-shot one.

## Can an outcome of these arms change it?
**yes**. The deciding read is judge accuracy on the 1,500 house document questions, paired per question at two finetune seeds, between a finetune started from the new pretraining run and the already-recorded finetunes started from the control run; I checked both launchers and each is the control recipe with exactly one thing changed (the collator keys for the pretraining run, the start model for the finetunes), the control's six evaluation files and the uncompressed decoder's reads are on disk at the sam
> **PASS = documents >= +3 pt with the CI above 0 at BOTH seeds; no guard (photos, text) loses >= 1 pt with its CI wholly below 0.**

## What is missing?
- Advice: Beside the guard rule of the deciding read, print the measured chain-to-chain spread of the guard sets from the earlier stage-2 rebuild campaign (photos -1.5 and -3.3 points, text -1.0 point between two finetune chains of the control recipe), so that a photo or text loss of 1 point with its confidence interval below zero is reported against that spread instead of being read on its own as proof tha The law states a seed floor for documents only (0.6 / 0.9 points), but the photo guard is set at 1 point while two chains of the same control recipe have already differed by 3.3 points on photos with the interval wholly below zero; without the floor printed next to it, a guard trip of that size could overturn a document gain that is real.
  > .652 vs R s43 .685: -3.3 pt [-5.1, -1.4] p .001 (s43 finetune floor 3.3 pt; s42 was -1.5)
- Advice: State in the results document, beside the deciding table, that the new recipe and the control each rest on a single page-pretraining run with the data order fixed, so that passing at both finetune seeds bounds finetune-seed noise only and not run-to-run noise of the pretraining stage itself. The project's own data notes list one pretraining run per chain as an open flaw, and the last stage-2 change landed at +3.3 then +2.1 points on documents, exactly the band where a single unreplicated pretraining run decides whether the bar is cleared; the owner should read a pass knowing which noise the two seeds do and do not cover.
  > one pretraining run per chain; data shuffle fixed at 42 (`pisco/train.py:192`) (docs/firstshot_dataset.md)
