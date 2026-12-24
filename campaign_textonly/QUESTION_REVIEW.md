# QUESTION REVIEW -- 2026-12-25_0106   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 5237ad2f593033f2. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** This campaign asks which pretraining steps a text-only compressed model needs before its question finetune, and how big that finetune must be; its rungs can settle it, because they differ only in the start weights or in one finetune knob, they train on the same text question data, and they are read on the same two text question sets, paired per question at two seeds, beside the uncompressed decoder and a swapped-document floor. Three cheap additions would make the result safer rather than possible: replicate the no-pretraining rung over two random starts, measure the learning rate also at the 

## What decision is this campaign for?
Whether the next training chains keep text pretraining and keep page pretraining before the question finetune, how many question rows and which learning rate that finetune gets, and which single text-only model becomes the fixed reference every later training-set recipe is tested against.

## Can an outcome of these arms change it?
**yes**. Each rung changes only the start weights, or only the row count, or only the learning rate (checked in the launcher scripts/textonly/ft_to.sbatch, which shares one finetune block), and all three starts share compression rate 8, the spread slot layout, stride 8 and the same backbone, with the page-pretrained start built on top of the text-pretrained one — so the ladder is nested and each difference isolates one training step. The score is judge accuracy on two external text question sets, paired 
> Deciding differences: **S1 − F** (text pretraining) and **S2 − S1** (page pretraining on text).

## What is missing?
- Advice: The second cell of the no-pretraining rung is run with a different model-initialisation seed as well as a different data order, so the one rung whose connector and adapters start from random numbers is replicated over two draws of that random start. Both of its cells build the model under the same module-level seed 42, so a single unlucky random connector would depress both replicates alike and be read as proof that text pretraining earns its place; every other rung starts from fixed trained weights, so only this one carries that risk.
  > The seed changes the data order and dropout only: arm F's new connector and adapters are initialised under the module-level seed 42 at both seeds.
- Advice: The learning-rate comparison is also run at 28,000 rows, not only at 100,000, so the rate handed to the page chain is measured at the number of rows that chain actually trains on. The rate is varied only at 100,000 rows (781 optimiser steps) while the page chain's finetune is 28,000 rows (218 steps), and the best rate moves with the number of steps, so a 'no difference registered, keep 2e-5' reading at the large size may not hold at the small one; the extra cell is about 2.5 GPU-h per seed.
  > | **L. the learning rate** | `ft_to.sbatch L <seed>` | `hf_training.learning_rate` 1e-4 → 2e-5 | S2's start and recipe, 100,000 rows | gate 2 | 18 + 2 |
- Advice: Before the first gate is read, one recorded model pair with a known MRQA difference (the finetune with extra text rows against the default finetune, +2.3 pt at seed 42) is re-read in the 256-token-chunk regime, so the reading that decides MRQA is shown to register a known training difference. All of the pre-registered known positives are re-derived from one-chunk files, while the owner made the 256-token-chunk read the deciding one on MRQA; the chunked read of the default finetune already exists, so one cheap read completes the control in the regime that actually decides.
  > on MRQA the deciding read of gates 1 and 2 is the 256-token-chunk read for every cell (the regime all arms train in)
