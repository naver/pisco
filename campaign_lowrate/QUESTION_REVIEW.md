# QUESTION REVIEW -- 2026-12-14_2010   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 451e8ca142dc60de. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** This campaign re-reads two already-trained models at 4 and 2 tokens per memory slot on 10-, 20- and 40-page documents, and reports whether a fresh training round at a lower rate (about 60 GPU-hours) is worth proposing; its arms can settle that, because every possible outcome — a clear gain, a gain that dies with length, or nothing — maps to a different next step for you. The one real weakness is that the probe meant to tell "the extra slots hold nothing new" from "the slots hold more but this decoder cannot read them" runs on an earlier training stage and on short 4-page documents, not on the 

## What decision is this campaign for?
Whether to spend about 60 GPU-hours training a new compression chain from scratch at a lower rate (4 or 2 tokens per memory slot, so 2x-4x more slots per page) for long documents, or keep today's rate of 8 — the campaign itself only reports numbers and switches nothing on.

## Can an outcome of these arms change it?
**yes**. Each of the three possible outcomes leads the owner somewhere different (a gain of at least 3 points at both seeds on 10 and 40 pages = propose the training round; a gain at 10 pages but a loss at 40 = the decoder must first be trained to read many slots; nothing anywhere = more slots is not the lever), and the arms measure exactly the quantity those readings use: judge accuracy on the same long-document question sets, paired question by question against recorded reads of the same two models at 
> M — recall flat across rates = the extra slots hold nothing new (more slots is not the lever, trained or not);

## What is missing?
- Advice: Add one slot-content recall row at rate 8 and rate 4 on the seed-42 finetune that the answer arms actually read (same 120 gold pages), or, if that model cannot transcribe well enough to read, say plainly in the deliverable that the slot-content probe was measured on the earlier stage-2 model and on 4-page house pages, not on the weights and not on the long document pages the answers come from. The fixed reading lets a flat recall row close the whole question ('more slots is not the lever, trained or not'), but that row is measured on different weights, and on different pages, from the answers it would close.
  > at rates 8 / 4 / 2 on the control's STAGE-2 model `expQ/rebuild/P/model` (the transcription task lives in stage 2)
- Advice: If the rate-4 read with the decoder position step set to 4 differs from the step-8 read by more than the noise band at seed 42, repeat that cell at seed 43 on both 10 and 40 pages before any step-4 number enters the owner's reading. A chain trained at rate 4 would use position step 4, so this is the configuration closest to the decision, yet it runs at one seed only while the owner's bar requires two seeds — a step-4 gain where step 8 shows none would leave the decision unsettled.
  > (eval_mm_4b.sh's config-override switch; no file edited), p10 and p40, seed 42
- Advice: State in advance that the 4-page house-document cells at rates 4 and 2 are read first as the direction check for the whole readout — a recorded inference-only rate change already moved that score — and that a difference of exactly zero there means the pipeline is not registering the rate, so the long-document rows decide nothing that round. The law admits it has no planted-case control for this particular readout; the short-document guard cells cost nothing extra and can serve as one, which protects the 'no gain anywhere' branch from being a plumbing failure read as a scientific answer.
  > a second program on planted cases — exists for the JUDGE
