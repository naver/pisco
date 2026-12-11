# QUESTION REVIEW -- 2026-12-11_2344   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha 4ffab966200dcc02. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** Yes, this plan can settle the owner's decision. The training round compares a finetune with one fixed instruction against the ordinary finetune: same start model, both seeds, 1,500 paired document questions, judge-scored, plus a check that the score can move. The zero-shot round comes first, has blocking checks against a mere format effect, and only decides whether training is worth the GPU-hours. Two non-blocking additions: if the training round passes, report it as 'a fixed prefix helps' (no content-free training control tells the words from the prefix), and add the mixed image-plus-text set

## What decision is this campaign for?
Decide whether to add one fixed instruction (the same text for every page, never the question) to the compressor input in the finetune recipe. Slots stay question-free and reusable. The decision runs in two steps: first, whether the zero-shot read justifies spending GPU-hours on the instruction finetune; then whether to adopt that finetune or drop the idea.

## Can an outcome of these arms change it?
**yes**. The training round measures exactly what adoption depends on. It trains with the instruction and compares against the ordinary finetune of the same seed, from the same fp32 stage-2 start. It pairs on n 1,500 document questions, judge-scored at cap 512, with both seeds read on this campaign's own code. A known-positive check (uncompressed decoder beats the control by at least 10 pt) shows the metric can move. A pass at both seeds leads to adoption; a tie or loss means dropping the idea. The zero-
> Instruction-finetune read with its instruction, minus `ft_P_s<same seed>` read plain, both on this campaign's own code.

## What is missing?
- Advice: If the instruction finetune passes, report it as 'a fixed prefix in training helps'. Do not call it 'the instruction's words help' unless a later finetune with the content-free prefix ('A question will be asked about this document.') is beaten by the same seed's instruction finetune. The zero-shot pass needs the instruction to beat the content-free prefix, but the training pass has no such check. A fixed prefix also adds about 2% more slots per page and a learned constant input. Either could produce the gain. Adoption of the recipe stands either way, so this does not block, but the owner's question ('does compressing with an instruction help') would be answered wrongly.
  > PASS = documents ≥ +3 pt with the CI above 0 at BOTH seeds, and no guard (photos, text) losing ≥ 1 pt with its CI wholly below 0.
- Advice: The instruction finetune's reads include the mixed image-plus-text set (eval_data/slotcheck_docqa_imgtext_500, TOPK=8) for both the instruction finetune and the ordinary finetune at each seed, inside the existing read budget. A loss there counts as a guard failure of the training gate. Under the owner's rule, every capability is read on text, image and mixed documents. The zero-shot round reads the mixed set, but the training round reads only documents, photos and text (3 reads per seed). Measured cost is about 0.33 GPU-h per 1,500-question read, so a 500-question mixed read fits in the ≈4 GPU-h already set aside for reads.
  > plus 3 reads per seed ≈ 4
