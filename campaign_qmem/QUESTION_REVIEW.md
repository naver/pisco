# QUESTION REVIEW -- 2026-12-10_1801   (a READ-ONLY reviewer that did not write the law; written by expmon, not by a wake)

Law reviewed: sha ff4c2dafa05f1b97. Editing CAMPAIGN.md voids this review: run `expmon campaign review-question` again.

**Verdict: CLEAR, the campaign may be armed.** Yes, this campaign can settle your decision. It trains the same finetune with the question turned into compressed slots, at two seeds. It then compares that model with the normal finetune, question by question, on the documents set (photos, text and mixed sets as guards), with a check that the scoring can show a gap. The one thing to add: on photo rows, compressing the question also changes how the image is padded during training, so the photo guard result mixes two changes and should be reported with that named.

## What decision is this campaign for?
Whether to add the question-as-slots switch to the finetune recipe as the one uniform design, at question rate 8 (or a finer rate if 8 loses), or to keep the question in plain text.

## Can an outcome of these arms change it?
**yes**. The deciding arm trains a model for the task: the same finetune as the control, with the question as slots during training and at eval, at both seeds. It is read paired, question by question, against the control of the same seed. It uses the judge metric the decision depends on, on the documents set, with photos, text and mixed sets as guards. A lower confidence bound below -3 pt at either seed means keeping the plain-text question. A pass means handing the switch off as a candidate. The ±2-pt c
> QC-ft read with `QC=1` minus `ft_P_s<same seed>` read plain.

## What is missing?
- Advice: List a second difference of the trained arm on photo rows: with the question compressed, each one-image photo training row (8,000 of 28,000) becomes a two-row compressor batch (image plus question). That moves the image's slots off the one-row padding path, where pads leak into the slots and which the control trained on. G0 should count those rows, and the photos guard should be read with this con The law says a comparison with an unlisted difference is not a result. The config check cannot see this difference, because it comes from batch shape, not from a config key. The documents rows already hold four pages, so the headline read is unaffected. On photos, though, removing the pad leak could hide a loss caused by the question slots, or add to it. This change on its own was never measured o
  > the finetune (bs 1, one image per photo row, padded to 64) takes that path, so turning it on changes training (CLAUDE.md)
