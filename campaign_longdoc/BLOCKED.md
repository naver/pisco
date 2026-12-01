## Final checkpoint: close the long-input diagnosis and pass its training idea on

In plain words: if you say yes, this diagnosis campaign stops using GPUs and writes its wrap-up; its one training idea
(teach the decoder to read long documents) waits for a training campaign you start later. It costs 0 GPU-hours now.

**What.** Every probe the law allows is done: 101 of 111 runs, 98.3 of 116 GPU-hours. You funded one repeat on new
documents on 2026-11-30. It could not run. The new set (MMLongBench-Doc, at 10 and 40 pages) keeps only 282 usable
questions (job 194603). The minimum, fixed before the build, was 300. Most questions sit on PDFs under 40 pages (491),
or have no answer (242). The download skipped one PDF, but that PDF holds at most 7 usable questions, so the count
stays under 300 either way. By the law, the slot-reading result now closes on its one read.

**The answer, ranked by questions lost.** Set: LongDocURL, 1,407 questions, seeds 42 / 43. Score: judge accuracy
(Qwen3-8B rubric), higher is better, paired per question. pt = 1 point of accuracy.
Compression rate: 8 tokens per slot, ~120 slots per page.

| rank | cause | accuracy lost, pt (questions of 1,407) | status | training it points to |
|---|---|---|---|---|
| 1 | compression itself, at every length. Compressed vs uncompressed reader at 10 pages: .507 vs .672 (s42), .489 vs .672 (s43) | −16.6 / −18.3 (~233 / ~258) | measured, both seeds, every set | better slots: the stage-2 rebuild campaign, running now |
| 2 | extra loss as page-image documents grow from 10 to 40 pages | −6.5 / −5.3 (~91 / ~75) | decided, both seeds, 3 of 4 scorers | split in 2a-2c |
| 2a | of which: the decoder reads ~4,800 slots worse than ~580. Keeping the most-attended eighth of the slots helps at 40 pages, not at 10 | +2.8 / +3.3 recovered (~40 / ~47) | consistent with, NOT confirmed: seed 42 is under the 3-pt bar, and the repeat set was too small | train the decoder on long inputs: rows with 10-40 pages (1,000-5,000 slots; training today shows at most 488) |
| 2b | of which: position ids past the trained range | −0.6 / −0.1 | not a cause, both seeds | none |
| 2c | of which: not explained | ~2-4 (approximate) | — | — |
| 3 | long-chunk stage 1 (1,024-token chunks) | −6.2 / −4.3 on 4-page documents (of 1,500) | closed: the page slots hold fewer words | keep the 256-token stage 1 |
| — | the evaluation itself | — | sound on the long-document sets; the shared 32-token answer cap underrates the uncompressed reader (handed to the pisco chats) | none here |

Details and every CI: `docs/longdoc_diagnosis.md`.

**Options.**

| option | what happens | GPU-hours | note |
|---|---|---|---|
| A. close now | next wake writes RETRO.md, the one-line retro, and STAND-DOWN. Cause 2a reaches you as a proposed training arm | 0 | can be undone: re-arm the campaign |
| B. a different repeat for cause 2a | build another long-document set (or compare 10 vs 30 pages) and re-run 5 eval jobs | ~6-8, plus new cells | the law forbids a second repeat: only you can change that. Expected effect ~3 pt against a 3-pt bar, so likely between the bars again |
| C. test cause 2a by training | a finetune with 10-40-page rows, paired against R | tens | training is outside this campaign: a new training campaign |

**Recommendation: A** (0 GPU-hours). Schedule cause 2a's training arm after the stage-2 rebuild campaign reports,
because both change what the model trains on in the same stages, and one variable per round keeps them apart.
