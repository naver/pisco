## End checkpoint: close the long-input finetune as "not passed, a trade-off", or fund a round to remove its cost?
In plain words: the long-input finetune makes compressed models lose much less when a document grows from 10 to 40 pages (+4-5 pt at both seeds), but it costs about 2 pt on ordinary 4-page documents; I recommend closing it as "not passed" with that trade-off written down and the two models kept on disk (0 GPU-hours), instead of a fix round (about 45 GPU-hours, more than the 27.6 left).

**What is asked.** The law's stop rule: the campaign closes when the arm-T gate is read at both seeds and you have
answered this end checkpoint. Both seeds are read. Nothing is running.

**What was found** (Qwen3-8B judge accuracy ↑ in [0, 1], 1 pt = .01, answer cap 512 tokens, each difference paired
per question with a 95% bootstrap CI; compression 8 tokens per `<MEM>` slot ≈ 120 slots per page).

| seed | 10 pages ↑ | 40 pages ↑ | drop 10 → 40 | control's drop | Δ_drop (bar ≥ +3, CI > 0) | house documents, 4 pages, vs control | photos | text |
|---|---|---|---|---|---|---|---|---|
| 42 | .525 | .488 | −3.7 | −8.6 | **+4.9 [+2.3, +7.5]** met | **−2.0 [−3.9, −0.1]** guard FAILS | −0.9 [−2.3, +0.6] | −1.5 [−3.1, +0.1] |
| 43 | .521 | .484 | −3.7 | −7.9 | **+4.2 [+1.6, +6.7]** met | −1.9 [−4.1, +0.3] held, just | −0.5 [−2.1, +1.1] | −0.2 [−1.6, +1.2] |
| uncompressed decoder | .672 | .659 | −1.4 | | | .824 | .707 | .807 |

- By the law the arm **does not pass**: the documents guard fails at seed 42. The loss is the same size at both seeds
  (−2.0 / −1.9), so it is very likely real, not noise.
- Descriptive rows (seed 42, decide nothing): on house documents padded to 40 pages the finetune ties its control
  (+0.3 [−1.7, +2.3]); on long text it is better only at 32k tokens (+5.1 [+1.2, +9.0]) and worse at 4k-8k (−3.3,
  −3.1). The finetune trades short-input accuracy for long-input robustness, on text as on pages.
- Sensitivity (decides nothing): paired with the control's November-code files instead of its re-read, seed 43's
  Δ_drop is +3.3 [+0.7, +5.9]; still above the bar.
- Full tables: `docs/longread.md` sections 3-4. Jobs: training 195856 / 196320, gate reads 196288 / 196321,
  control re-read 196490, descriptive rows 196322.

**Options**

| option | what happens | GPU-h |
|---|---|---|
| A. close as "not passed, trade-off" | verdict: long-input bar met at both seeds, documents guard fails at seed 42; the two models stay on disk (`expQ/longread/T_docpages_v1_s4{2,3}/model`), listed in `docs/longread.md` as a long-document option (and on the HANDOFF.md board through a hand-off to the pisco chat, which owns that file); nothing switched on; retro and stand-down | 0 |
| B. close as a plain fail | same, but the models are not listed as an option | 0 |
| C. one fix round | one knob against the short-document cost, e.g. halve the long rows (1,500 instead of 3,000: the subset size is the one number the law lets change), 2 seeds + evals; needs the GPU budget and the 30-job cap raised in campaign.conf | ≈ 45 (27.6 left of 90) |

**Recommendation: A** (0 GPU-h). The result answers the owner's question (yes, the decoder can learn to read long
inputs, and how much it costs); a fix round has no evidence yet for which knob removes the cost, and the right
place for it is a new campaign once firstshot's new stage 2 exists.

## One more evaluation job: read the long-input finetune on mixed text-and-image documents?
In plain words: one evaluation job (about 8 GPU-hours) would show whether the long-input finetune also helps on documents that mix text and image pages, the one input type not read yet; it needs the campaign's 30-job cap raised to 31.

**Why.** Owner rule: every capability is read on text, image and mixed documents. Text and image pages are read;
mixed documents (`eval_data/longdoc_mixed_1500_{m10,m40}`, 1,407 questions each) were kept unread for a repeat
that is not needed (the gain cleared the noise band, so the arm is not "promising"). The law runs this row "from the
slack; if the slack is spent, one BLOCKED.md line instead": the GPU slack is there (27.6 GPU-h), the 30-job cap is
spent, and only you can raise `CAMP_MAX_CELLS` in campaign.conf.

**Cost, measured.** The same sets took 1:12 (10 pages) and 2:55 (40 pages) per compressed model in campaign longdoc
(jobs 192357 / 192325): 4.1 h per model, 2 models (finetune seed 42 and its control) = **≈ 8.2 GPU-h**, one job,
`--time` 12:21 (× 3 rule). Total campaign spend would be ≈ 70.6 of 90.

**Options:** (a) raise `CAMP_MAX_CELLS` to 31 and run it; (b) skip it and write the gap in the report.
**Recommendation: (a)**, 8.2 GPU-h: with option A above the two models stay listed as a long-document option, so
their behaviour on mixed documents is part of what that option means.
