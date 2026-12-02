# BLOCKED — campaign rebuild (written 2026-12-02 15:00 wake; seed floor on eval pages filled 16:00). One question. No job is running.

## 1. Arm P (fp32 trainable weights in stage 2): run its finetune and the QA test?
In plain words: if you say yes, the loop finetunes the one stage-2 variant whose image slots now keep clearly more of a page's words and tests whether that gives better answers on documents; it costs about 12.7 GPU-hours and one day.

**What.** Stage 2 = the pretraining on page images. Arm P trained the same recipe as the control (arm K) with the
trainable weights kept in fp32 instead of bf16 (same learning rate 3e-5). Gate 1 measures page word recall: the share of
a page's words the model can write back from the page's slots alone (8 visual tokens per slot, ≈ 120 slots per page).
P − K, paired per page:

| page set | n pages | P recall ↑ | K recall ↑ | P − K (95% CI) | seed floor | bar met? |
|---|---|---|---|---|---|---|
| held-out dense pages (untrained) | 100 | .777 | .691 | **+8.6 pt [+4.9, +12.7]** | 0.1 pt | yes |
| second dense set (untrained) | 100 | .791 | .732 | +5.9 pt [+2.9, +8.8] | 1.7 pt | yes |
| gold pages of the evaluation questions | 360 | .697 | .683 | +1.5 pt [−1.0, +3.9] | 1.9 pt | no (inside the floor) |

The law's bar is +3 pt with the CI above 0 on the held-out dense pages AND on the evaluation pages. P meets it on one of
the two, and the law says: "One of two → reported, ONE owner question". P's finetune is also priced outside the
225 GPU-h by the law (owner checkpoint 1). The other two stage-2 changes (more transcription, random-window targets)
failed gate 1, and the cleaned finetune labels (arm L) failed gate 2 (+0.9 / +2.4 pt, bar +3).

**Why it matters.** P is the first stage-2 change in this project to lift recall on untrained pages beyond the seed
noise, and it lifts every fifth of the page about equally (+6 to +8 pt). On the evaluation pages the lift is small:
mpdocvqa +3.8 pt (86 pages up, 25 down), infovqa +1.0, slidevqa −0.4. Only gate 2 (answers judged on 1,500 questions
per set) tells whether the lift reaches answers. P is read in bf16 like K, so the gain is not a reading-precision effect.

**Options.**
| option | what runs | GPU-h | what you learn |
|---|---|---|---|
| A (recommended) | P's finetune, seed 42 (`ft.sbatch P 42`: 20-step test, then the full 28,000-row finetune in bf16 like the control finetune) + its 3 evals (documents, photos, text), gate 2 vs the control finetune at the law's bar | ≈ 12.7 (test 0.6 + finetune 11 + evals 1.1) | whether fp32 stage-2 training gives better document answers |
| B | close P now ("fp32 lifts dense-page recall, not eval-page recall"); the campaign ends with no stage-2 recipe to adopt | 0 | nothing more |

**Recommendation: A**, ≈ 12.7 GPU-h. It fits under the 225 GPU-h cap in practice (186 spent; arm S's finetune, which
the budget held, is no longer needed). If P's finetune is PROMISING but under the bar, the law allows one seed-43 repeat
(≈ 24 GPU-h) as a separate question; nothing is switched on by the loop either way.
