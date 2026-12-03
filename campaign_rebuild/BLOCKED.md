# BLOCKED — campaign rebuild (written 2026-12-03 09:30 wake). Two questions. No job is running.

## 1. Arm P passed the answer test once: repeat it at a second finetune seed before calling it a result?
In plain words: if you say yes, the loop runs the second-seed version of the test arm P just passed (P's finetune and the control's finetune at seed 43, then 6 evals) to check the +3.3-point document gain is real; it costs about 24 GPU-hours and half a day, and fits in what is left of the 225 GPU-h budget.

**What.** Stage 2 = the pretraining on page images. Arm P = the same stage-2 recipe as the control (arm K) with the
trainable weights kept in fp32 instead of bf16 (same lr 3e-5). Gate 2 finetunes both the same way (28,000 rows, bf16,
seed 42) and scores answers with the Qwen3-8B judge. Judge accuracy, paired on the same 1,500 questions per set:

| set | n pairs | P finetune ↑ | control finetune ↑ | P − control (95% CI, McNemar p) | uncompressed decoder ↑ | bar |
|---|---|---|---|---|---|---|
| documents | 1,500 | .649 | .616 | **+3.3 pt [+1.2, +5.3]**, p .003 | .809 | ≥ +3, CI above 0 and above 0.6: **met** |
| photos | 1,500 | .684 | .662 | +2.2 pt [+0.5, +3.9], p .017 | .717 | no loss ≥ 3: held |
| text | 1,500 | .717 | .722 | −0.5 pt [−2.2, +1.1], p .59 | .807 | no loss ≥ 3: held |

Compression: 8 tokens per slot, ≈ 108 slots per document page. Every document source moved up (infovqa +3.2, mpdocvqa
+4.2, slidevqa +2.4).

**Why ask.** The gain clears the +3-pt bar by 0.3 pt, at one finetune seed. The law's rule 4: "a conclusion needs its
gate AND the repeat". The law defines that repeat as the seed-43 finetune pair (≈ 24 GPU-h) and makes it your call. The
law also says a passing arm goes to the pisco chats as an "adopt this stage-2 recipe" hand-off; the loop holds that
hand-off until you answer, so nothing is adopted on one seed.

**Options.**
| option | what runs | GPU-h | what you learn |
|---|---|---|---|
| A (recommended) | `ft.sbatch P 43` and `ft.sbatch K 43` side by side (28,000 rows each, ≈ 11 h), then documents / photos / text evals of both; read P-ft s43 − K-ft s43 at the same bar, once | ≈ 24 (2 × 11 + 6 × 0.4) | whether fp32 stage 2 gives better answers at a second seed; then the hand-off |
| B | `ft.sbatch P 43` only, against the recorded seed-43 finetune R s43 (its evals exist) | ≈ 12 | a cheaper check, but R s43 comes from a different stage-2 run (older code, seed 42), so the comparison carries that drift (0.6 pt on documents at seed 42) |
| C | no repeat; close now; hand off P to the pisco chats as "passed at one seed" | 0 | nothing more |

**Recommendation: A**, ≈ 24 GPU-h. Budget: 199.4 GPU-h spent, of which ≈ 12.5 is P's gate 2 you released outside the
225, so ≈ 38 GPU-h are left inside the 225; 44 of 60 cells used, A adds 8. If A holds, the loop sends the adopt
hand-off and asks the end-of-campaign question; if it fails, P is reported as "consistent with a gain, not repeated".

## 2. End-of-campaign rulings on the two closed arms that the repeat does not touch (S and L)
In plain words: if you say yes, the loop keeps arms S (more page transcription in stage 2) and L (finetune without the judged-wrong labels) closed as they are, with no new runs; it costs 0 GPU-hours and saves a question at the end.

**What.** Two judgment calls the law leaves to you at the end (checkpoint 4):
- **S's stage-2 health.** The law's health band: final loss within 10 % of R2's .90. S ended at .795 (mean of the last
  10 logs), −11.7 % of .90, so outside the band on the LOW side; the law's letter says "closed health + one relaunch".
  The loop did not relaunch: S trains 2.25× more page transcription, a task with a lower loss, and a relaunch of the
  same seed-43 recipe cannot change that. S failed gate 1 anyway (held-out dense pages +2.3 pt [−2.5, +6.9]; eval pages
  +1.6, inside the 1.9-pt seed floor).
- **L's label.** L − R documents: +0.9 pt [−1.2, +2.9] p .45 (seed 42), +2.4 pt [+0.3, +4.5] p .029 (seed 43), bar +3 at
  both. "PROMISING" needs p < .05, positive everywhere; seed 42 misses it. Its repeat would be a seed-43 pair, which
  was already read. So: closed, no pass, no repeat.

**Options.**
| option | what | GPU-h |
|---|---|---|
| A (recommended) | accept both: S closed at gate 1 with its low loss explained by its task mix, no relaunch; L closed, no pass, no repeat | 0 |
| B | relaunch S's stage 2 once (the law's letter) and re-read gate 1 for S | ≈ 36 (stage 2 29 h + gate-1 reads ≈ 7) |

**Recommendation: A**, 0 GPU-h.
