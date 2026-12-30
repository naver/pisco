# BLOCKED — campaign bidi — 2026-12-30 04:35

## Which reading of the old model does the new model get compared against?

In plain words: two runs of the **same** trained model over the same 1,500 questions disagreed on about 1 answer
in 5 and scored half a point apart, so comparing the new model's fresh numbers against the old model's recorded
numbers would mix that difference into the result — say yes and we compare it instead against a reading of the old
model made with the same script, which is **already on disk and costs 0 extra GPU-hours**, and the campaign answers
its question on schedule; say no and the only other option the law names (training a second model as a twin) costs
about **24 GPU-hours**, which does not fit the 30 this campaign has.

### What was measured

The law's last check before any training is read (gate 0(e)) asks: does this campaign's own reading script give
the same verdicts as the recorded reading, on the same model? Bar: **0 of 1,500 verdicts differ**, on each of the
two sets that decide. Job 208765, COMPLETED, 2 h 13 min on one A100 = **2.22 GPU-hours**, healthy on every line
(both parts returned 0, 1,500 of 1,500 rows judged in each, 0 unreadable judge answers, 0 answers at the length
cap, mean answer 181 and 170 characters).

| Set (text, 1,500 questions each) | Verdicts differing (bar 0) | Answer texts differing | Judge accuracy ↑ (%, full system), new read | same, recorded read | Difference (pt) | 95% CI | McNemar p |
|---|---|---|---|---|---|---|---|
| Out-of-domain text, read in 256-token chunks | **30 of 1,500** (2.0%) | 289 of 1,500 (19%) | 72.27 | 71.73 | **+0.53** | [−0.20, +1.27] | 0.200 |
| Multi-hop text, 10 paragraphs | **19 of 1,500** (1.3%) | 202 of 1,500 (13%) | 71.73 | 71.27 | **+0.47** | [−0.07, +1.07] | 0.167 |

Neither difference is significant on its own. But both point the same way, and the point estimates are **a third of
the +1.5 pt bar** this campaign must clear. That is the problem: it is a term the campaign cannot separate from the
effect it is trying to measure.

### Why it happens — and what it is not

Four candidate causes were checked; three are excluded by measurement, at 0 GPU-hours:

- **Not the judge.** Of the 1,211 questions where both runs produced the *identical* answer text, 0 verdicts
  differ on out-of-domain text (1 of 1,298 on multi-hop text). The judge is deterministic.
- **Not the inputs.** Slots used per question and decoder prompt length are identical on **1,500 of 1,500** rows
  in both sets. Both runs fed the decoder the same prompt, of the same length, from the same number of slots.
- **Not this campaign's code.** With the flag off, the new class hands the call straight to today's model
  (`scripts/bidi/bidi_pisco.py:94-95`) and the wrapped layers pass their arguments through unchanged
  (`:55-59`). Gate 0(b)(i) measured exactly this: largest difference of any slot, new code against today's model,
  **0** in fp32 *and* in bf16, over 1,749 slots (job 208673/208703).
- **What is left: the GPU the job landed on.** The recorded reading ran on homer-010, this one on homer-012.
  The answers agree for the first ~100 characters and then split — the signature of a borderline next-word choice
  under tiny rounding differences, not of a different prompt or a different model.

**The project's belief that a re-read changes nothing was never tested across machines.** `docs/lost_questions.md`
(section 3) records "the same model read again by another job changes 0 verdicts, answer texts identical too" from
three jobs — 195853, 196288 and 196714. All three ran on **homer-010**, the same node as the read they were compared
against. So that evidence says reads are reproducible *on one machine*; it says nothing about two machines, which is
what every campaign actually does when it pairs a fresh read against a recorded one.

This is not proven to be the node: proving it would mean re-reading the old model with this campaign's script
**pinned to homer-010** (2.2 GPU-hours). It is the only candidate left standing after the other three were excluded.

### Options

| # | What we compare the new model against | Extra GPU-h | What it buys | What it costs us |
|---|---|---|---|---|
| **1 (recommended)** | The reading of the old model **made by this campaign's own script** (job 208765, on disk), with the new model's reading **pinned to the same machine** (homer-012) | **0** for seed 42; **+2.2** for seed 43's own control reading if that seed runs | Script, settings and machine all held constant; the only difference left between the two models is the attention mask — which is the campaign's question | Nothing is lost: the recorded numbers are still reported beside it, with this offset stated |
| 2 | Same as 1, after first proving the cause by re-reading the old model pinned to homer-010 | +2.2 | Turns "the machine is the only candidate left" into a measured fact, and tells the whole project how much noise a read carries between machines | 2.2 GPU-h that buy no answer to this campaign's own question |
| 3 | A causal twin: train a second model, same recipe, causal mask, read through the same script (the option this law names on a gate 0(e) failure) | ≈ **24** (two seeds) | Removes every script and machine question by construction | Does not fit: 14.3 of the 30 GPU-h are already spent or committed. The owner declined a new causal control on 2026-12-30 ("no new causal control is trained") |
| 4 | Stop the campaign | 0 | — | The question stays unanswered after 10.8 GPU-h spent or committed |

### Recommendation — option 1, 0 GPU-hours now

Pair arm B against **`expQ/bidi/ref_S2_s42/eval/`** (job 208765) instead of the recorded files, and pin arm B's
read to **homer-012** with `--nodelist`. Both readings then use the same script, the same settings and the same
machine, and the one thing that differs between them is the mask — which is what the campaign set out to measure.
The recorded reading stays in the report beside it, with the +0.53 / +0.47 pt offset named, so nothing is hidden.

This changes no judge, no guard and no rule of this law; it does not change what is being tested; and it can be
undone by re-pairing against the recorded files. If homer-012 is still busy 6 hours after arm B's read is ready,
the fallback is to drop the pin and re-read the control on whatever machine the read used (+2.2 GPU-h, inside the
reserve).

**Budget if this is accepted:** 2.2 spent (this check) + 8.6 (arm B seed 42, running) + 0.1 (its saved-model check)
+ 3.4 (its read) = **14.3 of 30**. If seed 42 is positive and seed 43 runs: + 8.6 + 0.1 + 3.4 + 2.2 (seed 43's own
control reading) = **28.6 of 30**, reserve 1.4. If that reserve is too thin when seed 43 is launched, the lever is
to drop the third read part (one-chunk out-of-domain text), which the law reports but does not decide on: that
saves 2.4 GPU-h and brings the total to 26.2.

**Nothing else is blocked.** Arm B seed 42 keeps training (300 of 781 steps at 04:15, 0.38 of its single epoch,
39.5 s/step, 0 NaN, 0 out-of-memory, 0 traceback), and its health list and 0.1 GPU-h saved-model check run when it
ends, with or without an answer here. Only the *pairing* of its read waits.

---

### Update 2026-12-30 13:25 — the question is UNCHANGED; two new facts, both free

**1. The new model's reading is finished and healthy** (job 208940, COMPLETED, 3 h 10 min on one A100 =
3.16 GPU-hours). All three parts returned 0, 1,500 of 1,500 questions judged in each, 0 unreadable judge
answers, 0 answers at the length cap (longest 740 characters), and the nine code fingerprints are identical to
the old model's reading this question is about. The model was read with its own attention mask, which is the
line that prevents reading a bidirectionally trained model as a causal one. **Its scores have not been compared
with anything and will not be until this question is answered.** Evidence:
`expQ/bidi/health/armB_s42_read_208940.txt`.

**2. Pinning the machine worked, but not the way it was written — and it still holds.** The new model's
reading was pinned to the same *node* as the old model's reading (homer-012), but SLURM gave it a **different
physical graphics card** on that node (`GPU-cf109b63…` against `GPU-beb42a26…`). That could have undone the
whole point of the pin, so it was tested on files already on disk, at **0 GPU-hours**: the same older model,
the same 1,500 page questions, the same node (homer-010), **two different cards** (jobs 196288 and 196714) →
**0 of 1,500 answers differ and 0 of 1,500 verdicts differ**, judge accuracy 65.00 against 65.00. **So the card
does not matter; the node does.** The pin held the thing that moves answers.

What this changes for the choice below: **nothing is removed and nothing is added to the options** — option 1
is simply not wrong for the reason it could have been wrong. It is still your call, because it swaps the
control this law froze.

What it also corrects, for the record: the project's "a re-read changes 0 verdicts" evidence
(`docs/lost_questions.md` section 3) **was** a test across two cards on one machine, and it passed. It was
never a test across two machines. That half of the earlier note stands.

**Still waiting on your one word.** Nothing else in this campaign can move: the next step either way is the
comparison this question is about, and whether the second seed (12.2 GPU-hours) is trained at all depends on
which reading is the control.
