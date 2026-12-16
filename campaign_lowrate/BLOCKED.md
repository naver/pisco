# BLOCKED — campaign lowrate — 2026-12-16 12:30

## Which side measurements should the last ≈ 16 GPU-hours buy, now that the rate question is answered?

**In plain words:** reading today's models with more `<MEM>` slots, without training anything, helps on short
documents and clearly hurts on long ones — the question you asked is answered, at both seeds and both rates.
Seven extra measurements were prepared on your "prepare all"; they were priced at ≈ 20 GPU-hours and only
≈ 16 are left under this campaign's 52-hour ceiling, so they cannot all run. If you say nothing, the campaign
runs the single cheapest one (≈ 2.5 GPU-hours) and stops; saying "run T too" costs ≈ 6 more and tests whether
picking the right pages beats reading all of them.

**What is settled** (judge accuracy, Qwen3-8B rubric, answers capped at 512 tokens; every Δ is the SAME model
and the SAME questions read at the lower rate minus its own trained rate of 8 tokens per slot; paired per
question, 95 % bootstrap interval + exact McNemar):

| document length | tokens per slot | slots per question | judge accuracy ↑ (seed 42 / seed 43) | Δ vs trained rate (pt, 95 % CI) seed 42 | seed 43 | n pairs |
|---|---|---|---|---|---|---|
| 4-page house documents | 4 | 858 | .687 / .682 | **+3.7 [+1.7, +5.5]** | **+3.6 [+1.9, +5.5]** | 1 500 |
| 4-page house documents | 2 | 1 716 | .683 / .703 | **+3.3 [+1.4, +5.3]** | **+5.7 [+3.7, +7.8]** | 1 500 |
| 10-page documents | 4 | 2 396 | .539 / .545 | **+3.4 [+1.5, +5.5]** | +2.2 [+0.3, +4.1] | 1 407 |
| 10-page documents | 2 | 4 787 | .499 / .524 | −0.6 [−2.6, +1.4] | +0.1 [−2.1, +2.1] | 1 407 |
| 40-page documents | 4 | 9 583 | .370 / .397 | **−5.0 [−7.1, −2.9]** | **−4.7 [−6.8, −2.6]** | 1 407 |
| 40-page documents | 2 | 19 148 | .309 / .323 | **−11.1 [−13.3, −8.9]** | **−12.1 [−14.3, −9.8]** | 1 407 |

At 40 pages the ladder runs one way: the more slots are added, the worse the answers. The one length test the
law allows (the same 1 407 questions read at 10 and at 40 pages) is negative in all four readings: −8.4 / −6.9
points at twice the slots, −10.5 / −12.2 at four times, every known-positive control recovered. So of your
three pre-registered readings it is the **second** that the evidence supports: *a gain at 10 pages but a loss
at 40 → the decoder must first be trained to read many slots.* No read comes near your "good enough" bar
(within 2 points of the uncompressed decoder): the best is 12.7 points below it.

**Why this needs you.** Spending past the 25 GPU-hours you released is your call, and the ceiling is now tight.
Measured over every attempt (`sacct --duplicates`), the campaign has consumed **35.7 GPU-hours** against a 22.6
projection for the same cells — best-effort preemption restarts a 40-page set from zero, and one cell alone
took 12.1 hours across six attempts for work priced at 3.9. **≈ 16 GPU-hours remain** of the 52.

**Options** (nothing here trains anything; all are measurements, all undoable)

| option | what it buys | cost |
|---|---|---|
| **A — one cell: do the extra slots hold more of the page?** (arm M) | page-transcription recall at 8 / 4 / 2 tokens per slot on the same 360 gold pages. Recall flat = more slots is not the lever at all, trained or not. Recall up while answers stay flat = the slots do hold more and the decoder cannot read them, which is the case for training. Its known-positive is built in: the trained-rate row must reproduce the recorded recall within ±1 point | ≈ 2.5 GPU-h |
| **B — A plus retrieval** (arm T) | rank each question's own pages with ColQwen2, keep the top 4 / top 8 as slots, read those. Tests the other route to long documents: pick the right pages instead of compressing all of them (≈ 10× fewer slots). Both seeds, 40 pages | ≈ 8.5 GPU-h total |
| **C — A plus the equal-token raw baseline** (arm E) | the uncompressed decoder on pages shrunk to the same token count as the slots. Tells whether compression at a given rate is worth anything over simply shrinking the page | ≈ 8.5 GPU-h total |
| **D — stop here** | the rate question is answered; spend the remaining hours elsewhere | 0 |

The missing control reads (arm C: 20 pages, long text, mixed, whole MP-DocVQA documents, ≈ 8 h) and the three
small arms (20 pages at rate 4, position step 4, text at rate 4, ≈ 5 h) do not fit beside any of the above and
are not offered; they can be a separate campaign.

**Recommendation: option A — the single arm-M cell, ≈ 2.5 GPU-hours.** It is the only remaining measurement
that changes how the rate result should be read, it weakens no judge, guard or rule, it is one cell that can
simply be dropped, and it costs under the 5 GPU-hours the standing rule auto-accepts. One caveat to record with
it in advance: campaign firstshot settled this morning (jobs 199747 / 199748) that page-rebuilding recall and
answer accuracy come apart — a recall gain is NOT an expected answer gain — so arm M's "recall up" branch will
be reported as "the slots hold more", never as "training will therefore pay".

**Separate from this spend question, for your decision, not blocking:** is a chain **trained** at 4 tokens per
slot (≈ 60 GPU-hours, a new chain from stage 1) worth a round? The tables above are the evidence; this campaign
trains nothing and will not open it as an arm.
