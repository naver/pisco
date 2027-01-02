# RETRO — campaign passes (pisco) — closed 2027-01-02

**Question asked.** Page pretraining (stage 2) shows each of its 160,000 rows once. Does running it 2 and 4 times
make the slots hold more of a page, and does that reach the answers after the question finetune?

**Answer.** Yes on both counts, and the curve flattens. Judge accuracy on the 5,000 document questions, pooled
over two finetune seeds, same compression (107.10 slots per page, 8 tokens per slot): one pass 66.66% → two
68.74% (+2.08 pt) → four 69.55% (+2.89 pt). No other test set loses at either seed for either arm. The third and
fourth pass add +0.81 pt (p 0.028, both seeds positive), inside the 1.2-pt noise band. The gap to the uncompressed
decoder goes 15.0 → 13.0 → 12.1 pt, far from the owner's 2-pt "good enough" band.

**Cost.** 200.6 GPU-h of 210, 28 runs, 34 wakes, 2026-12-26 → 2027-01-02 (7 days). The two stage-2 trainings are
127.9 h = 64% of it.

## Lessons

1. **Write the bar for the comparison you will actually want to read.** The law wrote the pass bar for "arm minus
   the one-pass control" and then, at the mid-campaign tightening, added "arm minus arm A" as the interesting
   question *without a bar*. Two wakes in a row reported +0.81 pt as "under the bar", which it was not — the
   verifier caught it. When a clarification introduces a second pairing, give it its own bar in the same edit, or
   say in writing that it has none.
2. **A continuation is a second variable.** Arm B was run as `cont 2` from arm A's model to save 64 GPU-h, which
   restarts the linear learning-rate schedule. That is a real confound and every write-up had to carry it. It was
   the owner's costed choice (160 GPU-h for the clean ladder, refused), which is the right way to take it — but
   the cheaper option must be labelled as a second variable at the checkpoint, not afterwards.
3. **A pre-finetune gain is still not a prediction, but it is no longer worthless.** This campaign's law called a
   pre-finetune gain a reason to continue and never a result, because `firstshot` led by +2.3 pt before its
   finetune and ended at −0.9 / 0.0 after it. Here a pre-finetune gain survived for the first time (+4.5 pt page
   words, +2.9 pt no-finetune answers → +2.08 pt after). But arm B shows the other half: +2.8 pt more page words
   rebuilt with +0.0 pt of no-finetune answers and +0.81 pt after. **Rebuilding more of a page is not the same as
   answering more about it** — keep the two readings side by side and never test one against the other.
4. **Guards at two seeds, read per seed, with both conditions — and the pooled reading beside them.** Twelve
   whole-set readings, one small negative, no guard fired. Printing the sub-sources too (VizWiz −3.8, ChartQA
   −7.9 on n 63) with the count of readings that makes one or two expected by chance is cheap honesty that costs
   nothing and pre-empts the reader's question.
5. **The missing replicate should be priced at the start, not at the end.** Every arm here rests on ONE stage-2
   run; only the finetune is replicated. That caveat rode in every report and is now the first line of the owner's
   adoption question. A campaign that will produce a candidate recipe should state at arming what its repeat costs
   and who funds it.
6. **Pairing protection worked and cost nothing.** Six eval-code md5s compared at every read, `FACTORS` compared
   line for line, a null self-pair on every pairing (+0.000 every time), and the control's stored 1,500-question
   file recovered with 0 verdicts differing. Not one control re-read was owed in 28 runs.
7. **expmon friction that recurred:** pooling two seeds for the owner's bar still has no tool — the judged JSONs
   have to be concatenated by hand with suffixed question ids, once for the deciding set and once per guard set
   (12 files this campaign). Filed as a +1 on the open gripe.
