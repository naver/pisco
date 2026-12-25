# BLOCKED — campaign textonly   (one `## ` section per question; the owner answers with `expmon answer` or a REQUEST)

## Should the +2-point pass bar be read on the two seeds POOLED (3,000 questions) instead of on each seed separately?

**In plain words:** today a training step only counts as "worth its cost" if it wins by 2 points or more
*twice*, once at each of two training seeds — and a change that truly wins exactly 2 points clears that double
hurdle only about one time in four, so the campaign would throw away a real improvement three times out of four;
pooling the two seeds into one 3,000-question test, at the same 2-point level, makes a true 2-point change pass
about half the time and a true 3-point change nine times in ten, costs **0 GPU-hours** (it re-reads files already
on disk) and can be undone at any time.

This is the answer to the owner's REQUEST of 2026-12-26 03:09 ("check your pass bars against the literature";
owner's words 2026-12-25: "the bar threshold is often too high"). **The level is not the problem here — the
shape of the bar is.** Every number below is measured in this project's own files or printed in the PISCO paper.

### What the bar says today
`CAMPAIGN.md:49-53` (gate 1) and `CAMPAIGN.md:55` (gate 2), both still unjudged:
- **a stage / a larger finetune earns its cost** = at least **+2 pt with its 95% CI above 0**, on MRQA or
  HotpotQA, **at BOTH seeds**;
- **nothing registered** = both differences inside **±2 pt at both seeds**;
- **it hurts** = at most **−2 pt with the CI wholly below 0, at both seeds**.
Gate 0 is judged and passed; gate 3 is a choice of the best cell, not a threshold. So this question covers every
bar of this law that is still open.

### 1. What published work gains for this kind of change, on this kind of benchmark
From the paper this campaign replicates — **PISCO, Louis, Déjean & Clinchant, Findings of ACL 2025
(arXiv 2501.16075)**, read this wake from the arXiv HTML of v1:
| what changed (PISCO paper) | where | size of the gain / loss (accuracy points) |
|---|---|---|
| compressed model vs **no compression** (5 documents, 5 QA sets) | **Table 2** | **0 to −3 pt** (Mistral .71→.68, Llama .69→.69, Solar .73→.74) |
| **method** change at the same x16 rate: COCOM → PISCO | **Table 2** | **+7 pt** average (.61 → .68; the paper's text says "+8%") |
| vs xRAG at x128 | **Table 2** | **+24 pt** (.40 → .64) |
| compression rate x16 → x128 | Table 2 / Figure 1 | **−4 pt** (.68 → .64) |
| **adding a pretraining stage** before the question finetune | **Section 4.3** | "Pretraining has little benefits … benefits final performances for low fine-tuning sample size, but it is not useful at 450k samples" — **no number is printed; Figures 4-5 carry it** |
| removing sequence-level distillation | Section 4.3 / Figure 7 | "much lower results" — no number printed |
The paper's own fine-tune is **453k questions, lr 1e-4, batch 128, 1 epoch** (Section 4.1) — the recipe this
campaign pins. It reports **single numbers with no seeds, no confidence intervals and no noise statement**, so
it fixes the *size* of a worthwhile change, never the bar.

### 2. What a sound change gained in this project's own campaigns (paired, judged, same instrument)
| campaign | change | measured gain (paired, judged) | read under THIS law's bar (+2 pt at both seeds) |
|---|---|---|---|
| slotcheck | the page's own words as extra slots | **+5.0 pt** [+2.5, +7.6], 1,000 paired Q (`docs/slot_checks.md:13`) | passes |
| rebuild | fp32 stage-2 weights | **+3.3 pt** [+1.2, +5.3] / **+2.1 pt** [+0.1, +4.2], 1,500 paired Q per seed (`docs/stage2_rebuild.md:12,97`) | passes (it FAILED its own +3-pt bar at seed 43 and was closed "not confirmed") |
| qv | questions + value targets in stage 2 | **+2.6 pt** [+0.6, +4.6] / **+0.7 pt** [−1.3, +2.6] (`docs/qv_results.md:142,144`) | fails (clears +2 pt at one seed only) |
| firstshot | a whole new 160k-row stage 2 | **−0.9 / 0.0 pt** (`docs/firstshot_results.md:28,139`) | fails |
| **this campaign, gate 1** | any pretraining vs none | **+33.5 / +41.5 pt** at seed 42 | passes 16× over |
| **this campaign, gate 1** | page pretraining vs text pretraining | **+0.4 / +0.5 pt** at seed 42 | fails 4× under |
A sound change in this project lands at **+2 to +5 pt**. The bar's *level* (+2 pt) therefore sits exactly at the
bottom of that range: **it is not above what a sound change gains**, and lowering the level alone would start
admitting differences the instrument cannot separate from noise.

### 3. The noise at this campaign's n, measured in its own files
- A difference between two close rungs, **n 1,500 paired, one seed**: bootstrap **SE 0.9 pt** on both deciding
  reads, i.e. a **95% half-width of ±1.7 to ±1.8 pt** (`expQ/textonly/gate1/gate1_s42_S2_pairings.txt`, the ALL
  rows: +0.4 [−1.3, +2.1] and +0.5 [−1.3, +2.2]).
- **Two seeds of the same recipe** differ by **0.4 to 1.0 pt** on MRQA and **0.1 to 0.7 pt** on HotpotQA
  (`docs/firstshot_results.md:142-143,148-149,228-231`). On documents the sibling campaign textarm measured a
  far worse seed spread, **+3.0 pt [+0.2, +5.8] between two runs of the IDENTICAL finetune** (job 206329).
- A re-read of the same model changes **0 of 1,500 verdicts** (`docs/lost_questions.md` section 3).
- Pooling the two seeds (**n 3,000 paired**) halves the variance: half-width **±1.25 pt**.

### 4. Why the shape, not the level, is what fails
With SE 0.9 pt per seed, "CI above 0" is already met at +1.76 pt, so the binding term is the **+2 pt point
estimate** — and a point-estimate bar demanded at **both** seeds passes a true effect equal to the bar only
**25%** of the time (0.5 × 0.5). Normal-approximation pass rates at SE 0.9 (per seed) / 0.64 (pooled):
| true effect | today: ≥ +2 pt at BOTH seeds | pooled: ≥ +2 pt on 3,000 Q, both seeds positive |
|---|---|---|
| +2 pt | **25 %** | **~50 %** |
| +3 pt | 75 % | **94 %** |
| +4 pt | 97 % | >99 % |
| 0 pt (false positive) | ~0.02 % | **~0.1 %** |
So pooling roughly doubles the chance of seeing a real +2 pt step and nearly removes the 3-in-4 loss at +3 pt,
while the false-positive rate stays about one in a thousand. The same arithmetic was measured independently by
the sibling campaign textarm (job 206329: "a bar 'point estimate clears +X at BOTH seeds' passes a true +X only
~25 % of the time at ANY n; pooling the two seeds fixes it, a bigger test does not") and stated in
`docs/eval_power_proposal.md` for the document sets. **The owner already adopted the pooled form elsewhere**:
"pooled difference of two seeds at least +2 pt, both seeds positive" is the pass bar of campaigns `passes`,
`textslots` and the 5,000-question document test (owner 2026-12-24, `docs/big_document_test.md`).

### 5. What this changes for the gates already measured — nothing
Gate 1's two deciding differences are 16× above the bar (+33.5 / +41.5 pt) and 4× below it (+0.4 / +0.5 pt):
**both read the same way under either form**, so this question does not hold up gate 1. It matters for **gate 2**
(28k vs 100k vs 500k rows, lr 1e-4 vs 2e-5), whose cells are only now starting — Z28 seed 42 was launched this
wake — and whose differences are the ones the literature says are small.

### Options
1. **Keep +2 pt, read it pooled** over the two seeds (n 3,000 paired per set): pass = pooled difference
   **≥ +2 pt with the pooled 95% CI above 0 AND both seed point estimates positive**; "nothing registered" =
   pooled |difference| < 2 pt with the pooled CI containing 0; "hurts" = pooled ≤ −2 pt with the pooled CI below
   0. **0 GPU-h** — every read this needs is already budgeted, the pairing is a CPU re-run of files on disk.
2. **Pooled and more sensitive: +1.5 pt** (just above the pooled half-width ±1.25 pt and the campaign's noise
   band 1.2 pt). A true +2 pt change then passes 78 % of the time, a true +1.5 pt 50 %; the false-positive rate
   per set rises to ~0.9 %. **0 GPU-h.**
3. **Change nothing** — gate 2 then needs a true step of about +3 pt to be seen 3 times in 4, which is above
   what the PISCO paper reports for training-recipe changes (Section 4.3: "little benefit") and above all but
   one of this project's own measured wins.

### Recommendation — option 1, 0 GPU-hours
Keep the level the literature and this project's own history support (**+2 pt**) and fix the shape that loses
real results (**pool the two seeds, require both positive**). It is the owner's own bar for the three sibling
campaigns, so one house rule covers every campaign; it weakens no judge, no guard and no hard rule; it changes
no read, no launch and no budget line; and it can be undone by restoring two lines of `CAMPAIGN.md`. Until the
answer arrives the law stands as written, every cell keeps running, and both readings are reported side by side
for any gate that closes meanwhile.
