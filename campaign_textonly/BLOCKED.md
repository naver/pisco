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

---

## Owner checkpoint: should the 500,000-row finetune run, and in which form? (about 85 GPU-h for two seeds, ~9 h past the budget)

**In plain words:** the campaign has answered every question it can answer from models already on disk, and the
last rung — the question finetune at the paper's full size, 453,023 rows instead of 100,000 — is the one the law
put behind your decision because it costs about **85 GPU-hours at two seeds, roughly 9 hours more than the
185-GPU-hour budget has left**. Saying no costs nothing and closes the campaign today with a reference model
written and four of five questions answered; saying yes buys the one reading that would test the PISCO paper's
own claim that pretraining stops mattering at 450,000 training questions. **My recommendation is the middle
option: run it at ONE seed first (about 43 GPU-hours, inside the remaining budget), and fund the second seed only
if the first lands close.**

### What is already answered (no GPU-hour left to spend on these)

**Gate 1 — which training stages earn their cost. CLOSED at both seeds.** n 1,500 questions paired per set per
seed, Qwen3-8B rubric judge, answer cap 512 tokens.

| difference | out-of-domain text (MRQA, 256-token chunks) ↑ pt | multi-hop text (HotpotQA, 10 paragraphs) ↑ pt | verdict at the law's bar |
|---|---|---|---|
| **text pretraining vs none** (S1 − F), seed 42 | **+33.5** [+30.7, +36.4] | **+41.5** [+38.7, +44.4] | **earned**, 16× the bar |
| **text pretraining vs none** (S1 − F), seed 43 | **+31.7** [+28.9, +34.3] | **+40.7** [+37.7, +43.8] | **earned**, 16× the bar |
| page pretraining vs text pretraining (S2 − S1), seed 42 | +0.4 [−1.3, +2.1] | +0.5 [−1.3, +2.2] | no difference registered |
| page pretraining vs text pretraining (S2 − S1), seed 43 | +0.9 [−0.7, +2.7] | −1.0 [−2.7, +0.7] | no difference registered |

**Gate 2 — how large the finetune must be, and at which rate. Both trained comparisons read at both seeds.**

| difference | out-of-domain text ↑ pt | multi-hop text ↑ pt | verdict at the law's bar (≥ +2 pt, interval above 0, BOTH seeds) |
|---|---|---|---|
| 100,000 − 28,000 rows, seed 42 | +0.9 [−1.1, +2.9] | **+2.3** [+0.2, +4.4] | met on multi-hop at this seed only |
| 100,000 − 28,000 rows, seed 43 | +1.3 [−0.7, +3.3] | +1.7 [−0.3, +3.7] | not met → **100,000 not recommended over 28,000 under the law as written** |
| the same, **pooled over the two seeds** (3,000 questions) | +1.1 [−0.3, +2.5] | **+2.0** [+0.5, +3.4] p .011 | **met** → the answer flips with the shape of the bar (the question above) |
| lr 2e-5 − lr 1e-4, seed 42 | +0.5 [−1.4, +2.5] | −0.1 [−2.2, +1.9] | no difference registered |
| lr 2e-5 − lr 1e-4, seed 43 | −0.3 [−2.3, +1.6] | −1.0 [−3.1, +1.1] | no difference registered; the page chain's 2e-5 stands |
| the same, pooled over the two seeds | +0.1 [−1.3, +1.5] | −0.6 [−2.0, +0.9] | unchanged — this one does **not** flip with the bar's shape |

**Gate 3 — the reference — is written** (`docs/textonly_reference.md`): arm **S2**, page pretraining plus the
pinned 100,000-row finetune, `expQ/textonly/ft_S2_s4{2,3}/model`, out-of-domain **71.7 / 71.7 %** and multi-hop
**71.3 / 70.9 %**, **8.9 to 10.3 points behind the uncompressed decoder** on the same questions, at 8 tokens per
slot, 23.9 GPU-h for the pair. Its floor read (same questions, another question's documents) is running.

### What the 500,000-row rung would add, and what it would cost

Measured cost: **39.3 GPU-h of training** per seed (3,539 optimiser steps at the measured 40 s/step, effective
batch 128) plus **3.2 GPU-h** for its three-part read = **42.5 GPU-h per seed**, **85.1 GPU-h for two seeds**.
Budget left after this wake: **about 76 GPU-h of 185** (107.7 spent, 1.1 booked). So two seeds **overrun by about
9 GPU-h**; one seed fits with 33 h to spare.

| option | what it answers | cost (GPU-h) | what it cannot answer |
|---|---|---|---|
| **(i)** 500,000 rows from `expQ/firstshot/D/model` (the recommended stage set) | how large the finetune must be for the rung actually in use | 85 at two seeds, 43 at one | nothing about the paper's no-pretraining claim. On the measured size curve (3.6× the rows bought +1 to +2 pt) the next 4.5× is likely to land **at the bar's edge**, i.e. probably ambiguous for 85 GPU-h |
| **(ii)** 500,000 rows with NO pretraining (the paper's recipe at the paper's size) | whether the paper's claim holds here — PISCO, Findings of ACL 2025, Section 4.3: *"pretraining … is not useful at 450k samples"*. Our 100,000-row reading says the opposite by **31.7 to 41.5 points** | 85 at two seeds, **43 at one** | nothing about the size ladder for the stage set in use |
| **(iii)** decline, close the campaign today | — | **0** | the size question stays answered only between 28,000 and 100,000 rows, and the paper's 450k claim stays untested here |

The law's own rule (`CAMPAIGN.md:78`) selects **(ii)**: it says recommend (i) only if gate 1 put the
no-pretraining rung inside ±2 pt of the text-pretrained one, and it is 31.7 to 41.5 pt below it instead. The
evidence agrees with the rule for a second reason: (ii) is the test with the **large** expected effect — either
4.5× the rows close most of a 32-to-42-point hole or they do not, an unmissable difference — while (i) is
expected to land inside the noise, which is the worst value per GPU-hour of the three.

### Recommendation — option (ii) at ONE seed first: about 43 GPU-hours, inside the remaining budget

The committed launcher already supports it with no code change — `expmon launch --exp textonly -p gpu --requeue
--time 2-12:00:00 --env START_ARM=F scripts/textonly/ft_to.sbatch Z500 42` — which builds a new model from the
config (no pretraining, the gate-0-verified identity check), trains 453,023 rows = 3,539 steps = 1 epoch at
lr 1e-4 with `save_steps` 500 so a preemption loses at most 500 steps, and writes
`expQ/textonly/ft_Z500fromF_s42`; then its standard three-part read. **Total 42.5 GPU-h**, leaving about 33 h
of the 185 unspent, so **no budget decision is needed for this step**. Fund the second seed (another 42.5 GPU-h,
which does overrun the budget by about 9 h) **only if seed 42 lands within 10 points of the text-pretrained
rung** — i.e. only if the paper's claim is actually in play. If seed 42 stays 25 points or more behind, one seed
has already settled it at twenty times the noise and the campaign closes there.

Reply with one of: `Z500 (ii) one seed` · `Z500 (ii) both seeds` · `Z500 (i) one seed` · `Z500 (i) both seeds` ·
`no Z500, close the campaign`.
