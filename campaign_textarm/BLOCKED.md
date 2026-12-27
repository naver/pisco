# BLOCKED

## 1. Gate B's pass mark is inside the noise of its own 600-question test

**In plain words:** gate B asks whether 4,000 extra training rows about tables, web pages, app screens and diagrams
make the compressed model answer questions on such pages better. Its pass mark today is "+3 points at each of two
training seeds, each 95% interval above zero", read on a 600-question set. Measured this wake on that very set
(job 206329, 0 GPU-hours, files already on disk): the *same* recipe trained with two different seeds differs by
**+3.0 points [+0.2, +5.8]** — pure seed noise reproduces gate B's whole pass mark, interval above zero included,
at one seed. A change truly worth +3 points would pass the two-seed version about **one time in four**. If you say yes, the
same reads decide gate B under the pass mark **you adopted on 2026-12-24** for the 5,000-question document test —
"the two seeds pooled at least +2 points, both seeds positive" — which passes a true +3 about **three times in
four** and a true zero about **four times in a hundred**. It costs **0 extra GPU-hours**: the pooled number is
already a required column of this campaign's results table. Nothing else changes, and arm B keeps training while
you decide.

### What the owner asked (REQUEST 2026-12-26 03:09) and what the audit found

Three pass bars in this law are not yet judged. For each: what published work gains for this kind of change on this
kind of benchmark, what past pisco campaigns measured, the noise at our n, and whether the bar is above what a
sound change gains.

| bar, as written | n per seed | noise at that n (95% half-width of a difference) | what a sound change of this kind gains (published) | what pisco measured | is the bar above a sound gain? |
|---|---|---|---|---|---|
| **gate B** — +3 pt with the interval above 0, at **both** seeds, on the 600-question held-out page-type set | 600 | **±2.8 pt measured** for a model-vs-model read, and the **same recipe's two seeds differ by +3.0 pt [+0.2, +5.8]** on this set, 49 won / 31 lost, McNemar p .057 (job 206329, paired per question, 0 GPU-h); ±3.7 pt for the wider compressed-vs-uncompressed read on it (jobs 205960 / 205961 / 205962) | LayoutLLM 2404.05225 **+1.96 pt on DocVQA** for adding layout-aware SFT (its ablation table); DocR1 **+4.5 to +7.3** on MultiChartQA / TATDoc but with an RL reward *and* a format change (`docs/data_review.md:94`); DocSkill 2610.36759 removes whole agent skills for 4.5–11.2 pt, not comparable to adding rows; every one of them a **single run, no seed replicate, no paired interval** | best document gain ever measured here at two seeds: **+3.3 / +2.1 pt** (campaign rebuild, fp32 stage-2 weights); then **+2.6 / +0.7** (campaign qv), **+1.7 / +2.2** (this campaign's own text arm vs the default finetune), **−0.9 / 0.0** (campaign firstshot, a whole new 160k-row stage 2). **No training change in this project has ever cleared +3 pt at both seeds.** | **YES — the bar is above a sound gain.** The written +3.0 pt and the interval clause's +2.9 pt are the same number twice, at each of two seeds, and seed noise alone reaches it: a true +3 passes ≈ 25%, a true +4 ≈ 55%, a true +5 ≈ 80% |
| **gate A** — +2 pt with the interval above 0, at both seeds, on multi-hop text **or** out-of-domain text | 1,500 | **±2.0 pt** (multi-hop text), ±1.1 to ±1.7 pt (out-of-domain text); per-seed standard error 1.0 pt (`docs/eval_power_proposal.md` §1) | RAFT 2403.10131 gets **+9.7 pt on HotpotQA** (25.62 → 35.28) from a label-format change on an uncompressed reader; compression papers report 3–4 pt for a whole recipe knob (COCOM 2407.09252 pretraining 3 pt at 128×; xRAG 2405.13792 self-distillation 3.1 pt; DEX-Comp 2609.05152 +4.3 pt) | the first 4,000 text rows bought **+9.7 / +9.1 pt** on multi-hop text (campaign firstshot); tripling them to 12,000 gives **+3.3 pt** at seed 42, this campaign | **NO — sound.** The bar sits exactly at the interval half-width and well below what the change actually gains; seed 42 already cleared it. Do not touch it: seed 43 is in flight and its seed-42 number is already read |
| **gate C** — the rows carry the gain if arm R − default finetune ≥ +6 pt with the interval above 0 **and** text arm − arm R is inside ±2 pt (mirror case for the chunk limit) | 1,500 | ±2.0 pt | n/a — this is an attribution rule between two measured differences, not a pass mark for a change | seed 42 separated them cleanly: **+8.5 pt** vs **+1.1 pt** | **NO — sound.** +6 pt is three interval half-widths away from the ±2 pt alternative; the two readings cannot be confused. Seed 43 in flight |

Also checked, nothing to ask:
- The **cost guards** (documents, photographs, multi-hop text, out-of-domain text each ≥ −2 pt *or* its interval not
  wholly below 0) are guards, not pass marks; the law already records that a strict −2 pt on photographs could never
  be met (their finetune seed floor is 1.5 / 3.3 pt), which is exactly why the interval clause is there.
- **Gate 0's 70% label bar** is judged and passed (79.0% / 79.6% / 86.0%, jobs 204934 / 204960 / 204974).
- Arm B's **20-step start-up test** has pass conditions (config check, finite loss, no NaN, no OOM), not a score bar.
- The campaign's **headline target** (≥ +3 pt over the default finetune on documents at both seeds, `CAMPAIGN.md:13`)
  is your older standing document bar. In this campaign it decides nothing — documents are a cost guard for arm B
  and no gate reads them as a deciding set — so it is reported, not asked about. It moves with whatever you decide
  below if you want it to.

### Why gate B's bar is the one that matters

Arm B's finetunes cost ≈ 27 GPU-hours of the 120. The set they are judged on holds 600 questions, not 1,500,
because its pages must be held out of the training rows (150 per page type). At 600 questions the measured 95%
interval around a model-vs-model difference is ±2.8 pt, so "+3 pt with the interval above 0" is **two readings of
the same number**: the interval clause needs +2.9 pt and the written bar +3.0 pt, at each of two seeds. Your own
power analysis found the same shape at 1,500 questions: "+3 points at both seeds passes a true +3-point gain 25% of
the time and needs a true +5 to pass 95% of the time" (`docs/eval_power_proposal.md:9-10`, table at line 50).

Worth knowing, because it decides between the options below: a rule of the form "the point estimate clears +X at
both seeds" passes a change truly worth exactly +X about **one time in four at any test size** — each seed's
estimate lands above its own true value half the time, and the two seeds are nearly independent. A bigger test does
not fix that; only a bar below the true effect, or pooling the two seeds, does.

Headroom says the honest expectation is a few points, not five: on this set the compressed text arm reads 69.2% /
66.2% against the uncompressed decoder's 91.7%, so there are 22.5 points to win — but 4,000 rows are 11% of the
finetune, against the 60k–500k rows the published analogues add, and the one time this project added whole new page
types to a 160k-row stage 2 (campaign firstshot) documents moved **−0.9 / 0.0 pt**.

### Options

| option | pass mark for gate B | passes a true +3 | passes a true 0 (false alarm) | extra GPU-hours |
|---|---|---|---|---|
| (i) leave the law as written | +3 pt with the interval above 0 at both seeds, n 600 | ≈ 25% | ≈ 0% | 0 |
| **(ii) your 2026-12-24 pass mark, recommended** | **the two seeds pooled ≥ +2 pt, both seeds positive**, n 600 per seed (1,200 pooled pairs) | ≈ **75%** | ≈ 4% | **0** |
| (iii) pooled ≥ +3 pt, both seeds positive | stricter middle ground | ≈ 50% | ≈ 1% | 0 |
| (iv) keep (i) but double the test: read the second held-out block of 600 pages too | +3 pt both seeds, n 1,200 per seed | ≈ **27%** (a both-seeds point-estimate rule cannot do better at a true gain equal to its bar, whatever the n; it buys power only above +3: a true +4 goes 55% → 70%) | ≈ 0% | ≈ 1.5 (and it spends the repeat set the law reserves for confirming a win) |

All four keep everything else: the style check (the same pages with the collections' own questions must agree in
sign), the four-set cost guard, the known-positive precondition (already passed, +22.5 / +25.5 pt), and the rule
that a passing recipe reaches you as a candidate, never switched on by the campaign.

### Recommendation — option (ii), 0 GPU-hours

Replace gate B's "≥ +3 pt with the 95% interval above 0 at both seeds" with **"the two seeds' pooled paired
difference ≥ +2 pt, with both seeds positive"**, on the same 600-question generated-question set, everything else
unchanged. Source: your own decision of 2026-12-24 for the 5,000-question document test
(`docs/eval_power_proposal.md` §5 row A and §6 decision 3), applied to this campaign's smaller set. It costs
nothing because `CAMPAIGN.md:106` already requires the pooled two-seed difference as a reported column of the
results table — today it is printed and ignored.

Two things to know before you answer:
- On the 5,000-question test that pooled +2 pt is 4.6 standard errors; here it is 1.7 (pooled standard error
  1.2 pt, from the 1.5 pt measured per seed this wake), so the same words are a
  weaker test. What protects it is not the number but the three things stacked behind it: both seeds positive, the
  style check agreeing in sign, and the repeat on a second, page-disjoint block of 600 before anything is adopted.
- **No arm-B number exists yet.** Both arm-B jobs are still queued behind the seed-43 cells (jobs 206202, 206259,
  neither has run a step), so this is a bar proposed before any read, not after seeing one.

**Your decision:** (i), (ii), (iii) or (iv) for gate B — I recommend (ii). Nothing is waiting on you: arms R and W
keep training and their seed-43 reads will decide gates C and A under bars this audit found sound.

---

## 2. One passing finetune set is ready to adopt or decline — arm W (text rows 4,000 → 12,000)

**In plain words:** the campaign finished. One of its three changes earned a place in the next training runs and
needs your yes or no: giving the last training stage **three times as many plain-text question rows** (4,000 →
12,000, total 40,000 rows) makes the compressed model answer **multi-hop text questions +3.3 and +2.5 points
better** at two training seeds, and **out-of-domain text +1.1 and +2.1** — but it makes **documents about 1.5
points worse** when the two seeds are pooled — the only page source whose loss is bigger than its own noise is
infographics (−3.0 points); the other two are also slightly negative but inside their noise. If you say yes, the next
chains train from this row set instead of today's; if you say no, nothing changes. **It costs 0 GPU-hours either
way** — both models are already trained and read (`expQ/textarm/ft_W_s4{2,3}/model`), and the campaign is not
asking to run anything.

### The numbers, paired per question, Qwen3-8B rubric judge, n 1,500 per set per seed

| set | arm W vs today's text arm, seed 42 | seed 43 | pooled, n 3,000 | arm W vs the CURRENT default finetune |
|---|---|---|---|---|
| multi-hop text (HotpotQA, 10 paragraphs) | **+3.3 pt** [+1.3, +5.2] | **+2.5 pt** [+0.9, +4.3] | **+2.9 pt** [+1.6, +4.2] | **+12.9 / +11.7 pt** |
| out-of-domain text (MRQA, 6 sources) | +1.1 pt [−0.7, +2.9] | **+2.1 pt** [+0.6, +3.6] | **+1.6 pt** [+0.5, +2.8] | +3.4 / +3.1 pt |
| documents | −1.4 pt [−3.3, +0.3] | −1.6 pt [−3.5, +0.4] | **−1.5 pt** [−2.8, −0.2] | +0.3 / +0.6 pt (flat) |
| photographs | +0.3 pt [−1.3, +1.8] | +1.5 pt [+0.0, +3.0] | +0.9 pt [−0.2, +1.9] | −0.8 / +1.1 pt |

Gate A's bar (≥ +2 pt with the interval above 0 at both seeds, on either text set) is **met**. The four-set cost
guard is met as worded (each ≥ −2 pt, no interval wholly below 0) — but pooling the two seeds puts documents at
−1.5 pt with the interval below zero, and the campaign reports that rather than hiding it.

### What you are choosing between

| option | what happens | cost |
|---|---|---|
| **(i) adopt arm W's row set as the default** | the next chains train on 40,000 rows (20,000 document pages + 8,000 photographs + 12,000 text) at the 1,024-token text chunk limit | 0 GPU-h now |
| (ii) decline | today's set stays; the text gain is on record and unused | 0 |
| (iii) adopt but ask for the infographic cost to be checked first on the 5,000-question document test | a read of two trained models on the larger set | ≈ 4 GPU-h, no training |

**Two things to know before you choose.** First, **no cell trained the text rows and the page-type rows together**
— a combined set would be an untested recipe presented as a measured one, so it is not on offer. Second, **arm W
does not meet this campaign's own headline target** of +3 points on documents over the current default: more text
rows buy text, not documents (`docs/textarm_results.md` table 2b).

**Your decision:** (i), (ii) or (iii) — I recommend **(iii)**: adopt, but spend about 4 GPU-hours reading both
trained models on the 5,000-question document test you adopted on 2026-12-24, because the only cost this change has
is on documents and that set measures documents four times more precisely than the one the cost was read on. It
needs one cell beyond the 34 you allowed, so it cannot start without you. Nothing else in this campaign is waiting:
every gate is read, the results are in `docs/textarm_results.md`, and the campaign will launch nothing further.
