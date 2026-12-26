# BLOCKED

## 1. Gate 2's pass mark needs a true +7 points to pass reliably — and the read it judges lands in about four hours

**In plain words:** this campaign trains a model that reads every page twice — as an image, and as the page's own
words transcribed once at indexing time — and gate 2 decides whether that becomes the default input. Its pass mark
today is **"+5 points at each of two training seeds"** on the 1,500-question document test. At that test's measured
noise (1.0 point per seed), a change truly worth +5 points clears "at least +5 at *each* seed" about **one time in
four**; it needs a true **+7** to clear it 95 times in 100. The same ambition written the way you wrote your
2026-12-24 rule — **the two seeds pooled at least +4 points, both seeds positive** — passes a true +5 about **nine
times in ten** and a true +3 about **one time in ten**. It costs **0 GPU-hours** (the pooled difference is already a
required column of this campaign's results table), weakens no guard and no judge, and can be undone.
**Timing matters here:** the two trained models finish ≈ 05:25 today and their nine-set reads ≈ 07:45. This law
forbids re-reading a bar after its data, so a change of mark has to be in place **before** the wake that reads those
numbers. If your answer comes later, gate 2 is judged at **+5 as written** and the pooled figure is only reported
beside it. Everything else keeps running while you decide: nothing waits on this.

### What you asked (REQUEST 2026-12-26 03:09) and what the audit found

Two pass marks in this law are not yet judged (gate 0 and gate 1 are judged and are not re-opened). For each: what
published work gains for this kind of change, what past pisco campaigns measured on the same test, the noise at our
n, and whether the mark is above what a sound change gains.

| bar, as written | n per seed | noise at that n (95% half-width of a paired difference) | what a sound change of this kind gains (published) | what pisco measured (documents, n 1,500, two seeds) | is the bar above a sound gain? |
|---|---|---|---|---|---|
| **gate 2 — PASS** = **+5 pt with the 95% interval above 0 at BOTH seeds**, arm T − `ft_P` at the same seed (`CAMPAIGN.md:63`) | 1,500 | **±1.9 to ±2.0 pt**; per-seed standard error **1.0 pt**, pooled over two seeds **0.77 pt**; two seeds of one recipe differ by 0.90 pt (root mean square); a re-read of the same model changes **0 of 1,500** verdicts (`docs/eval_power_proposal.md` §1, `docs/lost_questions.md` §3) | **DocVLM** (Nacson et al., CVPR 2025, arXiv 2412.08746) is the closest published analogue — the page's OCR text compressed into 64 learned queries, added to a frozen VLM: DocVQA **84.4 → 91.2 (+6.8 pt)** on Qwen2-VL and **56.0 → 86.6 (+30.6 pt)** on InternVL2, both in the token-starved 448 px regime (abstract / Table 1); its supplement's text-only row has raw OCR words 76.4 against 85.5 for the 64 compressed encodings (Table 7). Single runs, one seed, no paired interval, ANLS not a judge, and the gain shrinks as the image side gets richer. Whole-recipe compression knobs elsewhere: 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152) | **this campaign's own untrained probe of the same change, same chain, same questions: +3.3 / +3.7 pt** (gate 1, jobs 204964 / 204965, judged 2026-12-25) — the +5.0 pt on record (`docs/slot_checks.md:145`) was the older transcriber over 1,000 questions. Trained changes on this test, both seeds: rebuild (fp32 stage-2) **+3.3 / +2.1** (`docs/stage2_rebuild.md:97-100`); qv (questions + values) **+2.6 / +0.7** (`docs/qv_results.md:142-144`); textarm's text rows **+1.7 / +2.2**; firstshot (a whole new 160k-row stage 2) **−0.9 / 0.0** (`docs/firstshot_results.md:138`). The only change that ever cleared +5 pt at both seeds is question-dependent (OSCAR) compression, **+12.0 / +5.6** (`docs/query_compression.md:47,51`) — a direction you have ruled out | **YES — as a decision rule.** Shift this project's own power table by the two points the bar moves: "+5 at both seeds" passes a true **+5 25%** of the time, **+6 70%**, **+7 95%**, **+4 3%**. The ambition is not unreasonable (DocVLM's +6.8 shows this family can be worth that much); the *form* — a point estimate clearing +5 at each seed separately — throws away three true +5s out of four |
| **gate 3** — arm T − arm N (same slots, wrong words) **≥ +3 pt with the interval above 0 at both seeds → the gain is the WORDS**; inside **±2 pt** → it is the extra slots (`CAMPAIGN.md:101`) | 1,500 | ±1.9 to ±2.0 pt per seed, **1.5 pt pooled** | no published wrong-text control of this kind found. The nearest measurement is our own: words against the *same slot budget* spent on finer image slots = **+0.47 / +0.20 pt** (gate 1(ii), pooled +0.33 [−1.0, +1.7]), while the slot budget alone (rate 4) buys **+3.7 / +3.6 pt** (`docs/lowrate_inference.md` §4.1) | not measured — arm N is unbuilt and behind your checkpoint (42 GPU-h) | **YES, same form.** "+3 at both seeds" passes a true +3 **25%** of the time. Its other half is worse: the **±2 pt** "it is the slots" band is *inside* the per-seed half-width (±1.9–2.0), so a result landing there is "we cannot tell", not "it is the slots" — and today's evidence (+0.33 pt for the words over an equal slot budget) says that is the likely landing place |

Also checked, nothing asked:
- The **cost guards** at gate 2 (no guard losing ≥ 2 pt *with its interval wholly below 0*: photographs, multi-passage
  text, HotpotQA) are **sound**. A strict −2 pt on photographs could never be met — their finetune seed floor is
  1.5 / 3.3 pt against a ±1.7 pt half-width (`docs/firstshot_results.md:138-149`) — which is exactly why the interval
  clause is there.
- The **second line at gate 2** (pooled two-seed difference ≥ +2 pt, both seeds positive, on the 1,500 + 3,135
  questions) is **your own 2026-12-24 rule**, and it reports, it decides nothing in this law.
- **Health bars** (437/437 steps, 0 NaN, config check 0 unexpected, ≤ 5% of answers at the cap) are pass conditions,
  not score marks. The campaign's noise band `CAMP_NOISE_PT=1.2` is slightly tighter than the 1.5 pt pooled
  half-width, but it decides nothing on its own.
- **Gate 0 and gate 1 are judged** (2026-12-24 / 2026-12-25) and are not re-opened, as your REQUEST says.

### What I recommend (0 GPU-hours, undoable, no guard or judge touched)

**Keep your +5 as the campaign's ambition, write it as a pooled rule so a true +5 actually passes:**

> **Gate 2 PASS = pooled two-seed difference ≥ +4 pt with BOTH seeds positive**, and no guard losing ≥ 2 pt with its
> interval wholly below 0 (unchanged). **PROMISING = pooled +2 to +4 pt with both seeds positive** (your 2026-12-24
> floor), which goes to you as one question and starts nothing. The per-seed numbers and the +5 target stay in every
> table.

Why +4 pooled and not your +2: adopting this recipe changes the **indexing pipeline** — every page must be
transcribed, measured at **+0.31 s/page** — so the mark that makes it a default should stay high. Pooled +4 passes a
true +5 90% of the time, a true +4 50%, a true +3 10%, a true 0 essentially never. Your 2026-12-24 mark (pooled
≥ +2, both positive) is the alternative if you would rather this campaign be directly comparable with the ones that
follow it; it passes a true +3 90% of the time and a true 0 about 1 time in 200.

**Gate 3, the same shape:** `≥ +2 pt pooled with both seeds positive → the words`; a pooled interval contained in
±2 pt → the slots. It is only needed if you later fund arm N (42 GPU-h), so it can wait for that checkpoint.

**If you say nothing:** gate 2 is judged at the next wake under **+5 at both seeds as written**, with the pooled
figure, the per-seed figures and the larger-test figures reported beside it. No GPU-hour depends on this answer.

**Update, 2026-12-26 08:30 (the data landed before any answer came):** jobs 206245 / 206247 were read at 08:22.
Gate 2 was therefore judged at **+5 at both seeds as written**, and it **does not pass**: arm T − the reference
finetune on the 1,500 document questions is **+2.67 pt [+0.4, +4.8] at seed 42** and **+4.93 pt [+2.7, +7.1] at
seed 43**. Pooled: **+3.80 pt [+2.2, +5.3], both seeds positive** — it would not have passed the pooled ≥ +4
recommended above either; it would pass your 2026-12-24 rule of pooled ≥ +2. Your answer here changes nothing that
has been decided; it is kept open because the question of the *form* of a pass mark outlives this campaign, and
because gate 3's mark is still unjudged if you ever fund arm N (question 2 below).

## 2. Arm N (42 GPU-hours) is the campaign's last unspent arm — and a control that cost nothing has already answered it

**In plain words:** the campaign asked whether a page's own words, transcribed once and fed to the model as extra
compressed slots, make a compressed document-QA model answer better. The two trained models are finished and read.
The answer is **no at the bar you set**: +2.7 points at one training seed and +4.9 at the other, against the +5 at
both seeds you asked for. Arm N was the planned follow-up — retrain the same models with *another page's* words, so
the same number of slots carry the wrong text — to tell whether any gain came from the **words** or just from
**having more slots**. It costs **42 GPU-hours**. A control that cost nothing has already answered it: giving the
page image finer slots (5 tokens per slot instead of 8, same slot budget, no transcription at all) scores the same
as the words — **−0.1 pt at seed 42 and +1.5 pt at seed 43**. If you say yes, you spend 42 GPU-hours to put an
interval around a number we can already see is near zero. If you say no, the campaign closes with that finding.

### What the campaign measured (all paired per question, judge accuracy, 1,500 document questions per seed)

| what | seed 42 (pt) | seed 43 (pt) | reads as |
|---|---|---|---|
| **gate 2** — trained-on-words model − reference finetune | **+2.67 [+0.4, +4.8]** | **+4.93 [+2.7, +7.1]** | below the +5-at-both-seeds pass mark; pooled +3.80 [+2.2, +5.3] |
| training on the words − just reading them untrained | −0.60 [−2.6, +1.5] | +1.27 [−0.8, +3.3] | **the 43 GPU-hours of training bought nothing** |
| the words − the same slot budget spent on finer image slots | −0.07 [−2.4, +2.1] | +1.53 [−0.5, +3.5] | **this is gate 3's question, already answered: it is the slots, not the words** |
| the trained model on pages with **no** transcription − reference | −3.73 [−5.8, −1.7] | −1.40 [−3.5, +0.7] | training on both kinds of slots **costs** the image-only path |
| guards: photographs / multi-passage text / HotpotQA | −1.3 / +0.3 / **+4.0** | +0.5 / +0.6 / **+4.6** | nothing breaks; HotpotQA gains (a lead, confounded with the row format) |

Indexing cost of the recipe: **+0.317 s per page** (0.189 s to transcribe + 0.128 s of extra compression), against
**+0.002 s per page** for the finer-image-slot knob that scores the same.

### Options

| option | GPU-h | what you learn | what it changes |
|---|---|---|---|
| **A — do not fund arm N; close the campaign** (recommended) | **0** | nothing new: the slot-matched image control already separates "words" from "slots" at −0.1 / +1.5 pt | the campaign closes with "the page's own words are not worth their indexing cost at this compression rate"; arm N stays available if you disagree |
| B — fund arm N as written | 42 | a 95 % interval around the words-vs-wrong-words difference, at two seeds | a tighter version of a number already measured near zero; the campaign runs ~2 more days |
| C — spend the 42 GPU-h on the HotpotQA lead instead | ~42 | whether the +4.0 / +4.6 pt gain on multi-paragraph text questions comes from the **words** or from the row format (8 chunked documents per row instead of 4 whole ones) | a new one-knob arm (row format only, no transcription), which is a different question from the one this campaign was armed for — it needs its own law |

**Recommendation: option A, 0 GPU-hours.** Arm N's whole purpose is to separate the words from the slots, and the
rate-5 control already does that for free and in the direction that makes arm N uninformative. It is undoable:
nothing is deleted, and arm N can be armed later from the same files.

**If you say nothing:** the campaign waits — arm N is behind your checkpoint and the wake may not start it.

**Update, 2026-12-26 10:45 — the two repeat reads landed and change no recommendation.** Jobs 206674 / 206675
read 3,135 document questions never read before (`eval_data/bigeval_docqa_imgtext_new`), both seeds, 3.01 GPU-h,
every row judged, 0 unparseable. The trained-on-words model beats the reference finetune by **+3.19 pt
[+1.8, +4.6] at seed 42 and +4.66 pt [+3.3, +6.2] at seed 43** there (pooled **+3.92 [+2.9, +4.9]**, n 6,270);
over all 4,635 questions per seed, pooled **+3.88 pt [+3.1, +4.7]**. So the effect **replicates** on fresh
questions and clears your 2026-12-24 pooled ≥ +2 pt rule — it is below this campaign's +5-at-each-seed mark, it is
still **not bought by the training**, and it is still **matched by the finer-image-slot knob at 1/170th of the
indexing cost**. Option A stays the recommendation; if the replication makes you want the words after all, the
question to fund is not arm N but a cheaper transcriber or stage-2 training on text slots, both named
out-of-scope here and both needing their own law.
