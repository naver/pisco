# How many passes of page pretraining? — results

Campaign `passes` (`campaign_passes/CAMPAIGN.md`), opened 2026-12-24, first cell run 2026-12-26.

**The question.** Page pretraining (stage 2 of the three training stages) currently shows each of its 159,353 rows
**once**. Does showing them **2 times**, and later **4 times**, make the compressed slots hold more of a page — and
does that reach the answers after the question finetune?

**What decides it.** Judge accuracy (%, higher is better) on the 5,000 document questions of
`eval_data/mm_docqa_5000_bal_1m`, two finetune seeds, each paired question by question against the one-pass control
finetune of the same seed. **Pass bar, set by the owner on 2026-12-28 ("passes at +1", REQUEST of that day, and the
project rule of 2026-12-28 in `CLAUDE.md`): the pooled difference of the two seeds is **≥ +1.0 pt** and both seeds are
above 0, no other test set losing.** It was ≥ +2.0 pt from 2026-12-24 until then; every table below reports the result
under +1 pt (which decides) with the +2-pt reading beside it, as the owner asked.

**Where it stands (2026-12-28 02:25).** The feasibility gate passed in both its parts, so the first trained arm —
two passes — is **training, healthy and 67% done**: 3,348 of its 4,978 optimizer steps (214,272 of the 318,578 rows
it will see) at 42:55, 46.1 seconds per step, which projects 63.7 of the 84 GPU-hours asked for and leaves about
**21 hours**, so it finishes **2026-12-28 late evening**. **The second pass — the thing this campaign is asking
about — is now under way**: the run is 0.35 of the way into it (epoch 1.35 of 2).
Beside it, **both** one-pass control finetunes are now **read** on the deciding 5,000 document questions for the
first time — judge accuracy **66.5%** at seed 42 (job 206673) and **66.8%** at seed 43 (job 206773), 1.43 GPU-hours
each — and each passed all three checks the law puts on a control read, including the one that could have stopped the
campaign: the 1,500 gating rows inside the 5,000 give back each model's stored 1,500-question file with **0 of 1,500
verdicts differing, at both seeds**. So the yardstick the campaign will be decided against is in place and proven to
pair. No model with more than one pass of page pretraining exists yet, so nothing is known about the campaign's
question itself.

---

## 1. Gate 0(a) — does the measuring instrument work? **PASSED** (job 206311, 0 GPU-h, 31 s)

Before paying for any training, the instrument that will judge the slots must recover a difference this project
already measured. The instrument (`scripts/evalcheck/binding.py`) takes the uncompressed model's transcription of a
page as the reference, takes the text a compressed model rebuilds from its slots alone, and asks how much of the
page's content survived — in particular whether a **number is still next to the words it refers to**.

The known positive it must recover: the first-shot stage-2 dataset (**new**) against the earlier one (**old**), both
read with the same code on the same 360 pages.

| Reading (all on the same 360 gold pages, 120 per source) | Old dataset (%) | New dataset (%) | New − old (pt, + = better) | Bar | Verdict |
|---|---|---|---|---|---|
| Page words rebuilt (share of the reference page's words, higher better) | 70.4 | 75.4 | +5.0 | — (reported) | — |
| Numbers rebuilt (share of the page's numbers, higher better) | 67.5 | 73.9 | +6.5 [+3.1, +9.8] | — (reported) | — |
| **Numbers with both neighbours in order** (higher better) | **39.0** | **44.9** | **+5.9 [+2.8, +9.1]** | ≥ +2.8 pt | **PASS** |
| Capitalised names with both neighbours in order (higher better) | 54.0 | 61.3 | +7.3 [+4.8, +10.0] | — (reported) | — |

Controls the same job must satisfy:

| Control | Measured (%) | Bar | Verdict |
|---|---|---|---|
| Reference transcription scored against itself — numbers in order (higher better) | 98.7 | ≥ 95 | PASS |
| Reference against itself — page words / numbers / numbers with their labels (higher better) | 100.0 / 100.0 / 100.0 | ≥ 95 | PASS |
| Floor: the same score after the rebuilt text's values are shuffled among their own places (lower better) | 6.0 old · 6.2 old re-read · 7.2 new | ≤ 10 | PASS |

n = 360 pages read, of which 336 carry at least one number and 330 carry one with both neighbours; 353 carry a
capitalised name. Confidence intervals are 95%, bootstrapped over pages, paired page by page.

Two further readings this job settled for free:

- The two stored reads of the old dataset — `expQ/rebuild/recall/p_docqa.json` (job 194828, 2026-12-02) and
  `expQ/firstshot/recall/p2_docqa.json` (job 198524, 2026-12-14, the same job that wrote the new dataset's file) —
  **agree to 0.1 pt on all six paired metrics**. Either may be used as the old-dataset side.
- Pairing protection: the nine code checksums this read depends on are **identical today** to those of job 198524,
  which wrote the files being compared.

**What this does and does not say.** It says the instrument registers a real difference of this size on this many
pages, so it can screen a longer stage 2 before a whole training chain is paid for. It says nothing about whether
more passes help — no model with more than one pass exists yet.

## 2. Gate 0(b) — the instrument on a checkpoint: **PASSED** (job 206364, 2.8 GPU-h, 2 h 49 min on homer-010)

The same 360 gold document pages rebuilt from two checkpoints of the existing one-pass run — `checkpoint-2250`
(90% of the pass = about 143,000 of the 159,353 rows seen) and `checkpoint-2489` (the whole pass) — in **one** job on
one node, so the two pair. This was the campaign's last stop condition before any training was paid for.

| Stop condition (gate 0(b)) | Required | Measured | Verdict |
|---|---|---|---|
| Plumbing pass prints the slot stride and non-empty rebuilt text | stride 8, text non-empty | `pages 5 words [78, 56, 18, 18, 32] stride {8}` | **PASS** |
| Records written, `checkpoint-2250` pass | 360 | 360 (mean 189 words rebuilt per page) | **PASS** |
| Records written, `checkpoint-2489` pass | 360 | 360 (mean 195 words rebuilt per page) | **PASS** |
| Job ends clean | exit 0 | COMPLETED 0:0, 02:49:20 | **PASS** |

Files: `expQ/passes/recall/c2250_docqa.json`, `c2489_docqa.json`, log `expQ/passes/recall_206364.out`.
Cost 2.8 GPU-h against the 2.5 the law reserved and the 3.0 the previous wake projected.

**Gate 0 as a whole is therefore closed, and arm A (two passes) has started.** The instrument registers a real
difference of the expected size on this many pages (part a) and runs end to end on a stage-2 checkpoint (part b).

### The slope between the two checkpoints — scored, and it reports nothing either way

The last 239 steps of the one-pass run, read page by page on the same 360 gold pages (CPU, 0 GPU-hours, 14 s; files
`expQ/passes/g0b_slope_recall.txt` and `g0b_slope_binding.txt`).

| Reading, `checkpoint-2489` − `checkpoint-2250`, paired per page | checkpoint-2250 (%) | checkpoint-2489 (%) | Difference (pt, + = later checkpoint better) | 95% interval (pt) | Pages |
|---|---|---|---|---|---|
| Page words rebuilt (higher better) | 74.6 | 74.9 | +0.2 | [−1.8, +2.2] | 360 |
| Numbers rebuilt (higher better) | 74.2 | 73.9 | −0.3 | [−2.4, +1.8] | 336 |
| Numbers with both neighbours in order (higher better) | 46.3 | 44.9 | −1.4 | [−3.5, +0.6] | 330 |
| Capitalised names with both neighbours in order (higher better) | 61.2 | 61.3 | +0.2 | [−1.9, +2.2] | 350 |

Every interval covers 0; the sign test on page-word recall is p = 0.95 (140 pages better, 138 worse). Per source, page
words move +2.8 pt on infographics, −1.1 on scanned pages, −1.0 on slides, all with intervals covering 0.

**This decides nothing in either direction, by the law's own wording.** Over those 239 steps the learning-rate
schedule has already fallen to near zero — 3.05e-6 at step 2250 and 1.3e-7 at step 2480, against a 3e-5 peak — and the
training loss is flat there (mean of the last 10 logged points 0.8542 at `checkpoint-2250`, 0.8559 at
`checkpoint-2489`; these are means over ten points each, not the loss at either step). **A flat slope at a near-zero
learning rate says nothing about a second pass run at full rate**, which is exactly what arm A is. It is recorded
because it is the only thing the two existing checkpoints can say, and because it shows the instrument returns a
believable null: the two unpaired means the job itself prints (189 rebuilt words per page against 195,
`expQ/passes/recall_206364.out:444` and `:846`) looked like a 6-word gain and, paired page by page, are +0.2 pt.

## 2b. Arm A — two passes of page pretraining: **TRAINING** (job 206620, started 2026-12-26 07:32)

Arm A is a fresh run from the same stage-1 model with **one** linear schedule over **two** passes of the same
159,353 rows (4,978 optimizer steps = 318,578 rows seen), every other setting identical to the one-pass control.
It is the campaign's largest single cell: about 68 GPU-hours.

Two cheap checks had to clear first, and both did:

| Check before the 68 GPU-hours | What it had to show | Measured | Verdict |
|---|---|---|---|
| Configuration resolved on CPU (job 204714, 0 GPU-h) | the two-pass setting is the ONLY difference from the one-pass control's recorded configuration | `1 difference(s), 0 unexpected` (`hf_training.num_train_epochs` 1 → 2) | **PASS** |
| 20-step smoke (job 206618, 0.42 GPU-h, 25 min 11 s) | 20 of 20 steps, no NaN / no out-of-memory / no traceback, task mix = the control's | 20/20 steps, 0 of each, mix `text .5 · page rebuild .2 · page continuation .05 · describe .15 · find .1`; loss 2.10 → 1.65; configuration `2 difference(s), 0 unexpected` (the two-pass setting + the step cap a smoke needs) | **PASS** |

The smoke matched the one-pass control's identical 20-step smoke (job 196713) to 4 seconds of wall time and 0.7 GB
of host memory, which is what makes the two runs comparable.

Wall time asked for the full run, measured not guessed: one pass of this exact recipe took 32.0 h (job 196755) and
33.8 h (job 199964, 48.9 s per step), so two passes are 67.6 h, and `--time 3-12:00:00` is 1.25 × that. The run is
resumable: after a preemption it restarts in the same directory from its last saved checkpoint, losing at most 250
steps (about 3.4 h).

**Health at 214,272 of 318,578 rows seen** (step 3,348 of 4,978 = 0.35 of the SECOND pass, 2026-12-28 02:25):
0 NaN / 0 infinite loss points in all 335 logged points, 0 out-of-memory, 0 traceback, 46.1 seconds per step
(measured over the 1,057 steps since the last wake), loss 0.816 at the last logged point, `checkpoint-3250` on disk.

Its first pass sees the control's rows in the control's order (same seed, same dataset; the run's own config check
logged exactly one difference, `num_train_epochs` 1 → 2, and 0 unexpected ones), so the two training losses should
track each other — and from the end of warm-up onwards they do, to **within 0.022**. In the warm-up window itself arm
A sits **+0.057** above the control, because its warm-up is twice as long (`expQ/passes/armA_curve_vs_D.txt`, read from
each run's own records, 0 GPU-h):

| Rows seen (as a share of one pass) | Two-pass arm A: training loss | Arm A: learning rate | One-pass control D: training loss | Control D: learning rate | Arm A − control (loss) |
|---|---|---|---|---|---|
| 0–5% (warm-up) | 1.447 | 7.71e-6 | 1.390 | 1.54e-5 | +0.057 |
| 10–15% | 1.029 | 2.96e-5 | 1.027 | 2.77e-5 | +0.001 |
| 25–35% | 0.953 | 2.68e-5 | 0.950 | 2.21e-5 | +0.003 |
| 45–55% | 0.875 | 2.37e-5 | 0.864 | 1.58e-5 | +0.011 |
| 65–75% | 0.870 | 2.06e-5 | 0.855 | 9.52e-6 | +0.015 |
| 85–93% | 0.866 | 1.76e-5 | 0.844 | 3.49e-6 | +0.022 |

Arm A's loss sits a little **above** the control's late in the pass for a reason that is the arm itself: one linear
schedule stretched over two passes still holds the learning rate at 1.76e-5 where the one-pass control has already
decayed to 3.49e-6, and a model still moving does not sit at the bottom of its loss. The same cause explains the
gradient norms (median 1.65 for arm A against 0.96 for the control, 6 points above 20 against 2, largest 127.6
against 31.7): both runs clip every gradient at norm 1.0 (`max_grad_norm: 1.0`), so a spike is bounded by
construction. Around each of arm A's four largest spikes the logged loss stays inside the band the run shows
everywhere else — 0.77 to 0.96 across the 17 points surrounding each one, with no step change (the 127.6 spike at
epoch 0.739 sits between loss 0.768 and 0.805). **All of this is plumbing, not a result — a training loss decides
nothing here (owner's rule); the campaign's question is settled by gate 1 and gate 2, after training.**

One consequence of the single listed difference, written down so no later reader calls it an unlisted one: warm-up is
configured as a *share* of the schedule (`warmup_steps: 0.05`), so arm A warms up over about 249 steps where the
one-pass control took about 124. That is the same setting producing a longer schedule, which is exactly what "one
linear schedule over two passes" means.

**The second pass, 87 logged points in (epoch 1.00 → 1.35).** On its repeated rows the loss is lower than it was on
the same rows the first time — mean 0.822 over the 25–35% window of pass 2 against 0.953 over the same window of pass 1
(24 and 25 logged points). Two causes are mixed in that −0.13 and these records cannot separate them: the model has
seen the rows before, AND the one stretched schedule has decayed the learning rate from 2.68e-5 to about 1.05e-5.
Mean gradient norm over the second pass so far is 1.12, against a median of 1.65 over the first. Plumbing again: it
says the second pass is really running on the repeated rows, and nothing about the answers.

Nothing is known yet about the campaign's question: **no model with more than one pass of page pretraining exists.**

## 3. Gate 1 — do more passes change what the slots hold? **not run yet**

## 4. Gate 2 — do more passes change the answers? **not run yet**

The table here will carry, for every arm: judge accuracy on the 5,000 document questions per seed and pooled, the
uncompressed decoder on the same questions (**.817**, job 204890) and the gap to it, the guards (photographs, text,
multi-paragraph text), and the compression column (tokens per slot, slots per page — held at 8 tokens per slot, 92 to
118 slots per page throughout).

Reference points already on disk, for the reader's bearings — judge accuracy (%, higher is better) on documents:

| Model | 1,500 gating document questions (%) | 5,000 document questions (%) | Tokens per slot | Slots per page |
|---|---|---|---|---|
| Uncompressed decoder (no compression at all) | 82.4 | 81.7 | — | — |
| One-pass stage 2 + finetune, seed 42 (`ft_D_s42`) | 64.1 | **66.5** (job 206673) | 8 | 107.1 |
| One-pass stage 2 + finetune, seed 43 (`ft_D_s43`) | 64.6 | **66.8** (job 206773) | 8 | 107.1 |
| One-pass stage 2, read with no finetune at all | 60.3 | — | 8 | 107.1 |

The compression column is recomputed, not carried over: on the deciding set every one of the 5,000 questions holds
exactly 4 pages, and the two control reads each used 2,141,991 slots over those 20,000 pages = **107.10 slots per
page** (mean 428.4 slots per question, min 168, max 488), at `compr_rate` 8 tokens per slot
(`expQ/passes/armC_slots_per_page.txt`, both seeds identical, 0 GPU-h).

The gap to the uncompressed decoder is **17.1 to 18.3 pt** on the 1,500 gating questions and **14.8 to 15.2 pt** on
the 5,000. The owner's "good enough" bar is within 2 pt at 8 tokens per slot or fewer, so compression is far from it
on documents today.

**How far apart two seeds of the SAME recipe land on the deciding set — measured here, not transferred.** The two
control finetunes differ only in their training seed, so comparing them question by question measures the noise any
arm's gain has to beat (`expQ/passes/armC_seed_spread_5000.txt`, 0 GPU-h, 6 s):

| Judge accuracy (%, higher better), 5,000 document questions, paired question by question | Seed 43 (%) | Seed 42 (%) | Seed 43 − seed 42 (pt) | Paired SE (pt) | 95% interval (pt) | Won / lost | Exact McNemar p |
|---|---|---|---|---|---|---|---|
| All three sources (n = 5,000 paired) | 66.8 | 66.5 | **+0.4** | 0.5 | [−0.6, +1.3] | 307 / 289 | 0.486 |
| Infographics (n = 1,667) | 51.2 | 49.4 | +1.8 | 0.9 | [+0.1, +3.7] | 131 / 101 | 0.057 |
| Scanned document pages (n = 1,666) | 73.8 | 74.4 | −0.6 | 0.9 | [−2.5, +1.1] | 109 / 119 | 0.551 |
| Slides (n = 1,667) | 75.6 | 75.7 | −0.1 | 0.7 | [−1.6, +1.3] | 67 / 69 | 0.932 |

Two seeds of one recipe are therefore **not shown to differ** on the whole set (+0.4 pt, interval covering 0,
p = 0.49), and the paired standard error measured here on these two models, 0.5 pt, matches the 0.54 pt the set's
own power study measured on a different pair of finetunes (`docs/big_document_test.md` section 3). That is what the owner's bar
— a pooled two-seed difference of at least **+1 pt** with both seeds positive (lowered from +2 pt on 2026-12-28) —
has to be read against: +1 pt is 2.3 pooled standard errors above 0, so a pass still means a change the set resolves,
and the simulation on these measured errors puts a true 0 pt through the bar 1% of the time, a true +1 pt 50%, a true
+2 pt 99% (`expQ/passes/gate2_power_bar1.txt`). It also warns that a **single source** can swing nearly 2 pt between seeds
(infographics +1.8), so per-source rows report and never decide.

### What is already paid for, at 0 GPU-h, so the deciding reads can pair

- **The code the reads depend on has not moved.** The nine checksums the page-rebuild read prints are identical today
  to those of job 198524, which wrote the one-pass model's rebuild files (`expQ/passes/g0b_md5_check.txt`, 9 of 9).
  Of the six the answer reads depend on, **four** are printed by the earlier control reads' own logs (jobs 199747,
  199748, 201221) and are byte-identical today; the other two — `pisco/mm_collator.py` and `scripts/paired_judge.py`
  — are printed by no such log, so they rest on git provenance instead (no commit has touched either file since those
  reads' commits and the working tree is clean for both), plus job 198524's log, which printed the same two values
  (`expQ/passes/armC_md5_check.txt`). So no control model has to be re-read, and the 4 GPU-h the law reserves for
  that stays unspent.
- **The blocking known positive the pairing must recover, on files already on disk** (job-free, 1.9 s,
  `expQ/passes/armC_known_positive.txt`): the uncompressed decoder beats the one-pass control finetune of seed 42 by
  far more than the required 10 points on the same document questions.

| Known positive, judge accuracy (%, higher better), 1,500 gating document questions, paired question by question | Uncompressed decoder (%) | One-pass control, seed 42 (%) | Difference (pt, + = uncompressed better) | 95% interval (pt) | Questions won / lost | Bar | Verdict |
|---|---|---|---|---|---|---|---|
| All three sources (n = 1,500 paired) | 82.4 | 64.1 | **+18.3** | [+15.9, +20.5] | 319 / 44 | ≥ +10 pt | **PASS** |
| Infographics (n = 500) | 72.8 | 48.0 | +24.8 | [+20.2, +29.4] | 139 / 15 | — | — |
| Scanned document pages (n = 500) | 92.6 | 73.8 | +18.8 | [+14.8, +22.8] | 105 / 11 | — | — |
| Slides (n = 500) | 81.8 | 70.4 | +11.4 | [+7.6, +15.0] | 75 / 18 | — | — |

  Exact-McNemar p < 0.001 on every row. This re-derives the figure recorded on 2026-12-18 (+18.3 pt [+15.9, +20.5])
  to the decimal, which is what the law asks for before any answer read is paid for.

- **Arm C, the control reads on the deciding set: BOTH SEEDS DONE AND CLEAN — arm C is closed.** The two control
  finetunes had never been read on the 5,000 questions. The pointer directories `expQ/passes/ctl_D_s42` and
  `ctl_D_s43` are symbolic links to the two finetunes (`ls -l` prints the targets; their connector weights differ,
  6b8d9d23 against f3bc774d, so the two pointers really hold two different models), and each read writes into
  `expQ/passes/ctl_D_s<seed>/eval/` — inside this campaign's own output directory. Each read repeats, flag for flag,
  the form every later arm read must use: one set per job, answer cap 512 tokens, 1,003,520-pixel pages, the nodes
  where image answers move excluded. Each read ran 1 h 26 min on one A100 = 1.43 GPU-hours (jobs 206673, 206773).

#### The three checks the law puts on a control read (`CAMPAIGN.md`, gate 2 "Control reads") — both seeds PASS

| Check | What it had to show | Seed 42 (job 206673) | Seed 43 (job 206773) |
|---|---|---|---|
| Health of the read | every row judged, 0 unparseable judge replies, 0 `exceeds` in the log, ≤ 5% of answers at the 512-token cap | 5,000 / 5,000 judged, 0 unparseable, 0 `exceeds`, 0 answers near the cap (longest 761 characters, mean 16.1), 0 traceback / 0 out-of-memory → **PASS** | 5,000 / 5,000 judged, 0 unparseable, 0 `exceeds`, 0 answers near the cap (longest 685 characters, mean 16.6), 0 empty, 0 traceback / 0 out-of-memory → **PASS** |
| **Pairing** — do two reads of the same model agree? | the 1,500 gating rows inside the 5,000 give back the model's stored 1,500-question file, **0 verdicts differing** | 64.1% vs 64.1%, **+0.000 pt** [+0.000, +0.000], 0 won / 0 lost of 1,500, identical per source (infographics 48.0, scanned 73.8, slides 70.4) → **PASS** | 64.6% vs 64.6%, **+0.000 pt** [+0.000, +0.000], 0 won / 0 lost of 1,500, identical per source (infographics 50.0, scanned 71.2, slides 72.6) → **PASS** |
| Known positive on this set | uncompressed decoder beats this control by ≥ +10 pt on the same questions | **+15.2 pt** [+14.0, +16.4], 937 won / 177 lost → **PASS** | **+14.8 pt** [+13.7, +16.0], 916 won / 174 lost → **PASS** |

| Known positive, judge accuracy (%, higher better), 5,000 document questions, paired question by question | Uncompressed decoder (%) | One-pass control, seed 42 (%) | Seed 42: uncompressed − control (pt) [95% CI] | One-pass control, seed 43 (%) | Seed 43: uncompressed − control (pt) [95% CI] |
|---|---|---|---|---|---|
| All three sources (n = 5,000 paired per seed) | 81.7 | **66.5** | **+15.2** [+14.0, +16.4] | **66.8** | **+14.8** [+13.7, +16.0] |
| Infographics (n = 1,667) | 71.1 | 49.4 | +21.8 [+19.2, +24.2] | 51.2 | +20.0 [+17.4, +22.4] |
| Scanned document pages (n = 1,666) | 88.5 | 74.4 | +14.2 [+12.3, +16.0] | 73.8 | +14.8 [+12.9, +16.7] |
| Slides (n = 1,667) | 85.4 | 75.7 | +9.7 [+7.8, +11.6] | 75.6 | +9.8 [+7.9, +11.6] |

  Exact-McNemar p < 0.001 on every row of both seeds. Files: `expQ/passes/armC_s42_pairing_check.txt` and
  `armC_s43_pairing_check.txt`, `armC_s42_known_positive_5000.txt` and `armC_s43_known_positive_5000.txt`, read logs
  `expQ/lowrate/eval_rate_206673.out` and `eval_rate_206773.out`, answers under
  `expQ/passes/ctl_D_s42/eval/` and `ctl_D_s43/eval/`.
  The arm-C launcher prints **five** of the six checksums in each job's own log, and those five are identical
  between the two reads (`eval_rate_206673.out:3-7`, `eval_rate_206773.out:2-7`). Four of the five are also printed
  by the earlier control reads' logs; the fifth, `pisco/mm_collator.py`, and the sixth, `scripts/paired_judge.py`,
  appear in no control read's log and rest on git provenance, as the bullet above states — a correction to an earlier
  wording here that said all five matched the control reads' logs. The judge is the Qwen3-8B rubric judge in every
  file. The two pointer directories resolve to two different models — connector weights 6b8d9d23 (seed 42) against
  f3bc774d (seed 43), `expQ/passes/ctl_pointers.txt` section 4.

  **Why the pairing check mattered.** Reads of the same model made in different batch shapes can disagree on 9 to
  10% of verdicts in bf16 (`docs/batching_diagnosis.md`). Here they disagree on **none of 1,500, at either seed**, so
  the arms' reads of the 5,000 questions can be paired against these control reads without a correction — the
  comparison the campaign will decide on rests on reads made alike. **The 4 GPU-hours the law reserves for a control
  re-read stay unspent.**
