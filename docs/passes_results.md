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

**Where it stands (2027-01-02 19:10) — THE CAMPAIGN IS COMPLETE. GATE 2 IS READ AT BOTH SEEDS FOR BOTH ARMS, AND BOTH ARMS PASS IT.** On 2026-12-30 the owner answered the campaign's two open questions: *"run four passes, take your recommendation"* and *"raise the budget to 210, wait for the new pages"*. The four-pass arm (sections 7 and 8) trained healthy, cleared the whole of its gate 1 — it rebuilds **+2.8 points** more of a gold page than two passes and +7.3 more than one, while answering **+0.0 pt** more than two passes before any finetune — both of its finetunes trained healthy (jobs 211864, 211963), and all four of its gate-2 reads are in. Pooled over the two finetune seeds, **four passes beat the one-pass production recipe by +2.89 pt** [+2.13, +3.65] on the 5,000 document questions, both seeds positive, and **not one of the six other test sets loses at either seed** — so arm B passes gate 2 on the owner's +1.0-pt bar, as arm A did at +2.08 pt. The campaign's own follow-up question — does a third and a fourth pass add anything to the **second**? — reads **+0.81 pt** [+0.10, +1.52] pooled, both seeds positive, McNemar p 0.028: a real but small increment that sits inside this project's 1.2-pt noise band and has **no bar of its own in the law** (the +1.0-pt bar is written for the arm against the ONE-pass control). Under the law's "promising, then one repeat" clause that makes it *promising*, not a fail, and no repeat data exists. The new-pages control (same training length on pages the model has never seen) is the owner's next campaign. Everything below about two passes stands unchanged.

**Gate 2 for two passes, at both seeds, on documents and on every guard.** The feasibility gate passed in both its parts; the first trained arm —
**two passes of page pretraining** — finished training healthy (job 206620, 4,978 of 4,978 optimizer steps = 318,578
rows = 2 full passes, 63.8 GPU-hours on one A100, one segment, no preemption; health table in section 2b); and
**gate 1's page-rebuild read is in: a second pass makes the slots hold markedly more of a page.** On the 360 gold
document pages the two-pass model rebuilds **79.4%** of the reference page's words against the one-pass control's
**74.9%** = **+4.5 points** [+2.3, +6.7], 210 pages better and 88 worse (sign test p = 1.2e-12). On 100 dense PDF
pages **no stage 2 ever trained on** the same comparison gives **+12.7 points** [+8.9, +16.6], which argues against
the second pass simply storing the pages it sees twice (it does not settle it — the control that would, the same
number of steps on new pages, has not been run). Gate 1 is a stop, and it does **not** fire.

**THE DECIDING NUMBER IS IN AT BOTH SEEDS, AND IT CLEARS THE OWNER'S BAR.** Both finetunes of the two-pass model are
trained and healthy, and both have now been read on the 5,000 document questions, each paired question by question
against the one-pass control finetune of the **same** seed:

| Judge accuracy (%, higher is better), 5,000 document questions, compressed slots only | Two passes (%) | One pass (%) | Difference (pt) | 95% interval (pt) | Won / lost |
|---|---|---|---|---|---|
| **Both seeds pooled (n = 10,000 question-seed pairs) — THE DECIDING NUMBER** | **68.7** | **66.7** | **+2.1** | **[+1.4, +2.8]** | 844 / 636 |
| Seed 42 alone (n = 5,000) | 69.1 | 66.5 | +2.6 | [+1.6, +3.8] | 424 / 292 |
| Seed 43 alone (n = 5,000) | 68.4 | 66.8 | +1.5 | [+0.5, +2.6] | 420 / 344 |

The bar the owner set on 2026-12-28 is **pooled ≥ +1.0 pt with both seeds above 0**: measured **+2.1 pt**, seeds
**+2.6** and **+1.5**, so the documents side of gate 2 is cleared — and it also clears the **+2.0-pt** bar this law
carried until 2026-12-28, which the owner asked to see beside it. Compression is held exactly constant (107.1 slots
per page at 8 tokens per slot, identical to the decimal in all four reads), so none of the gain is bought with more
slots. The gap to the uncompressed decoder narrows from 15.0 to **13.0 points** pooled. Older questions gain more
than new ones (+3.5 vs +1.2 pt), and all three document sources are positive pooled (infographics +3.5, scanned
pages +1.9, slides +0.9).

**The guard side is now measured at BOTH seeds, and nothing is paid for anywhere else.** The law fails gate 2 if
any guard set loses ≥ 1 pt with its interval wholly below 0. The six house test sets the one-pass control was read
on were re-read on the two-pass finetune at each seed, one job per seed (208589 and 208600, 1.76 + 1.77 GPU-h,
section 5). Pooled over the two seeds, every one of the six is flat or better: photographs **+0.0 pt** (exactly
180 won / 180 lost, n 3,000), single-passage text **+1.2 pt**, multi-paragraph text at 10 paragraphs **+2.9 pt**,
house documents **+3.4**, held-out documents **+3.7**, held-out charts **+2.2**. The single negative whole-set
number across both seeds is photographs at seed 43, **−0.4 pt** [−2.3, +1.5] — less than half the 1-pt loss the
rule needs and its interval straddles 0, so **the guard rule does not fire at either seed**. The set that killed the
earlier first-shot arm (multi-paragraph text, which lost 2.5 / 2.4 pt there with its interval wholly below 0 at both
seeds) **gains** here, at both seeds (+3.7 and +2.1 pt).

**So gate 2 passes on both of its halves, and the campaign's question has its answer: running the SAME page
pretraining a second time is worth about +2 points of document answers, and costs nothing on photographs or text.**

**One replicate is missing, by design, and it is the main caveat on that sentence.** The finetune is replicated — two seeds on each side — but the **page pretraining is not**: both arms rest on ONE stage-2 training run per side (seed 43 in each case), the two-pass run 206620 against the one-pass run that campaign `firstshot` left on disk. So what is measured is two seeds of the *finetune* around a single pair of stage-2 runs, and the campaign's own `known_issues.md` row says what follows from that: **a pass here is a candidate stage-2 recipe that still needs one repeat, not an adopted default.** A repeat means re-running the two-pass stage 2 at another seed (≈ 64 GPU-hours) and reading it through the same two finetunes; it is not funded in this campaign and no one has run it.

Beside this, **both** one-pass control finetunes are already read on the deciding 5,000 document questions — judge
accuracy **66.5%** at seed 42 (job 206673) and **66.8%** at seed 43 (job 206773) — and each passed all three checks
the law puts on a control read, including the one that could have stopped the campaign: the 1,500 gating rows inside
the 5,000 give back each model's stored 1,500-question file with **0 of 1,500 verdicts differing, at both seeds**.
The yardstick is in place and proven to pair.

**What the pre-finetune reading was worth.** This project had measured a stage-2 head start of +2.3 points vanish to
−0.9 / 0.0 after the question finetune (`docs/firstshot_dataset.md`), which is why this campaign's law calls a
pre-finetune gain a reason to continue and never a result. Here, for the first time in this project, a pre-finetune
gain has **survived the finetune at both seeds**: +4.5 pt of page words rebuilt and **+2.9 pt of document answers
with no finetune at all** (job 208640, section 3(ii)), then +2.6 and +1.5 pt of answers after the finetune
(+2.1 pooled). It is also the first time in this project that the amount of page pretraining — not the content of its
dataset — has moved the answers.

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

## 2b. Arm A — two passes of page pretraining: **TRAINED, HEALTHY** (job 206620, 2026-12-26 07:32 → 2026-12-28 23:19, 63.8 GPU-h)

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

**The run finished.** It ended COMPLETED (exit 0) on 2026-12-28 at 23:19 after 2 days 15 h 48 min on one A100 =
**63.8 GPU-hours**, against 84 asked for and 63.7 projected two days earlier — one segment, no preemption, no resume.
Every line of the campaign's health list passes (`expQ/passes/armA_health_206620.txt`):

| Health line the law requires before gate 1 | Required | Measured | Verdict |
|---|---|---|---|
| Passes completed (rows seen, never bare steps) | 2 of 2 passes = 318,578 rows | 2 of 2 passes = 318,578 rows (4,978 of 4,978 steps, final epoch 2.0) | **PASS** |
| Loss points that are not a number | 0 | 0 of 527 logged points (loss, gradient norm, rate, cross-entropy, distillation all finite) | **PASS** |
| Out-of-memory events | 0 | 0 | **PASS** |
| Tracebacks | 0 | 0 | **PASS** |
| Configuration against the one-pass control's | 1 difference, 0 unexpected | `1 difference(s), 0 unexpected -> OK` (`num_train_epochs` 1 → 2, the arm's one knob) | **PASS** |
| Realised task mix equals the control's | the control's mix | equal to **0.1 pt on all five tasks** (below) | **PASS** |
| After any resume, the step counter rises | — | not applicable: one segment, no resume | **PASS** |

The task mix is the check that the longer run still drew the same training tasks in the same proportions — the
campaign changes the *number of passes* and nothing else, so a drifted mix would be an unlisted second difference:

| Training task | Two-pass arm A (% of draws) | One-pass control D (% of draws) | Configured share |
|---|---|---|---|
| Text rehearsal | 51.8 | 51.7 | .50 |
| Page rebuild (image auto-encode) | 20.7 | 20.8 | .20 |
| Describe the page | 13.7 | 13.7 | .15 |
| Find on the page | 9.1 | 9.2 | .10 |
| Page continuation | 4.6 | 4.6 | .05 |

How to re-derive it (`expQ/passes/armA_taskmix_pooled.txt`, stdlib, 0 GPU-h): take the **last** `[mm-pretrain] task
counts pid=…` line of **each** worker process in each run's own log and pool them. Arm A shows 8 worker counters
because the data loader re-creates its 4 workers at the pass boundary; the one-pass control shows 4. The shares are
draws, so they wander a few tenths around the configured share in both runs alike. The table above counts
`image_ae_over_cap` as a draw of its own (286,640 draws for arm A, 143,398 for the control); folding it back into
page rebuild instead (280,016 and 140,008 draws) reads text 53.0 / 52.9, page rebuild 18.8 / 18.9, describe
14.1 / 14.1, find 9.4 / 9.4, continuation 4.8 / 4.7 — **equal to 0.1 pt on all five tasks under either denominator**,
which is the claim.

The model written at the end — `expQ/passes/A/model`, 1.89 GB decoder + 1.84 GB compressor + 84 MB connector — has a
configuration **content-identical** to the one-pass control's model (same 8 tokens per slot, same spread slot layout,
same pixel budget, same precision), so the two can be read by the same code and paired.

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
gradient norms over the shared first pass (median 1.56 for arm A against 0.95 for the control, 6 logged points above
20 against 2, largest 127.6 against 31.7, n 248 and 278 points): both runs clip every gradient at norm 1.0
(`max_grad_norm: 1.0`), so a spike is bounded by construction. Around each of arm A's four largest spikes the logged
loss stays inside the band the run shows at that point in its schedule, with no step change: 0.768–0.957 across the
17 points surrounding each of the three spikes near epoch 0.74–0.76 (the 127.6 one included), and 0.921–1.151 around
the fourth at epoch 0.14, where the loss was still falling. **All of this is plumbing, not a result — a training loss decides
nothing here (owner's rule); the campaign's question is settled by gate 1 and gate 2, after training.**

One consequence of the single listed difference, written down so no later reader calls it an unlisted one: warm-up is
configured as a *share* of the schedule (`warmup_steps: 0.05`), so arm A warms up over about 249 steps where the
one-pass control took about 124. That is the same setting producing a longer schedule, which is exactly what "one
linear schedule over two passes" means.

**The second pass, complete (epoch 1.00 → 2.00).** The logged training loss is lower over the second pass than over
the first — mean **0.797** across its 279 logged points against **0.945** across the first pass's 248, and 0.822
against 0.953 in matched 25–35% windows. **This is not a comparison of the same rows.** Three things change between
the two passes and none of them can be separated out of these records:

1. the model has seen the rows before — the effect the campaign is asking about;
2. the one stretched learning-rate schedule has decayed across the span (2.68e-5 at 30% of pass 1, about 1.05e-5 at
   30% of pass 2, 5.7e-8 at the last point);
3. **the rows themselves differ**: the Trainer re-permutes the dataset at every epoch and the pretraining collator
   draws each row's task (text rehearsal / page rebuild / continuation / describe / find) at random, so the same
   window of the two passes holds different pages with different targets.

*(Point 3 was added by the read-only verifier of 2026-12-28, which rightly downgraded the earlier wording "lower on
the repeated rows".)* Over the whole run the average training loss is 0.8718, and the median gradient norm falls from
1.56 over the first pass to 0.77 over the second. All of it is plumbing: it says the second pass ran, with no
instability, and says nothing about the answers — which gate 1 and gate 2 measure.

Nothing is known yet about the campaign's question: a two-pass model now **exists**, but **no reading of it does** —
that is gate 1, running, and gate 2, after the finetunes.

## 3. Gate 1 — do more passes change what the slots hold? **first half IN, and it releases the gate** (job 208321)

Gate 1 is a **stop**, not a pass: the campaign only spends the 22 GPU-hours of finetunes if a second pass changed
either what the slots rebuild of a page or what they answer without a finetune. **Stop rule, written before the data:**
if *both* (i) on the gold pages and (ii) land inside ±1.2 points of the one-pass control, the campaign stops and goes
to the owner. The same stop fires if page word recall *falls* by 3 points or more with its whole interval below zero.
**Either read landing outside ±1.2 points releases the gate** — and read (i) lands at +4.5 points, so the gate is
released and read (ii) becomes a report.

Job 208321 ran both page-rebuild passes in one job on one node (homer-018, COMPLETED exit 0, 2 h 13 min = **2.23
GPU-hours**), rebuilt each page from the compressed slots alone, and was paired page by page against the one-pass
control's stored rebuild of the same pages. Health: the plumbing pass printed `pages 5 words [79, 58, 18, 22, 32]
stride {8}`, both passes wrote their full record count (360 and 100), 0 traceback, 0 out-of-memory. The nine code
checksums it printed are identical to those of job 198524, which wrote the control's files, so the two pair.

### (i) Page words rebuilt from the slots alone — **+4.5 points**, outside the band

| Judge-free reading: share of the reference page's words the slots alone rebuild (%, higher is better), paired page by page | One-pass control D (%) | Two-pass arm A (%) | Arm A − control (pt, + = more of the page kept) | 95% interval (pt) | Pages better / worse | Sign test p |
|---|---|---|---|---|---|---|
| **All three sources (n = 360 gold document pages)** | **74.9** | **79.4** | **+4.5** | **[+2.3, +6.7]** | **210 / 88** | **1.2e-12** |
| Infographics (n = 120) | 60.5 | 65.9 | +5.4 | [+1.1, +9.8] | 85 / 28 | 7.3e-08 |
| Scanned document pages (n = 120) | 79.3 | 83.6 | +4.3 | [+0.4, +8.2] | 73 / 35 | 3.3e-04 |
| Slides (n = 120) | 84.8 | 88.8 | +3.9 | [+1.1, +6.8] | 52 / 25 | 2.8e-03 |
| Pages whose own answer string appears in the rebuilt text (count of 360, higher better) | 208 | 225 | +17 pages | — | — | — |

Null control run on the same code in the same minute: the control's file paired **against itself** gives exactly
**+0.000 pt** on every row, 0 pages better and 0 worse — so the +4.5 is not an artefact of the pairing script
(`expQ/passes/gate1/gate1_null_DvsD.txt`).

### (i-bis) The same, on 100 dense pages no stage 2 ever trained on — **+12.7 points**

| Share of the reference page's words rebuilt (%, higher better), paired page by page | One-pass control D (%) | Two-pass arm A (%) | Difference (pt) | 95% interval (pt) | Pages better / worse | Sign test p |
|---|---|---|---|---|---|---|
| Held-out dense PDF pages (n = 100, `slotcheck_dense100_heldout`) | 69.9 | 82.6 | **+12.7** | [+8.9, +16.6] | 87 / 13 | 1.3e-14 |

These 100 pages are outside the 159,353 rows the stage 2 trains on, and they gain too — which argues against the
second pass simply storing the pages it now sees twice. It does not settle the matter: this is a **page-rebuild**
reading, not an answer reading, and the proper control (the same number of optimizer steps on NEW pages) has not
been run — it is one of the two open questions in `campaign_passes/BLOCKED.md`. No test compares this +12.7 with
the +4.5 on the gold pages either: different page sets, different baselines.

### Numbers and names kept **together with what they refer to** — reported, deciding nothing

Same files, same 360 pages, scored by `scripts/evalcheck/binding.py` (the gate-0 instrument). "In order" = the value
is rebuilt **and** its nearest neighbour on each side of the reference page is still beside it — the reading that
catches two table cells swapped inside one row.

| Reading (%, higher is better), paired per page | One-pass control D (%) | Two-pass arm A (%) | Difference (pt) | 95% interval (pt) | Pages |
|---|---|---|---|---|---|
| Numbers rebuilt at all | 73.9 | 77.4 | +3.5 | [+0.8, +6.2] | 336 |
| Numbers rebuilt with at least half their label words beside them | 63.5 | 70.1 | +6.7 | [+4.0, +9.4] | 336 |
| **Numbers with both neighbours in order** | **44.9** | **52.8** | **+7.9** | **[+5.4, +10.4]** | 330 |
| Capitalised names rebuilt at all | 81.5 | 85.6 | +4.1 | [+2.0, +6.3] | 353 |
| Capitalised names with both neighbours in order | 61.3 | 67.5 | +6.2 | [+4.2, +8.3] | 350 |

Floors (the same score after the rebuilt text's own values are shuffled among their places, lower is better) stay far
below both models on every row: numbers in order 7.1% for the control and 7.7% for arm A, names in order 9.8% and
10.5% — so what moved is binding, not a larger bag of loose values. (Word recall reads 75.4 / 79.8% in this table
against 74.9 / 79.4% above because this instrument scores only the 336 pages that carry at least one number.)

For scale, and deciding nothing (this law lists the binding readings as "reported"): the same instrument, the same
330 pages and the same code read **+5.9 pt [+2.8, +9.1]** for the step that *replaced* the stage-2 training set
wholesale — the previous campaign's set 39.0% → the first-shot set shown once 44.9% (job 206311, gate 0) — and
**+7.9 pt [+5.4, +10.4]** for the step that shows **that same first-shot set twice instead of once** (44.9% →
52.8%). **These two numbers are not a comparison of two recipes.** They are two consecutive steps of one chain,
measured from different baselines, they share the 44.9% point, their 95% intervals overlap over most of their
width, and no test was run between the two differences. What they support is only this: a second pass over the
rows the stage 2 already has moves this reading by an amount of the same ORDER as changing the dataset did. Which
of the two is larger is not established here, and this campaign is not designed to establish it.

### (ii) Answers with no finetune at all — the report is IN: **+2.9 points on documents before any finetune**

Job 208640, COMPLETED 0:0 in 1 h 31 min on homer-011 = **1.52 GPU-hours**, 3 of 3 sets `rc=0`. It reads the
two-pass stage-2 model (`expQ/passes/A/model`) with **no finetune at all**, on the same three sets in the same
order as the one-pass control's stored read (job 201221, `expQ/qgen/D_s2/eval/`). The two reads pair: the six
eval-code checksums printed by the two logs are identical line for line, and the slot count is identical to the
unit (documents 646,042 slots over 6,000 pages = **107.67 per page** in both files; photographs 79,322 over 1,500
= **52.88** in both), so none of the difference below is bought with more slots.

| Judge accuracy (%, higher is better), stage-2 model with NO finetune, paired question by question | n (questions) | One pass, control D (%) | Two passes, arm A (%) | Difference (pt) | 95% interval (pt) | Won / lost | McNemar p | Uncompressed decoder, same questions (%) | Gap to it, two passes (pt) | Slots per page (8 tokens per slot) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Document questions** `mm_docqa_1500_1m` | 1,500 | 60.3 | **63.3** | **+2.9** | [+0.7, +5.0] | 161 / 117 | 0.010 | 82.4 | 19.1 | 107.67 |
| Photographs `mm_naturalqa_1500` | 1,500 | 61.5 | 61.6 | +0.1 | [−1.6, +1.9] | 91 / 89 | 0.941 | 70.7 | 9.1 | 52.88 |
| Single-passage text `text_mrqa_ood_1500` | 1,500 | 68.0 | 68.1 | +0.1 | [−1.6, +1.8] | 94 / 93 | 1.000 | 80.7 | 12.6 | text rows, no page image |

Per document source, reported and deciding nothing: scanned document pages **+6.2 pt** [+1.8, +10.4] (p 0.006),
slides **+1.8** [−1.2, +5.0] (p 0.314), infographics **+0.8** [−3.0, +4.6] (p 0.760). Evidence
`expQ/passes/gate1ii_nofinetune_A_minus_D.txt`; health `expQ/passes/gate1ii_read_health_208640.txt` — every record
judged, `judge_unparseable` 0 in all three files, 0 traceback / out-of-memory / CUDA error in the 369 KB log,
longest answer 1,249 / 1,962 / 2,534 chars with 0.07 / 0.07 / 0.27% of answers over 1,200 chars (bar ≤ 5%), judge
prompt `rubric` and model `Qwen/Qwen3-8B` on all three.

**What it says, and what it does not.** A second pass over the same page rows already answers document questions
better **before any finetune touches the model**, by +2.9 pt on the 1,500 gating questions, while photographs and
single-passage text do not move (+0.1 pt each, both intervals straddling 0). After the question finetune the same
arm-minus-control contrast on those same 1,500 questions is **+3.4 pt** pooled over the two seeds (section 5), and
on the deciding 5,000 questions **+2.1 pt** (section 4). **No test was run between the before-finetune and the
after-finetune difference** — they are different model pairs — so nothing here says one is larger than the other.
What it does say is that the head start did not vanish: the earlier first-shot arm led by +2.3 pt before its
finetune and ended at −0.9 / 0.0 pt after it (`docs/firstshot_dataset.md`), and this one did not.

This read could no longer stop or release anything: the law turned it into a report once gate 1(i) released the
finetunes (`CAMPAIGN.md`, gate 1). It cost 1.52 GPU-hours.

### What gate 1 does and does not establish

It establishes, on 460 pages and with a null control at exactly zero, that **a second pass over the same page rows
makes the compressed slots hold substantially more of a page**, on evaluation pages and three times more so on pages
the training never saw. It establishes **nothing about answers**. This project has already watched a +2.3-point
stage-2 head start turn into −0.9 / 0.0 points after the question finetune (`docs/firstshot_dataset.md`), and the law
of this campaign names that as the trap to avoid: a pre-finetune read may stop the campaign early, it never decides
it. Gate 2 decides.

## 4. Gate 2 — do more passes change the answers? **YES on documents at both seeds: +2.1 pt pooled** (jobs 208419, 208456, 208587, 208588; guards in section 5)

**State, 2026-12-29 17:40.** Gate 1 released the finetunes, and both seeds were trained side by side — they do not
depend on each other, and the campaign's law allows two trainings at once, which saved about 11 hours of wall clock.
Each one takes the two-pass stage-2 model (`expQ/passes/A/model`, job 206620) through the control's own finetune
recipe, unchanged except for that start model: 28,000 rows = 437 optimizer steps = 1 epoch, batch 1 ×
accumulation 64, learning rate 2e-5, bf16, 1,003,520 pixels.

| Finetune of the two-pass model | Job | Seed | State | Rows seen | GPU-hours | Pairs against |
|---|---|---|---|---|---|---|
| Arm A, seed 42 | 208419 | 42 | **COMPLETED 0:0**, 11 h 10 min on homer-010 | 27,968 of 28,000 = 1.0 epoch | 11.2 | `expQ/firstshot/ft_D_s42` (read .665) |
| Arm A, seed 43 | 208456 | 43 | **COMPLETED 0:0**, 10 h 59 min on homer-018 | 27,968 of 28,000 = 1.0 epoch | 11.0 | `expQ/firstshot/ft_D_s43` (read .668) |

**Both seeds pass every line of the law's finetune health list** (`expQ/passes/ft_A_s42_health_208419.txt`,
`expQ/passes/ft_A_s43_health_208456.txt`): 437 of 437 optimizer steps, final epoch exactly 1.0; config check
**3 differences, 0 unexpected**, exactly what the law requires of a full finetune and no fourth; 0 NaN and 0 inf in
the 43 logged loss points; 0 matches for traceback, out-of-memory or CUDA error in either log; gradient norm never
zero; one segment each, no resume; both models written.

Training loss beside the control's — **health only, and it decides nothing** (the owner's rule: a loss is not a task
score). Both runs log at the same steps and the same learning rates:

| Training loss (lower is better; health only, NOT a result) | Arm A, two-pass start | One-pass control | Difference |
|---|---|---|---|
| Mean of the last 10 logged points, seed 42 | 0.3651 | 0.3848 | −0.0196 |
| Final `train_loss` over the epoch, seed 42 | 0.3814 | 0.4061 | −0.0247 |
| Mean of the last 10 logged points, seed 43 | 0.3713 | 0.3892 | −0.0179 |
| Final `train_loss` over the epoch, seed 43 | 0.3779 | 0.4046 | −0.0267 |

Before the full runs, the 20-step plumbing smoke of this exact recipe came back clean (job 208399: 20 of 20 steps,
config check 4 differences and 0 unexpected — the three the law expects plus the smoke's own step cap — loss
0.482 → 0.468, exit 0, 0.59 GPU-hours).

### The deciding read, seed 42 — **+2.6 points on the 5,000 document questions** (job 208587, 1.40 GPU-h)

Judge accuracy (%, higher is better) on `eval_data/mm_docqa_5000_bal_1m`, every question answered from compressed
slots only, paired question by question against the one-pass control finetune of the **same seed**
(`expQ/passes/gate2_s42_A_minus_D_5000.txt`, `gate2_s42_splits.txt`):

| Questions (n), 5,000-question document test | Two passes, seed 42 (%) | One pass, seed 42 (%) | Difference (pt) | Paired SE (pt) | 95% interval (pt) | Won / lost | Uncompressed decoder (%) | Gap to it (pt) |
|---|---|---|---|---|---|---|---|---|
| **All questions (n = 5,000)** | **69.1** | **66.5** | **+2.6** | 0.53 | **[+1.6, +3.8]** | 424 / 292 | 81.7 | 12.6 |
| Older questions: gating + held-out (n = 1,865) | 67.6 | 63.3 | +4.3 | 0.90 | [+2.6, +6.1] | 184 / 103 | — | — |
| New questions (n = 3,135) | 70.0 | 68.4 | +1.6 | 0.66 | [+0.3, +2.9] | 240 / 189 | — | — |
| of which the 1,500 gating questions | 68.2 | 64.1 | +4.1 | 0.98 | [+2.2, +6.1] | 140 / 78 | 82.4 | 14.2 |
| of which the 365 held-out questions | 65.2 | 60.0 | +5.2 | 2.26 | [+0.8, +9.6] | 44 / 25 | — | — |
| Infographics (n = 1,667) | 54.9 | 49.4 | +5.5 | 1.05 | [+3.5, +7.6] | 201 / 109 | 71.1 | 16.3 |
| Scanned document pages (n = 1,666) | 75.8 | 74.4 | +1.4 | 0.92 | [−0.4, +3.2] | 129 / 105 | 88.5 | 12.7 |
| Slides (n = 1,667) | 76.7 | 75.7 | +1.0 | 0.79 | [−0.6, +2.5] | 94 / 78 | 85.4 | 8.7 |

Compression is held constant: both reads used **2,141,991 slots over the same 20,000 pages = 107.10 slots per page**
at **8 tokens per slot**, identical to the decimal, so none of the gain is bought with more slots.

How to read it, and what it does **not** yet say:

- **It is one seed of the two the bar is written on.** Pass = the pooled difference over 10,000 question-seed pairs
  is ≥ +1.0 pt with both seeds above 0. Seed 43's read (job 208588) started at 15:58.
- **It is outside seed noise, measured on these same models.** Two finetunes of the one-pass recipe differing only in
  seed sit **+0.4 pt** apart on this set [−0.6, +1.3]; +2.6 pt is five times that distance, with McNemar p < 0.001.
- **Old questions gain more than new ones** (+4.3 vs +1.6 pt), as the project rule of 2026-12-28 asks to be shown
  side by side. Both halves are positive and both intervals exclude 0, so the result does not rest on one half.
- **Per-source rows report and never decide** (one source was measured swinging 1.8 pt between seeds).
- The read passes health on every line (`expQ/passes/gate2_s42_read_health_208587.txt`): 5,000 of 5,000 judged,
  0 unparseable, 0 `exceeds`, longest answer 1,037 characters against a 512-token cap, the six eval-code checksums
  equal to the control read's line for line.

### The deciding read, seed 43 — **+1.5 points on the same 5,000 questions** (job 208588, 1.42 GPU-h)

Same set, same launcher, same cap, same exclusions; the only thing that changes is the finetune seed
(`expQ/passes/gate2_s43_A_minus_D_5000.txt`, `gate2_s43_splits.txt`):

| Questions (n), 5,000-question document test | Two passes, seed 43 (%) | One pass, seed 43 (%) | Difference (pt) | Paired SE (pt) | 95% interval (pt) | Won / lost | Uncompressed decoder (%) | Gap to it (pt) |
|---|---|---|---|---|---|---|---|---|
| **All questions (n = 5,000)** | **68.4** | **66.8** | **+1.5** | 0.55 | **[+0.5, +2.6]** | 420 / 344 | 81.7 | 13.3 |
| Older questions: gating + held-out (n = 1,865) | 66.4 | 63.8 | +2.6 | 0.94 | [+0.8, +4.5] | 178 / 129 | — | — |
| New questions (n = 3,135) | 69.5 | 68.7 | +0.9 | 0.68 | [−0.5, +2.3] | 242 / 215 | — | — |
| of which the 1,500 gating questions | 67.3 | 64.6 | +2.7 | 1.03 | [+0.8, +4.7] | 140 / 99 | — | — |
| of which the 365 held-out questions | 62.5 | 60.3 | +2.2 | 2.26 | [−2.2, +6.6] | 38 / 30 | — | — |
| Infographics (n = 1,667) | 52.5 | 51.2 | +1.4 | 1.07 | [−0.7, +3.5] | 172 / 149 | 71.1 | 18.6 |
| Scanned document pages (n = 1,666) | 76.1 | 73.8 | +2.3 | 0.99 | [+0.4, +4.3] | 156 / 117 | 88.5 | 12.4 |
| Slides (n = 1,667) | 76.4 | 75.6 | +0.8 | 0.82 | [−0.7, +2.4] | 92 / 78 | 85.4 | 8.9 |

Health passes on every line (`expQ/passes/gate2_s43_read_health_208588.txt`): COMPLETED 0:0 in 1 h 25 min,
5,000 of 5,000 judged, 0 unparseable, 0 `exceeds` / traceback / out-of-memory, longest answer 1,202 characters
(1 of 5,000 over 1,200 = 0.02%, bar 5%), the six eval-code checksums equal to the control read 206773's line for
line, and the same 107.10 slots per page.

The two seeds agree on the direction and differ in size (+2.6 and +1.5 pt), and **which source carries the gain
changes between them** — infographics at seed 42 (+5.5 pt), scanned pages at seed 43 (+2.3 pt). That is why the law
makes per-source rows report-only: this set was measured letting one source swing 1.8 pt between two seeds of one
recipe.

### The pooled number the bar is read against — **+2.1 points**, both seeds positive

The two seeds' judged files are concatenated with each question id tagged by its seed, so the comparison is
10,000 question-seed pairs, each against its own control (`expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
`gate2_pooled_splits.txt`; the same split script reproduces the recorded seed-42 numbers exactly as its
known-positive control):

| Judge accuracy (%, higher is better), both seeds pooled | Two passes (%) | One pass (%) | Difference (pt) | Paired SE (pt) | 95% interval (pt) | Won / lost | Exact McNemar p |
|---|---|---|---|---|---|---|---|
| **All questions (n = 10,000 question-seed pairs) — DECIDES** | **68.7** | **66.7** | **+2.1** | 0.38 | **[+1.4, +2.8]** | 844 / 636 | < 0.001 |
| Older questions: gating + held-out (n = 3,730) | 67.0 | 63.5 | +3.5 | 0.65 | [+2.2, +4.7] | 362 / 232 | — |
| New questions (n = 6,270) | 69.8 | 68.5 | +1.2 | 0.47 | [+0.3, +2.1] | 482 / 404 | — |
| of which the 1,500 gating questions × 2 seeds (n = 3,000) | 67.8 | 64.3 | +3.4 | 0.71 | [+2.0, +4.8] | 280 / 177 | — |
| of which the 365 held-out questions × 2 seeds (n = 730) | 63.8 | 60.1 | +3.7 | 1.60 | [+0.6, +6.7] | 82 / 55 | — |
| Infographics (n = 3,334) | 53.7 | 50.3 | +3.5 | 0.75 | [+2.0, +5.0] | 373 / 258 | < 0.001 |
| Scanned document pages (n = 3,332) | 76.0 | 74.1 | +1.9 | 0.68 | [+0.6, +3.2] | 285 / 222 | 0.006 |
| Slides (n = 3,334) | 76.5 | 75.6 | +0.9 | 0.55 | [−0.2, +2.0] | 186 / 156 | 0.117 |

**Against the bar.** The owner's bar (2026-12-28) is pooled **≥ +1.0 pt** with **both seeds above 0**: measured
**+2.1 pt** with seeds **+2.6** and **+1.5** → the documents side is **cleared**. Read against the **+2.0-pt** bar
this law carried from 2026-12-24 to 2026-12-28, which the owner asked to see beside it: **+2.08 pt also clears it,
but only just** — the margin there is a tenth of a point, so the +2-pt reading is a pass that a single seed's luck
could have taken away, while the +1-pt bar it is actually judged on is cleared by 1.1 pt. Under the earlier
"+3 pt at both seeds" bar used before the 5,000-question set existed, read on the 1,500 gating questions alone
(+4.1 and +2.7 pt), it would **not** have passed at seed 43.

**Both halves of the question set move the same way** (the project rule of 2026-12-28): older questions +3.5 pt
[+2.2, +4.7] and new questions +1.2 pt [+0.3, +2.1], both positive and both intervals above 0. The gain is about
three times larger on the older questions, which are the ones every earlier campaign of this project tuned its
reading on; the new questions, which no campaign has ever looked at, still gain.

**The guard reads that complete gate 2:** seed 42's six house sets are **in and all clear** (job 208589,
section 5); seed 43's are **reading** (job 208600). **A guard losing ≥ 1 pt with its interval wholly below 0 fails
gate 2 whatever the documents say.**

Reference points already on disk, for the reader's bearings — judge accuracy (%, higher is better) on documents:

| Model | 1,500 gating document questions (%) | 5,000 document questions (%) | Tokens per slot | Slots per page |
|---|---|---|---|---|
| Uncompressed decoder (no compression at all) | 82.4 | 81.7 | — | — |
| One-pass stage 2 + finetune, seed 42 (`ft_D_s42`) | 64.1 | **66.5** (job 206673) | 8 | 107.1 |
| One-pass stage 2 + finetune, seed 43 (`ft_D_s43`) | 64.6 | **66.8** (job 206773) | 8 | 107.1 |
| **Two-pass stage 2 + finetune, seed 42 (`ft_A_s42`)** | **68.2** | **69.1** (job 208587) | 8 | 107.1 |
| **Two-pass stage 2 + finetune, seed 43 (`ft_A_s43`)** | **67.3** | **68.4** (job 208588) | 8 | 107.1 |
| One-pass stage 2, read with no finetune at all | 60.3 | — | 8 | 107.1 |

The compression column is recomputed, not carried over: on the deciding set every one of the 5,000 questions holds
exactly 4 pages, and **all four reads — the two controls and the two-pass arm at both seeds** — each used
2,141,991 slots over those 20,000 pages = **107.10 slots per page** (mean 428.4 slots per question, min 168,
max 488), at `compr_rate` 8 tokens per slot (`expQ/passes/armC_slots_per_page.txt`,
`gate2_s42_read_health_208587.txt`, `gate2_s43_read_health_208588.txt`; identical to the decimal, 0 GPU-h).

The gap to the uncompressed decoder is **17.1 to 18.3 pt** on the 1,500 gating questions and **14.8 to 15.2 pt** on
the 5,000 for the one-pass controls; the two-pass finetunes narrow it to **12.6 pt** (seed 42) and **13.3 pt**
(seed 43) on the 5,000, i.e. **13.0 pt pooled** against 15.0 pt before. The owner's "good enough" bar is within 2 pt
at 8 tokens per slot or fewer, so compression is still far from it on documents — a second pass closes about an
eighth of that distance, measured at both seeds.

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

---

## 5. Gate 2's guards — **both seeds read, not one of the six other test sets loses** (jobs 208589 + 208600, 1.76 + 1.77 GPU-h)

Why this section exists: documents are what the campaign asks about, but the law only calls gate 2 a pass if the
same model has not paid for its document gain somewhere else. So the two-pass finetune is read on the **six house
test sets the one-pass control finetune was read on**, one job per seed, in the same order, with the same launcher,
answer cap (512 tokens), pixel budget and node exclusions. Three of them are the law's named **guards** — one per
modality: photographs, single-passage text, and multi-paragraph text. **A guard losing ≥ 1 point with its 95%
interval wholly below 0 fails gate 2 whatever the documents say.**

### The guard rule, read the way the law reads it — per seed

| Judge accuracy (%, higher is better), two passes − one pass, paired question by question against the control finetune of the SAME seed | Role | n (questions, per seed) | Seed 42 difference (pt) | Seed 42 95% interval (pt) | Seed 43 difference (pt) | Seed 43 95% interval (pt) | Rule fires? |
|---|---|---|---|---|---|---|---|
| Photographs `mm_naturalqa_1500` | **GUARD** (images) | 1,500 | **+0.4** | [−1.3, +2.1] | **−0.4** | [−2.3, +1.5] | no |
| Single-passage text `text_mrqa_ood_1500` | **GUARD** (text) | 1,500 | **+0.9** | [−0.7, +2.6] | **+1.5** | [−0.1, +3.2] | no |
| Multi-paragraph text, HotpotQA at 10 paragraphs | **GUARD** (mixed / long text) | 1,500 | **+3.7** | [+2.0, +5.6] | **+2.1** | [+0.4, +3.8] | no |
| House documents `mm_docqa_1500_1m` | report | 1,500 | +4.1 | [+2.3, +6.1] | +2.7 | [+0.7, +4.7] | — |
| Held-out documents `heldout_docs_1m` | report | 365 | +5.2 | [+0.8, +9.6] | +2.2 | [−1.9, +6.6] | — |
| Held-out charts `heldout_charts_1m` | report | 500 | +3.2 | [+0.6, +5.8] | +1.2 | [−1.6, +4.4] | — |

**Verdict: the guard rule does not fire at either seed, so gate 2's guard half PASSES.** Eleven of the twelve
whole-set numbers are positive. The one negative is photographs at seed 43, **−0.4 pt**: the rule needs a loss of
at least 1 pt *and* an interval wholly below 0, and this is neither (the interval runs from −2.3 to +1.5, and the
exact McNemar test gives p = 0.72 on 92 won / 98 lost — the two models are not shown to differ on that set).

### The same six sets pooled over the two seeds — reported, deciding nothing

The law reads the guard rule per seed. Pooling the two seeds (each seed against its own control, 2 × n paired
differences) is reported here only because it is the sharper measurement of the same quantity:

| Judge accuracy (%, higher is better), both seeds pooled | n (question-seed pairs) | Two passes (%) | One pass (%) | Difference (pt) | 95% interval (pt) | Won / lost | Exact McNemar p |
|---|---|---|---|---|---|---|---|
| Photographs `mm_naturalqa_1500` (**GUARD**, images) | 3,000 | 68.6 | 68.6 | **+0.0** | [−1.2, +1.2] | 180 / 180 | 1.000 |
| Single-passage text `text_mrqa_ood_1500` (**GUARD**, text) | 3,000 | 72.6 | 71.3 | **+1.2** | [−0.0, +2.4] | 189 / 152 | 0.051 |
| Multi-paragraph text, HotpotQA at 10 paragraphs (**GUARD**) | 3,000 | 61.1 | 58.1 | **+2.9** | [+1.7, +4.2] | 234 / 146 | < 0.001 |
| House documents `mm_docqa_1500_1m` | 3,000 | 67.8 | 64.3 | +3.4 | [+2.0, +4.9] | 280 / 177 | < 0.001 |
| Held-out documents `heldout_docs_1m` | 730 | 63.8 | 60.1 | +3.7 | [+0.5, +6.7] | 82 / 55 | 0.026 |
| Held-out charts `heldout_charts_1m` | 1,000 | 38.5 | 36.3 | +2.2 | [+0.3, +4.2] | 62 / 40 | 0.037 |

Photographs land at **exactly zero** with 180 questions won and 180 lost — the cleanest possible reading of "a
second pass of page pretraining neither helps nor hurts photograph questions". Both text guards are positive.

**The guard that mattered.** In the earlier first-shot campaign — the one that changed the *content* of the stage-2
dataset — multi-paragraph text at 10 paragraphs lost **2.5 and 2.4 pt** at the two seeds with its interval wholly
below 0, the exact shape of a guard failure. Running the *same* dataset twice instead gives **+3.7 pt** (seed 42)
and **+2.1 pt** (seed 43), **+2.9 pt** pooled, with the bridge sub-kind up at both seeds. More practice on page
pretraining did not cost the model its multi-passage text reading; it helped it.

**Health of the two reads** (`gate2_s42_guards_read_health_208589.txt`, `gate2_s43_guards_read_health_208600.txt`):
six of six sets finished `rc=0` in each job, every record carries a judge verdict, `unparseable` 0 in all twelve
files, 0 `exceeds` / traceback / out-of-memory / CUDA error in either log (569 KB and 567 KB), longest answer 2,262
(seed 42) and 1,917 (seed 43) characters with **0.07%** and **0.13%** of answers over 1,200 characters against a
≤ 5% bar, judge prompt `rubric` and judge model `Qwen/Qwen3-8B` on all twelve files. **Pairing**: the six
eval-code checksums each job printed are identical line for line to those of the control read that wrote the files
it is paired against (199747 for seed 42, 199748 for seed 43); the two the launcher does not print
(`scripts/paired_judge.py` b1b5135d, `pisco/mm_collator.py` 5a8bb256) are at their recorded values with a clean
working tree.

Evidence: `expQ/passes/gate2_s42_guards_A_minus_D.txt` and `gate2_s43_guards_A_minus_D.txt` (the twelve paired
tables with every sub-row), `gate2_pooled_guards_A_minus_D.txt` (the pooled table, pooled copies under
`expQ/passes/pool_guards/`), the two health files, read logs `expQ/longdoc/eval_seq_208589.out` and
`eval_seq_208600.out`, answers under `expQ/passes/ft_A_s4{2,3}/eval/`, control answers under
`expQ/firstshot/ft_D_s4{2,3}/eval/`.

---

## 6. The campaign's answer, and what it does not say

**Gate 2 is complete and PASSED for BOTH arms** — two passes (arm A) and four passes (arm B), each against the
one-pass recipe in production, each at two finetune seeds:

| Gate 2, the law's three conditions | Bar | Two passes (arm A) | Four passes (arm B) |
|---|---|---|---|
| Documents, 5,000 questions, pooled over the two seeds (judge accuracy, pt) | ≥ +1.0 pt pooled **and** both seeds above 0 | **+2.08** [+1.37, +2.83]; seeds +2.64 / +1.52 → **PASS** | **+2.89** [+2.13, +3.65]; seeds +3.04 / +2.74 → **PASS** |
| Guards, six house sets at each seed (judge accuracy, pt) | no set loses ≥ 1 pt with its interval wholly below 0 | worst whole-set −0.4 [−2.3, +1.5] (photographs, seed 43) → **PASS** | worst whole-set −0.1 [−1.8, +1.7] (photographs, seed 42) → **PASS** |
| Compression unchanged | 8 tokens per slot | **107.10 slots per page** in every read → **PASS** | **107.10 slots per page** in every read → **PASS** |

Both readings also clear the **+2.0-pt** bar the law carried until 2026-12-28, which the owner asked to see beside
the +1.0-pt one.

**The ladder, which is the campaign's real answer** (judge accuracy on the 5,000 document questions, pooled over
the two finetune seeds, paired per question, same compression throughout):

| page pretraining | judge accuracy (%, 10,000 question-seed pairs) | vs one pass (pt) | added by the previous step (pt) | gap to the uncompressed decoder (pt, lower better) |
|---|---|---|---|---|
| **one pass** (production today) | 66.66 | — | — | 15.0 |
| **two passes** | 68.74 | **+2.08** [+1.37, +2.83] | +2.08 | 13.0 |
| **four passes** (continued from the two-pass model) | 69.55 | **+2.89** [+2.13, +3.65] | **+0.81** [+0.10, +1.52], p 0.028 | 12.1 |
| uncompressed decoder, same questions | 81.7 | — | — | 0 |

**What this says about the project's question.** Of everything tried on stage 2 so far, this is the first change
that moves document answers after the finetune: changing the *content* of the stage-2 dataset gave −0.9 / 0.0 pt
(campaign `firstshot`) and adding detail questions plus value targets gave +2.6 / +0.7 pt against a +3-pt bar
(campaign `qv`). Showing the **same** dataset a **second** time gives **+2.1 pt pooled with both seeds positive
and no guard lost**. The amount of page pretraining, not the content of its dataset, is the lever that moved.
Doubling the length again adds **+0.8 pt** — real by the paired test, inside the noise band, and with no bar of
its own in this law — so the curve flattens: the second pass buys most of what is there to buy.

**What it does not say.**
- It does not separate *"more practice on these pages"* from *"memorising these pages"* at the level of answers.
  The page-rebuild read argues against memorisation (+12.7 pt on 100 dense pages no stage 2 ever saw), but the
  proper control is the same number of steps on NEW pages. The owner's words on 2026-12-30 were *"wait for the new
  pages"*: that control is its own campaign, and the page set it needs still has to be built.
- It does not settle a clean 1 / 2 / 4 ladder. Arm B **continues** arm A's trained model, so it restarts the
  linear learning-rate schedule — a second difference from arm A beside the two extra passes. The fresh four-pass
  run that would remove it was costed at 160 GPU-hours and refused at the owner checkpoint.
- It does not make either recipe an adopted default. The page pretraining itself is run **once per side**: the
  result is a candidate recipe awaiting one repeat (≈ 64 GPU-hours for a second-seed stage-2 run plus ≈ 22 for its
  two finetunes), which this campaign may not fund.
- It does not reach "good enough". The owner's bar is within 2 pt of the uncompressed decoder on documents; four
  passes still sit **12.1 pt** under it.

**Spend: 200.6 GPU-hours of the 210 the owner budgeted** (200 until 2026-12-30, raised by him that day), over 28
finished cells — 63.8 of them the two-pass training and 64.05 the four-pass continuation, so the two trainings
alone are nearly two thirds of the campaign.

---

## 7. Arm B — four passes: **TRAINED, HEALTHY, gate 1 PASSED in both halves** (gate 2 is section 8, and it PASSED) (jobs 208752 + 211464 + 211629, 68.0 GPU-h)

**What the owner decided.** Two answers, both on 2026-12-30, both recorded in `campaign_passes/CAMPAIGN.md`:

| His question | His answer (verbatim) | What it means |
|---|---|---|
| Four passes — run it, and in which form? | *"run four passes, take your recommendation"* | the recommended form **B1**: two more passes **continued** from the trained two-pass model, ≤ 96 GPU-hours, inside the budget |
| Open the new-pages control next, before or after? | *"raise the budget to 210, wait for the new pages"* | the campaign's budget goes **200 → 210 GPU-hours**; the new-pages control waits until after arm B |

**What ran, and how it ended.** `scripts/passes/pt_passes.sbatch cont 2` — the same first-shot stage-2 recipe, the
same 159,353 rows, the same seed, started from the trained two-pass model `expQ/passes/A/model` and run for **two
more passes**, so **four in total**. Three cells were submitted as one chain, each held until the one before it
succeeded; all three are now finished:

| Cell | Job | What it checks or does | Cost | Outcome |
|---|---|---|---|---|
| Config check (CPU) | 208750 | the recipe differs from the one-pass control's in **exactly 2 fields**, both allowed: number of passes 1 → 2 and the start model | **0 GPU-h** (58 s) | **PASSED**: 2 differences, 0 unexpected |
| 20-step smoke | 208751 | plumbing only: the continued run starts, steps and writes no NaN | **0.43 GPU-h** | **PASSED**: 20 / 20 steps, loss 0.7872, 0 NaN |
| The training | 208752 | 4,978 optimizer steps = **318,578 rows = 2 more passes** (overall pass 4 of 4), one A100 | **64.05 GPU-h** (2 d 16 h wall) | **COMPLETED 0:0**, one single segment, **restart 0** |

**Health of the training, line by line** (`expQ/passes/pt_passes_208752.out`, 7,105 lines;
`expQ/passes/B/checkpoint-4978/trainer_state.json`): 4,978 / 4,978 optimizer steps, final epoch exactly 2.0,
reported `train_loss` 0.7574; **0 NaN and 0 inf among 527 logged loss points** (range 0.6061–0.9369, last-10 mean
0.7462, largest gradient norm 18.91); 0 traceback, 0 out-of-memory, 0 CUDA error; config check **2 differences /
0 unexpected**; the task-mix line on all four data workers reproduces the control's mix (text 53 %, image
autoencoding 20.5 %, describe 14.2 %, find 9.4 %, image continuation 4.9 %); the model is written to
`expQ/passes/B/model`. **This is health only — it says nothing about whether four passes answer better.**

**Training loss per pass over the rows — reported, deciding nothing** (`expQ/passes/armB_curve_vs_armA_final.txt`;
the owner's rule is that a training loss alone decides nothing). Mean training loss over each whole pass of the
159,353 rows: pass 1 **0.9446**, pass 2 **0.7993** (arm A), pass 3 **0.7793**, pass 4 **0.7353** (arm B). The fall
from pass 2 to pass 3 is −0.020 and from pass 3 to pass 4 −0.044; arm B's learning-rate schedule restarts at pass 3,
so these are not comparable rungs of one curve.

**Why this form, and the one thing it cannot settle.** The clean version of the experiment (train four passes from
scratch, one learning-rate schedule) costs 160 GPU-hours and would have needed the budget raised to about 265; the
continued version costs 96 and is the recipe anyone would actually run. The price of the cheaper form is **one extra
difference**: the linear learning-rate schedule restarts when training resumes from the two-pass model. So a **win**
at four passes will be unambiguous, while a **null** would be ambiguous between "four passes stop helping" and
"restarting the schedule hurt" — and will be written that way.

**Is it worth it?** The step from one pass to two bought +2.1 pt for 32 GPU-hours of extra training. If two more
passes follow the usual diminishing return and are worth about +1 pt, the deciding test passes them only half the
time (measured: a true +3 pt passes 100% of the time, +2 pt 99%, +1.5 pt 88%, +1 pt 50%, +0.5 pt 12%). It is a real
bet, which is why the law put it behind the owner.

### Gate 1(i) for arm B — the page rebuild is **IN, and it releases the gate** (job 211464, 2.16 GPU-h, 2 h 10 min on homer-012)

One job rebuilt the same 360 gold document pages and the same 100 held-out dense PDF pages from the four-pass
model's slots, with the same launcher, the same pixel budget and the same excluded nodes as arm A's job 208321 —
all ten code checksums the launcher prints are identical to that job's, line for line, so the files pair. Health:
360 and 100 records written, the 5-page plumbing pass printing stride 8 and non-empty text, exit code 0.

The numbers below are the **share of the reference page's words that the model rebuilds from its slots alone**
(%, higher is better; the reference is the uncompressed model's own transcription of the page), paired page by
page. Every model here compresses the page to the same size: **8 tokens per slot**, about 107 slots per page.

| Pages (n) | 1 pass (%) | 2 passes (%) | 4 passes (%) | 4 − 2 passes (pt) | 95% CI (pt) | better / worse | sign p |
|---|---|---|---|---|---|---|---|
| **360 gold document pages — the deciding half** | 74.9 | 79.4 | **82.2** | **+2.8** | [+1.0, +4.6] | 188 / 98 | 1.1e-07 |
| 120 infographics | 60.5 | 65.9 | 69.8 | +3.9 | [+0.1, +7.8] | 64 / 50 | 0.22 |
| 120 scanned pages | 79.3 | 83.6 | 87.0 | +3.5 | [+0.6, +6.5] | 78 / 30 | 4.3e-06 |
| 120 slides | 84.8 | 88.8 | 89.8 | +1.0 | [−0.1, +2.3] | 46 / 18 | 0.00062 |
| 100 dense PDF pages no stage 2 ever saw — reported only | 69.9 | 82.6 | 83.0 | +0.4 | [−2.7, +3.1] | 70 / 29 | 4.6e-05 |

Against the **one-pass control** — the law's written comparator, and the owner's "1, 2 or 4 passes?" — four passes
rebuild **+7.3 pt** more of a gold page (82.2 against 74.9, [+5.6, +9.2], 246 better / 57 worse, sign p 3.9e-29) and
**+13.1 pt** more of a held-out dense page (83.0 against 69.9, [+8.4, +17.8]).

**The last row of that table needs both of its tests read together.** On the 100 held-out dense pages the *average*
gain of the two extra passes is +0.4 points and its interval straddles 0, while the *page-by-page* sign test on the
same line is significant in the positive direction (70 pages better, 29 worse, p 4.6e-05): many pages improve by a
little, and the average is too small for its own interval to clear 0. It is therefore not read here as "the rebuild
has saturated on pages the training never saw" — that reading was withdrawn on 2027-01-01 after a read-only check
pointed at the sign test.

**The gate does not stop arm B.** The law stops the arm before its 22 GPU-hours of finetunes only when **both**
gate-1 readings are inside ±1.2 points. The page rebuild is +2.8 points against the two-pass model and +7.3 against
the one-pass control — outside the band against either — so the finetunes are released whatever the second reading
says, and the second reading becomes a report.

**Null control, run on the same files:** arm B's own rebuild paired against itself gives **+0.000 pt** on every
line, 0 better / 0 worse. All four pairings and both nulls were computed on the login node's CPU inside the wake,
at **0 GPU-hours**.

#### Numbers and names kept together with what they refer to — reported, deciding nothing

Same 360 pages (`expQ/passes/gate1/gate1_binding_B_vs_A_vs_D.txt`). "In order" = the value is rebuilt **and** its
nearest reference neighbour on each side is still within 3 tokens of it, i.e. two table cells were not swapped.

| Measure on 360 gold pages | 1 pass (%) | 2 passes (%) | 4 passes (%) | 4 − 2 (pt) | 95% CI (pt) | shuffle floor (%) |
|---|---|---|---|---|---|---|
| Numbers rebuilt at all (n 336 pages) | 73.9 | 77.4 | **81.6** | +4.2 | [+2.0, +6.4] | — |
| Numbers with both neighbours in order (n 330) | 44.9 | 52.8 | **57.3** | **+4.5** | [+2.4, +6.7] | 7.9 |
| Numbers with their label words (n 336) | 63.5 | 70.1 | **74.5** | +4.3 | [+2.2, +6.5] | 37.6 |
| Capitalised names in order (n 350) | 61.3 | 67.5 | **70.4** | +2.9 | [+1.1, +4.7] | 10.3 |

Every figure stays far above its own shuffle floor (the same score after the rebuilt values are shuffled among
their own positions), so the check is measuring binding and not coincidence; the same table against the one-pass
control reads +12.4 pt on numbers in order and +9.1 pt on names.

**What this half does and does not say.** It says the slots of a four-pass model hold more of a page than those of
a two-pass model, on pages from the evaluation sets. It says nothing about answers: campaign `firstshot` led by
+2.3 points on document answers before its finetune and ended at −0.9 / 0.0 points after it. Only gate 2 decides.

### Gate 1(ii) for arm B — the answers with **no finetune at all**: level with two passes, ahead of one (job 211629, 1.82 GPU-h, 1 h 49 min on homer-020)

The four-pass stage-2 model (`expQ/passes/B/model`) read with **no finetune whatsoever**, on the same three sets in
the same order as arm A's read (job 208640) and the one-pass control's stored read (job 201221,
`expQ/qgen/D_s2/eval/`). The three reads pair: the six evaluation-code checksums printed by the three logs are
identical line for line, and the slot counts are the same integers in all three files (documents 646,042 slots over
6,000 pages = **107.67 per page**; photographs 79,322 over 1,500 = **52.88**; text 80,003 slots), so nothing below is
bought with more slots. Health: 3 of 3 sets `rc=0`, every row judged, `judge_unparseable` 0 three times, 0 `exceeds` /
traceback / CUDA error in the 369 KB log, longest answer 1,950 characters against a 512-token cap with 0.13 % of
answers over 1,200 characters (bar ≤ 5 %) — `expQ/passes/gate1ii_read_health_211629.txt`.

| Judge accuracy (%, higher is better), stage-2 model with NO finetune, paired question by question | n (questions) | One pass, control D (%) | Two passes, arm A (%) | Four passes, arm B (%) | 4 − 2 passes (pt) | 95% interval (pt) | Won / lost | McNemar p | 4 − 1 pass (pt) | Uncompressed decoder, same questions (%) | Gap to it, four passes (pt) | Slots per page (8 tokens per slot) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Document questions** `mm_docqa_1500_1m` | 1,500 | 60.3 | 63.3 | **63.3** | **+0.0** | [−1.9, +1.9] | 115 / 115 | 1.000 | **+2.9** [+0.7, +5.0] | 82.4 | 19.1 | 107.67 |
| Photographs `mm_naturalqa_1500` | 1,500 | 61.5 | 61.6 | 63.1 | +1.5 | [−0.1, +2.9] | 80 / 58 | 0.073 | +1.6 [−0.1, +3.4] | 70.7 | 7.6 | 52.88 |
| Single-passage text `text_mrqa_ood_1500` | 1,500 | 68.0 | 68.1 | 68.6 | +0.5 | [−1.0, +2.1] | 81 / 73 | 0.573 | +0.6 [−1.2, +2.5] | 80.7 | 12.1 | text rows, no page image |

Per document source, four minus two passes, reported and deciding nothing: infographics **+1.4 pt** [−2.2, +4.8]
(p 0.505), scanned document pages **−1.6** [−5.2, +2.0] (p 0.461), slides **+0.2** [−3.0, +3.0] (p 1.000) — no
source moves beyond its own interval. **Null control on the same files:** arm B's document file paired against
itself gives **+0.000 pt**, 0 won / 0 lost, on every line. All six pairings and the null were computed on the login
node's CPU inside the wake at **0 GPU-hours** (`expQ/passes/gate1/gate1ii_nofinetune_B.txt`).

**The whole-set document score of four passes is identical to two passes to four decimals (63.27 %) by
coincidence, not because the two files are the same.** The per-source split differs (infographics 47.6 against
46.2, scanned pages 70.4 against 72.0, slides 71.8 against 71.6) and the paired read counts 115 questions won and
115 lost — 230 of 1,500 verdicts changed and they cancelled exactly.

**What this reading says.** Before any finetune, the third and fourth pass leave document answers where the second
pass put them, while they did add +2.8 points to the page rebuild. Two readings of the same models therefore point
in different directions, which is why this reading is a **report**: the law lets a pre-finetune read stop the
campaign early, never decide it, and gate 1(i) had already released the finetunes. The direction it hints at is
untested in this project: a flat pre-finetune reading has never been followed through a finetune here (the one
precedent runs the other way — campaign `firstshot` led by +2.3 pt before its finetune and ended at −0.9 / 0.0 pt
after it). Gate 2 decides.

### The two finetunes of the four-pass model — both trained, both healthy

Each trains 28,000 rows = 437 optimizer steps = 1 epoch on the control finetune recipe, whose only change is the
start model (`expQ/passes/B/model`, the four-pass stage 2).

| finetune of the four-pass model | job | ran | GPU-hours | steps / rows / epoch | health |
|---|---|---|---|---|---|
| seed 42 | 211864 | 2027-01-01 23:30 → 2027-01-02 10:46 | **11.27** | 437 / 437 · 27,968 rows · epoch 1.0 | config check `3 difference(s), 0 unexpected`; 0 NaN, inf, traceback, out-of-memory in 4,741 lines; 43 gradient norms 0.0835–0.6328, none zero |
| seed 43 | 211963 | 2027-01-02 00:59 → 12:04 | **11.08** | 437 / 437 · 27,968 rows · epoch 1.0 | config check `3 difference(s), 0 unexpected`; 0 NaN, inf, traceback, out-of-memory in 5,516 lines; 43 gradient norms 0.0923–0.3828, none zero |

Both logs name the start model they loaded (`expQ/passes/B/model`). A training loss decides nothing (owner's rule);
for health only, the reported `train_loss` was 0.3624 (seed 42) and 0.3659 (seed 43) against arm A's twins 0.3814
and 0.3779. The finetune smoke before them (job 211774, 0.63 GPU-hours, 20 of 20 steps) was plumbing and decided
nothing.

## 8. Gate 2 for arm B — do a third and a fourth pass change the answers? **COMPLETE: four passes pass the bar against the one-pass recipe (+2.9 pt); against two passes they add +0.8 pt, inside the noise**

Test set: `eval_data/mm_docqa_5000_bal_1m`, 5,000 document questions, 4 pages each, answer cap 512 new tokens,
judged by the frozen Qwen3-8B rubric judge, paired per question against the control read of the same finetune seed.
Reads: jobs 212623 (seed 42, 1.44 GPU-hours) and 212647 (seed 43, 1.43 GPU-hours), launched argument for argument
as the control reads 206673 / 206773 and as arm A's reads 208587 / 208588.

### The answer table — judge accuracy (%, higher is better), same compression everywhere

| model read | judge accuracy (%, 5,000 document questions, higher better) | vs ONE pass (pt, paired, higher better) | vs TWO passes (pt, paired) | slots per page (count, 8 tokens per slot) | gap to the uncompressed decoder (pt, lower better) |
|---|---|---|---|---|---|
| one pass (control D), seed 42 | 66.48 | — | — | 107.10 | 15.2 |
| one pass (control D), seed 43 | 66.84 | — | — | 107.10 | 14.8 |
| two passes (arm A), seed 42 | 69.12 | **+2.64** | — | 107.10 | 12.6 |
| two passes (arm A), seed 43 | 68.36 | **+1.52** | — | 107.10 | 13.3 |
| **four passes (arm B), seed 42** | **69.52** | **+3.04** [+1.97, +4.11] | **+0.40** [−0.61, +1.41] | 107.10 | 12.2 |
| **four passes (arm B), seed 43** | **69.58** | **+2.74** [+1.67, +3.81] | **+1.22** [+0.21, +2.23] | 107.10 | 12.1 |
| uncompressed decoder (no compression, same questions) | 81.7 | — | — | — (raw pages) | 0 |

### The pooled number the owner's bar is read against — 10,000 question-seed pairs

| comparison (judge accuracy, percentage points, higher is better) | pooled difference (pt) | 95% CI (pt) | won / lost (questions) | McNemar p | seed 42 (pt) | seed 43 (pt) | owner's bar: ≥ +1.0 pt pooled, both seeds positive |
|---|---|---|---|---|---|---|---|
| **four passes − ONE pass** (the law's written comparator) | **+2.89** | [+2.13, +3.65] | 895 / 606 | < 0.001 | +3.04 | +2.74 | **PASSES** |
| **four passes − TWO passes** (the campaign's own question) | **+0.81** | [+0.10, +1.52] | 700 / 619 | 0.028 | +0.40 | +1.22 | **does not reach it** (both seeds positive, pooled under +1.0) |

Files: `expQ/passes/gate2_pooled_B_minus_D_10000.txt`, `gate2_pooled_B_minus_A_10000.txt`. Pooling is the two seeds'
judged files concatenated with each question id suffixed `#s42` / `#s43`, so every pair is a question read by one
arm and its own control. Self-check: (won − lost) / n reproduces both printed differences to 0.01 pt. The null
control — arm B's own file paired against itself — reads +0.000 pt on every line at both seeds.

### Older and new questions side by side (the owner asks for both, 2026-12-28)

| question group (judge accuracy, pt, higher better) | n (question-seed pairs) | four passes − ONE pass (pt) | four passes − TWO passes (pt) |
|---|---|---|---|
| older questions (the 1,500 gating + the 365 held-out) | 3,730 | **+4.08** [+2.76, +5.39] | +0.59 [−0.63, +1.81] |
| new questions (from the original splits) | 6,270 | **+2.19** [+1.26, +3.11] | +0.94 [+0.07, +1.82] |
| held-out documents alone | 730 | **+6.58** [+3.46, +9.70] | +2.88 [−0.02, +5.78] |

File: `expQ/passes/gate2_pooled_B_splits.txt` (per seed: `gate2_s42_B_splits.txt`, `gate2_s43_B_splits.txt`).

### Gate 2's guards for four passes — **both seeds read, not one of the six other test sets loses** (jobs 212747 + 212813, 1.78 + 1.80 GPU-h)

The guards ask the opposite question from the document test: did the longer page pretraining *cost* anything
anywhere else? Each set is the same set the one-pass control finetune was read on, paired question by question,
one job per seed.

| other test set (judge accuracy, pt, higher better) | n (questions, per seed) | four passes, seed 42 (%) | one pass, seed 42 (%) | difference, seed 42 (pt) [95% CI] | four passes, seed 43 (%) | one pass, seed 43 (%) | difference, seed 43 (pt) [95% CI] |
|---|---|---|---|---|---|---|---|
| house documents (`mm_docqa_1500_1m`) | 1,500 | 67.5 | 64.1 | **+3.5** [+1.3, +5.5] | 68.1 | 64.6 | **+3.5** [+1.5, +5.4] |
| photographs (`mm_naturalqa_1500`) | 1,500 | 69.1 | 69.1 | −0.1 [−1.8, +1.7] | 68.1 | 68.1 | +0.0 [−1.7, +1.7] |
| held-out documents | 365 | 66.0 | 60.0 | **+6.0** [+1.4, +10.1] | 67.4 | 60.3 | **+7.1** [+3.0, +11.5] |
| held-out charts | 500 | 39.2 | 36.6 | +2.6 [+0.0, +5.4] | 40.0 | 36.0 | **+4.0** [+1.2, +6.8] |
| single-passage text (MRQA out-of-domain) | 1,500 | 71.7 | 71.2 | +0.5 [−1.2, +2.1] | 71.7 | 71.5 | +0.3 [−1.4, +1.9] |
| HotpotQA at 10 paragraphs | 1,500 | 61.1 | 57.8 | **+3.3** [+1.5, +5.1] | 60.9 | 58.5 | **+2.5** [+0.7, +4.3] |

The law fails gate 2 only when a set loses **at least 1 point AND** has its interval wholly below 0, and it reads
the rule **per seed**. Across the twelve readings the only negative is photographs at seed 42, −0.1 point with an
interval across 0. **No guard fires at either seed, so gate 2 is passed in both of its halves and arm B passes.**
Null self-pair +0.000 point, 0 won / 0 lost, at both seeds.

The same six sets pooled over the two seeds (each seed against its own control, 3,000 / 730 / 1,000 question-seed
pairs) — reported, deciding nothing, since the law reads the guard per seed: house documents **+3.5 pt**
[+2.0, +4.9], photographs **−0.0 pt** [−1.2, +1.2], held-out documents **+6.6 pt** [+3.4, +9.7], held-out charts
**+3.3 pt** [+1.5, +5.2], single-passage text **+0.4 pt** [−0.9, +1.6], HotpotQA at 10 paragraphs **+2.9 pt**
[+1.5, +4.2]. Files: `expQ/passes/gate2_s42_guards_B_minus_D.txt`, `gate2_s43_guards_B_minus_D.txt`,
`gate2_pooled_guards_B_minus_D.txt`, the two read-health files and the two null self-pairs.

Reported, deciding nothing — the same six sets, four passes minus **two** passes: at seed 42 −0.7, −0.5, +0.8,
−0.6, −0.5, −0.5 points and at seed 43 +0.7, +0.4, +4.9, +2.8, −1.3, +0.3 points; every interval crosses 0 except
held-out documents at seed 43 (+4.9 points [+0.5, +9.3], n 365). The third and fourth pass move nothing on these
six sets either way, which matches their +0.81 point on the 5,000 document questions
(`gate2_s42_guards_B_minus_A.txt`, `gate2_s43_guards_B_minus_A.txt`).

**Two sub-sources inside a guard set read below 0 and are named here for honesty; neither is a guard the law
names, and each is one slice of a set that gains overall.** Against the one-pass control at seed 43, VizWiz inside
the photographs set is −3.8 points [−7.2, −0.6] (n 500) while the whole set is +0.0; against **two** passes at
seed 42, ChartQA inside the held-out charts set is −7.9 points [−14.3, −1.6] (n 63, the smallest slice in any
table here) while the whole set is −0.6. With twelve whole-set readings and roughly thirty sub-source readings in
these files, one or two intervals below 0 by chance is expected; neither was predicted in advance and neither is
tested here.

### Read health — all four arm-B reads

The two deciding reads: 5,000 of 5,000 rows judged, `unparseable` 0, 0 `exceeds` and 0 traceback in the logs,
`rc=0`; longest answer 1,386 characters (seed 42) and 1,788 (seed 43) against a 512-token cap, with 0.02% and
0.06% of answers over 1,000 characters — far under the law's 5% bar. The two guard reads: six sets `rc=0` each,
every record judged with 0 missing judge values, `unparseable` 0 on all twelve files, 0 `exceeds` and 0 traceback
in 7,980 log lines each, longest answer 2,652 (seed 42) and 1,615 characters (seed 43) with 0.13% and 0.07% over
1,200, one judge throughout (Qwen3-8B, rubric prompt). Every read printed the same six eval-code checksums as the
control read it is paired with, and its `FACTORS` line differs only in the checkpoint name. Compression is
identical in all six deciding files: 2,141,991 slots over 20,000 pages = **107.10 slots per page** at 8 tokens per
slot. Evidence: `expQ/passes/gate2_s42_B_read_health_212623.txt`, `gate2_s43_B_read_health_212647.txt`,
`gate2_s42_guards_read_health_212747.txt`, `gate2_s43_guards_read_health_212813.txt`.

### What this says, and what is still missing

- Against the **one-pass recipe in production**, four passes of page pretraining are worth **+2.9 points** of judge
  accuracy on documents, at the same compression, with no other test set losing at either seed. Two passes were
  worth +2.1 points on the same test, also with no set losing. **Both arms pass gate 2.**
- Against **two passes**, the third and fourth pass are worth **+0.8 points** pooled — both seeds positive,
  McNemar p 0.028, but inside this project's 1.2-point noise band. This comparison has **no pass bar of its own**
  in the campaign's law: the +1.0-point bar is written for an arm against the one-pass control. Under the law's
  "promising, then one repeat" clause it is *promising*, and the repeat it would need does not exist — the
  held-out questions that would have served are now inside the deciding set. **Most of what more page pretraining
  buys on documents is already bought by the second pass: +2.1 of the +2.9 points.**
- This is written as *"two more passes continued from the two-pass model added +0.8 point, inside the noise"*,
  never "four passes do not help": the continuation restarts the learning-rate schedule, which is a second
  difference from arm A, and the clean 1 / 2 / 4 ladder was costed at 160 GPU-hours and refused at the owner
  checkpoint.
- The guard that killed the earlier first-shot arm is HotpotQA at 10 paragraphs; here it **gains** at both seeds
  for four passes (+3.3 / +2.5 points), as it did for two (+3.7 / +2.1).
- The gap to the **uncompressed decoder** on these 5,000 questions, per seed (never mixed): seed 42 one pass 15.2
  → two passes 12.6 → four passes 12.2 points; seed 43 one pass 14.8 → two passes 13.3 → four passes 12.1 points.
  Every ladder is far outside the owner's "good enough" band of 2 points: more page pretraining narrows the gap
  by about a fifth and does not close it.
- **The one replicate still missing** (unchanged by this section): the finetune is replicated at two seeds on each
  side, the **page pretraining is not** — every arm rests on one stage-2 run. A repeat costs ≈ 64 GPU-hours for the
  stage-2 run plus ≈ 22 for its two finetunes, and this campaign may not fund it.

**Budget.** `sacct` over the label's 28 finished runs reads **200.6 of 210 GPU-hours**. Nothing is left to launch.
