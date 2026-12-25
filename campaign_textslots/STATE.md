# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 13 — 2026-12-26 03:25, woken by an owner `REQUEST` (and the empty `GATE` written with it), not by the wait
condition. **The REQUEST is executed: the two pass marks of this law that are not yet judged were audited against
the literature, against what this project has measured, and against the noise at their own n — 0 GPU-hours, no
cell, no bar changed.** One of them is above what a sound change gains, so ONE owner question is open
(`BLOCKED.md`). Everything else is untouched and still running: both text-slot finetunes are at **91 % / 90 % of
their one epoch** (25,408 and 25,152 of 28,000 rows) and their gate-2 reads stay queued on `afterok`. No
submissions this wake (0 of 2).

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **NEW THIS WAKE — THE BAR AUDIT (owner REQUEST 2026-12-26 03:09). One of the two unjudged marks is too high;
  one owner question is open and nothing waits on it.** Gate 0 and gate 1 are judged and were not re-opened.
  - **Gate 2's PASS mark, "+5 pt with the interval above 0 at BOTH seeds"** (n 1,500 documents per seed). Noise at
    that n: 95 % half-width **±1.9 to ±2.0 pt**, per-seed standard error **1.0 pt**, pooled **0.77 pt**; a re-read
    of the same model changes **0 of 1,500** verdicts (`docs/eval_power_proposal.md` §1, `docs/lost_questions.md`
    §3). Shifting that document's own pass table by the two points the bar moves: **"+5 at both seeds" passes a
    change truly worth +5 about 25 % of the time, +6 about 70 %, and needs a true +7 for 95 %.**
  - Published gain for this kind of change: **DocVLM** (Nacson et al., CVPR 2025, arXiv 2412.08746) — the page's
    OCR text compressed into 64 learned queries on a frozen VLM — **DocVQA +6.8 pt** (Qwen2-VL 84.4 → 91.2) and
    **+30.6 pt** (InternVL2 56.0 → 86.6), both at 448 px (abstract / Table 1); its text-only supplement has raw
    OCR words 76.4 against 85.5 for the 64 compressed encodings (Table 7). Single runs, one seed, no paired
    interval, ANLS not a judge, and the gain shrinks as the image side gets richer. Whole-recipe compression knobs
    elsewhere gain 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152, as collected in
    `docs/textarm_results.md` Table 2e).
  - Measured in pisco on this very test, two seeds: the **untrained** version of this exact change **+3.3 / +3.7**
    (gate 1 below); rebuild **+3.3 / +2.1** (`docs/stage2_rebuild.md:97-100`); qv **+2.6 / +0.7**
    (`docs/qv_results.md:142-144`); textarm's text rows **+1.7 / +2.2** (`docs/textarm_results.md:161`); firstshot
    **−0.9 / 0.0** (`docs/firstshot_results.md:138`). The only change that ever cleared +5 pt at both seeds is
    question-dependent OSCAR compression, **+12.0 / +5.6** (`docs/query_compression.md:47,51`), a direction the
    owner ruled out.
  - **Gate 3's mark ("+3 pt at both seeds → the words; inside ±2 pt → the slots")** has the same form (a 25 % test
    for a true +3) and a second flaw: its ±2 pt "it is the slots" band is *inside* the per-seed half-width, so a
    result landing there means "cannot tell", not "it is the slots".
  - **Sound, nothing asked:** the three cost guards at gate 2 (a loss counts only with its interval wholly below
    0 — without that clause a −2 pt photograph bar could never be met against a 1.5 / 3.3 pt seed floor); the
    second line at gate 2 (pooled ≥ +2 pt, both seeds positive), which is the owner's own 2026-12-24 rule and
    decides nothing here; the health bars, which are pass conditions, not scores.
  - **Recommendation in `BLOCKED.md`, 0 GPU-h, undoable, no judge or guard weakened:** gate 2 PASS = **pooled
    two-seed difference ≥ +4 pt with both seeds positive** (the owner's own +5 ambition, written so a true +5
    passes 90 % of the time instead of 25 %), PROMISING = pooled +2 to +4 pt with both seeds positive; gate 3 =
    ≥ +2 pt pooled with both seeds positive. **Timing is in the question:** the law forbids re-reading a bar after
    its data, so unless the owner answers before the next wake reads jobs 206245 / 206247 (≈ 07:45 today), gate 2
    is judged at **+5 as written** and the pooled figure is reported beside it, deciding nothing.
- **GATE 1 PASSES — both halves, both seeds, so arm T is funded.** (Unchanged this wake; the verifier re-derived
  every number from the files.)
  - **(i) the page's own words as extra slots, against the same pages as images only** (bar ≥ +3 pt with the
    95 % interval above 0 at both seeds): **seed 42 +3.3 pt [+1.3, +5.0]** (McNemar 119 won / 70 lost, p .000),
    **seed 43 +3.7 pt [+1.9, +5.5]** (125 / 70, p .000), n 1,500 paired per seed, both sides from the same job
    (204964 / 204965, identity check 1500/1500). Pooled n 3,000 question-seed pairs: **+3.47 pt [+2.2, +4.6]**,
    244 / 140, p .000. `expQ/textslots/gate1/gate1_i.txt`, `gate1_pooled.txt`.
  - **(ii) those words against the same slot budget spent on finer image slots** (bar ≥ 0 pt at both seeds with
    the pooled interval not wholly below 0): **seed 42 +0.47 pt [−1.5, +2.5]** (121 / 114, p .696, job 204943),
    **seed 43 +0.20 pt [−1.8, +2.2]** (113 / 110, p .893, job 205060), **pooled +0.33 pt [−1.0, +1.7]**
    (234 / 224, p .674). The bar is cleared on the recorded files. **provisional: the SIGN of this difference is
    not established** — the two sides are different jobs on different nodes reading different sets, and this
    project's `docs/batching_diagnosis.md` allows a 0.5–0.7 pt systematic between reads of unlike batch shape,
    which is the size of the whole difference. Read it as "the words are not worse than the cheaper knob",
    never as "the words are better".
  - The honest reading travels with the gate: of the **+3.47 pt** the words buy, **+3.13 pt [+1.9, +4.4]** is
    bought by the cheaper knob alone (image slots at 5 tokens instead of 8, pooled n 3,000, 237 / 143, p .000)
    at **+0.002 s/page**, while the words cost **+0.31 s/page** of indexing.
- **Per source, pooled over both seeds** (deciding nothing): words − images **InfographicVQA +4.9 pt [+2.5, +7.3]**,
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**; that half also holds per seed
  (InfoVQA +4.2 / +5.6, MP-DocVQA +4.4 / +5.4, SlideVQA +1.2 / 0.0). **provisional for the words − finer-image-slots
  half**: pooled it reads InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt, but per
  seed InfoVQA is **+2.8 [−0.8, +6.4]** and **+2.6 [−1.0, +6.2]** — it clears 0 only by counting two correlated
  seed reads of the same questions as independent pairs. So what may be left after the slot budget is paid for is
  an infographic effect, **not separated from noise at this size**.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  images only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap on 10.2 % of pages
  against the slow one's 5.1 %, bar ±5 pt); "PASS" means the law's answer to that failure — one transcriber on
  both sides — was taken, not that every bar was met.
- **ARM T's data stage is COMPLETE and healthy.** 19,380 distinct finetune pages transcribed (job 205160, `best`,
  1.30 GPU-h of the 12 budgeted; 0 empty, 2,600 = 13.4 % at the 1,024-token cap, 0.189 s/page, same program /
  prompt / 1,003,520 px / 1,024-token cap as the evaluation side, so the campaign's invariant holds). The training
  set (job 205246, `best`, CPU, 0 GPU-h): `data/textslots_ft_imgtext_20k` holds **20,000 of 20,000 rows**, 80,000
  page slots, **0 empty transcriptions**, each page its image **then its own** words; audited row by row through
  the finetune's own collator: decoder tokens max **1,152** (bar ≤ 2,048), **691.9 `<MEM>` slots per row**.
- **THE 20-STEP CHECK PASSED ON THE REAL DATA PATH** (job 205317, `best`, 1.15 GPU-h): 20/20 steps = **1,280 rows**
  at effective batch 64, **0 NaN, 0 OOM, 0 traceback**, config check **0 unexpected**, train_loss **0.4905**
  against the reference finetune's own 20-step smoke **0.5168** (job 194988, same start model, run-average
  `train_loss` on both sides). Neither number decides anything (the law: a training loss decides nothing).
- **The page's words cost 2.00× the reference finetune's training time per step**, like for like over steps
  100→200 at the same eval / save cadence: arm T **177.3 / 174.6 s/step** against `ft_P_s42` (job 194989) at
  **88.7 s/step**. Nothing about the schedule or the money changed: 21.6 h per seed, `--time 27:00:00`, 43.2 GPU-h
  for the pair.
- **The train-vs-evaluation page overlap is settled from a recorded run, 0 GPU-h, no cell.**
  `scripts/textslots/build_ft_imgtext.py:5` takes its pages from `data/mm_ft_docpages_20k_1m_teacher` (first 4 per
  row) and adds only a transcription column, so arm T's 80,000 training pages are a **subset** of the 84,146 pages
  already measured as `ft_docpages` in `expQ/dedup/run_196450/dedup.json`. Against the deciding set
  `mm_docqa_1500_1m`: **48 training pages pixel-confirmed as near-duplicates of an evaluation page, touching 5 of
  the 1,500 deciding questions (0.33 %), `exact_hash` 0.** Ceiling on the headline: those 5 rows can move a judge
  difference by at most **0.33 pt**, against a gate band of ±2 pt. Honest caveat: that run's `health` is `FAIL` on
  its SEPARATION control only (8 of 300 pairs confirmed by pixels, bar ≤ 3); its known-positive control passes
  295/300, and a loose separation inflates matches, so 48 pages / 5 rows is a **ceiling, not an exact count**.

**Open, and running**
- **ARM T, BOTH FULL CELLS — the campaign's first trained models, ≈ 90 % through their one epoch.**
  `scripts/textslots/ft_ts.sbatch T <seed>`, 437 steps = **28,000 rows = 1 epoch** each (20,000 image+text
  document rows + the 8,000 unchanged photo rows), bs 1 × accum 64, lr 2e-5, bf16, CML 256, 1,003,520 px, start
  `expQ/rebuild/P/model`, `topk_docs` 4→8, `chunk_docs` false→true, `decoder_max_length` 1024→1152.
  - **seed 42 — job 205425**, RUNNING on homer-006, **25,408 of 28,000 rows seen** (step 397 of 437), 172.0 s/step.
  - **seed 43 — job 205426**, RUNNING on homer-012, **25,152 of 28,000 rows seen** (step 393 of 437), 169.6 s/step.
  - **Health, both clean**: 0 NaN, 0 OOM, 0 traceback; config check `7 difference(s), 0 unexpected -> OK` at launch
    against each seed's OWN recorded reference. Held-out loss keeps falling — seed 42 0.3100 → 0.3109 → **0.2967**,
    seed 43 0.3023 → 0.2932 → **0.2713** at 6,400 / 12,800 / 19,200 rows; last training loss 0.329 / 0.341, grad
    norm 0.10–0.84 with no spike. **Lower loss than the reference is NOT a result**: the two in-training
    evaluation sets hold different inputs (text slots against none), which is also why arm T's in-training Rouge-L
    (0.847 / 0.882 against 0.525) says nothing. The judge read at the end decides.
  - **provisional (a forecast, not a measurement): both end ≈ 05:25 / 05:35 today**, 40 and 44 steps left at
    ≈ 171 s/step, inside `--time 27:00:00` (deadline ≈ 11:00).
- **THE GATE-2 READS ARE SUBMITTED AND WAITING ON THE FINETUNES** — jobs **206245** (seed 42, held on
  `afterok:205425`) and **206247** (seed 43, held on `afterok:205426`), both PENDING (Dependency) on `gpu-be`.
  Each is ONE `eval_seq.sbatch` job of **nine** sets: the six deciding document sets exactly as jobs 204964 /
  204965 ran them, then the three guards reset to the control's own settings. ≈ 2.33 GPU-h each. They cannot
  start if a finetune fails (`afterok`), and nothing is paired from them until health passes at the next wake.

## This wake's decisions
1. **Executed the owner's REQUEST of 2026-12-26 03:09 (the bar audit) in full, and changed no bar.** Sources for
   every figure are in the Settled block above and in `docs/textslots_results.md` section 5 (new table). The one
   recommendation went to `BLOCKED.md` as ONE owner question, as the REQUEST demands, with its cost (0 GPU-h) and
   the timing constraint (a bar may not be re-read after its data, and the data lands ≈ 07:45 today).
2. **Treated the zero-byte `GATE` as a by-product of `expmon campaign resolve`, not as a second instruction**, and
   deleted it together with the executed `REQUEST`. Both siblings (`textonly`, `textarm`) received the same pair in
   the same minute. One `known_issues.md` row records it.
3. **Nothing launched (0 of 2 submissions), nothing killed, no code touched.** The REQUEST says in as many words to
   keep the rest of the law running meanwhile, and the gate-2 chain is already queued, so there was nothing to
   start: the next wake is still the deciding one.
4. **`docs/textslots_results.md` refreshed where it had gone stale** (section 4's training-set table said "running"
   / "not started" for steps that are done) and given its new section 5, the bar audit. The four-table rewrite the
   law asks for happens at the gate-2 wake.

## What happens at the next wake
It is woken when **206245 and 206247** leave the queue (`wake-when job:206245,206247 max 8h`), with `full`.
1. **Health of the two finetunes FIRST, before any number is paired**: 437/437 steps = 28,000 rows = 1 epoch,
   `sacct` COMPLETED 0:0, 0 NaN / OOM / traceback, config check 0 unexpected, `expQ/textslots/ft_T_s<seed>/model`
   written, last-10 training loss beside `ft_P`'s. A cell failing health is `closed "health"` and its read
   discarded — no claim.
2. **Health of the reads**: every row judged, `judge_unparseable` 0, 0 `exceeds` in the LOG, ≤ 5 % of answers at
   the cap, slots per question within 2 % of 654.5 on the image+text sets, the nine sets' `rc=0` lines, and the six
   eval-code md5s re-checked from each read's own log.
3. **Gate 2 as the law words it — unchanged by the audit**: arm T on the three image+text blocks (n 1,500) paired
   per `query_id` against `ft_P_s<same seed>` on the image blocks of jobs 204964 / 204965. **PASS = ≥ +5 pt with
   the CI above 0 at BOTH seeds** and **no guard losing ≥ 2 pt with its CI wholly below 0**; **+3 to +5 pt at both
   seeds = PROMISING**, one owner question, nothing started. **If the owner has answered `BLOCKED.md` by then, his
   mark replaces it; if not, the pooled two-seed figure is reported beside the verdict and decides nothing.**
4. **Then the law's second line at gate 2 (reports, decides nothing)**: the repeat set
   `eval_data/bigeval_docqa_imgtext_new` (3,135 new questions, `TOPK=8 CHUNK=1 CML=256 DML=1376`) at both seeds,
   paired against the control reads of jobs 204783 / 204784, plus the pooled 4,635-question figure. ≈ 1.0–1.6
   GPU-h per seed = the two submissions of that wake.
5. `docs/textslots_results.md` rewritten whole (four tables + the audit), `expmon display --exp textslots`
   refreshed, and one `expmon handoff tell` to campaign `textonly`, which depends on this result.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED 0:0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED 0:0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds` | `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED 0:0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.163 s/page, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED 0:0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, answer in text 438/500 | `eval_data/…_500_r3` |
| 204943 | arm P seed 42, images at 5 tokens per slot | COMPLETED 0:0 in 27:46, `best` | judge .6780, +2.80 pt over the same-job image read | `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets (3 image + 3 image+text) | COMPLETED 0:0 in 1:18:58, `best` | .6500 / .6827 = **+3.27 pt [+1.3,+5.0]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204964.out` |
| 204965 | arm P seed 43, the same six sets | COMPLETED 0:0 in 1:18:52, `best` | .6453 / .6820 = **+3.67 pt [+1.9,+5.5]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204965.out` |
| 205060 | arm P seed 43, images at 5 tokens per slot | COMPLETED 0:0 in 28:04, `best` | judge .6800; gate 1(ii) seed 43 **+0.20 pt [−1.8,+2.2]** p .893 → **gate 1 PASSES** | `expQ/longdoc/eval_mnt_205060.out` |
| 205160 | arm T step 1, finetune-page transcription | COMPLETED 0:0 in 1:18:06, `best` | 19,380 pages, 0 empty, 2,600 at cap, 0.189 s/page, 1.30 GPU-h | `expQ/textslots/tx_ft/part_0.jsonl` |
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h, `closed` | 8 CPUs could not land on `gpu-be` | replaced by 205246 |
| 205246 | arm T step 2, the row build | COMPLETED 0:0 in 23:05, `best` | 20,000 rows, 80,000 pages, 0 empty, dml 1,152, 691.9 slots/row | `data/textslots_ft_imgtext_20k/stats.json` |
| 205247 | arm T seed 42, 20-step smoke, first attempt | FAILED 1:0 in 1:43, `closed` | crashed in `concatenate_datasets` on the `doc_images` decode flag; 0 steps | `expQ/textslots/ft_ts_205247.out:120` |
| 205317 | arm T seed 42, 20-step smoke, relaunch | COMPLETED 0:0 in 1:08:50, `best` | 20/20 steps = 1,280 rows, 0 unexpected, loss 0.4905 vs the reference smoke's 0.5168, 175 s/step (= 2.00× the reference) | `expQ/textslots/ft_ts_205317.out:125` |
| 205425 | **arm T seed 42, FULL** | RUNNING homer-006, 25,408 / 28,000 rows | loss .329, held-out .2967, 172 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205425.out` |
| 205426 | **arm T seed 43, FULL** | RUNNING homer-012, 25,152 / 28,000 rows | loss .341, held-out .2713, 170 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205426.out` |
| 206245 | **gate-2 read, arm T seed 42**, 9 sets | PENDING (Dependency), held on `afterok:205425` | — | `expQ/longdoc/eval_seq_206245.out` when it starts |
| 206247 | **gate-2 read, arm T seed 43**, 9 sets | PENDING (Dependency), held on `afterok:205426` | — | `expQ/longdoc/eval_seq_206247.out` when it starts |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch`, an 8-row transcription and two real runs of
  `build_ft_imgtext.py`, all exit 0. They satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- **206231** (`textslots_prep`, the pisco chat): the 40-row build that verified hand-off 24e7ef. Not touched.
- Jobs of the live siblings `textarm` (205957, 205959, 206202, 206259), `passes` and `textonly` (206056, 206225,
  206228) share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.3 / +3.7 pt, (ii) +0.5 / +0.2 pt | none; its numbers are the yardstick arm T must beat by training |
| **T. the text-slot finetune** (seeds 42, 43) | **BOTH FULL CELLS RUNNING, ≈ 90 % of one epoch, healthy; both gate-2 reads queued behind them** | next wake: health, then gate 2 = **≥ +5 pt at both seeds** with no guard losing ≥ 2 pt with its interval below 0 (unless the owner answers `BLOCKED.md` first); +3 to +5 = PROMISING, one owner question, nothing started. Then the repeat set at both seeds |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) | hand-off **24e7ef is DONE** (the builder writes `doc_images` as `List(Image())`, job 206231), so arm N's twin set can be built the moment the owner opens the checkpoint — **do not resume a half-built output dir made before that fix**. Gate 3 only after arm T is read, and its mark is part of the open owner question |

## Health evidence this wake (numbers, not adjectives)
- Progress read from each run's own tqdm clock at 03:28: 205425 `397/437 [19:28:51<1:54:38, 171.95s/it]`, 205426
  `393/437 [19:28:25<2:04:22, 169.60s/it]` → 25,408 and 25,152 of 27,968 rows = 90.8 % / 89.9 %. `squeue` confirms
  both RUNNING (19:33 / 19:32 elapsed) and 206245 / 206247 PENDING (Dependency).
- Audit arithmetic, all from measured quantities, no new cell: per-seed standard error **1.0 pt**, pooled
  **0.77 pt**, 95 % half-width **±1.9 to ±2.0 pt** at n 1,500 (`docs/eval_power_proposal.md` §1, whose own pass
  table reads "+3 at both seeds" = 25 % for a true +3, 70 % for +4, 95 % for +5; the bar moves and the noise does
  not, so "+5 at both seeds" = 25 % for a true +5, 70 % for +6, 95 % for +7). Pooled rules from the same standard
  error: pooled ≥ +4 passes a true +5 at 90 %, a true +3 at 10 %; pooled ≥ +2 passes a true +3 at 90 %, a true 0 at
  about 0.5 %.
- **GPU-hours spent by this campaign: 6.45 of 115** (unchanged — nothing started this wake). **In flight: 43.2 of
  training + ≈ 4.7 of the two queued reads = 47.9 projected**, so ≈ 54 of 115 after gate 2 is read, with the repeat
  set (≈ 3.2) and arm N's round 2 (42, behind the owner) still unspent. **Cells used: 19 of 32.** Submissions this
  wake: **0 of 2.** Disk **831 G** free, floor 200 G.

## Law changed this wake
- None. `CAMPAIGN.md` and `campaign.conf` are untouched; **no bar was changed, lowered or re-read after its data**
  — the audit only proposes, as the REQUEST demands. `known_issues.md` gained two rows (the empty-`GATE`
  by-product; where the power arithmetic for a bar audit lives).

## Blockers / needs the owner
- **ONE open question, `BLOCKED.md` section 1: the pass mark of gate 2 (and gate 3's, the same shape).** 0 GPU-h
  either way, nothing waits on it, and the answer is only useful **before** the next wake reads jobs 206245 /
  206247 (≈ 07:45 today), because this law forbids re-reading a bar after its data. Recommendation: gate 2 PASS =
  pooled two-seed difference ≥ +4 pt with both seeds positive (his own +5 ambition, written so a true +5 passes
  90 % of the time), PROMISING = pooled +2 to +4 with both seeds positive; gate 3 = ≥ +2 pt pooled.
- The next owner checkpoint after that is **before arm N** (42 GPU-h), once gate 2 is read.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference. It needs the arrow
  evaluation sets loaded, which may not happen on the login node, so it rides on a later CPU cell.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`.
