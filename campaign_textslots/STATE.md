# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 — 2026-12-26 02:40, woken by a finished hand-off. **Both text-slot finetunes are at 85 % of their one
epoch (≈ 23,900 of 28,000 rows), healthy, and end about 05:25 today.** This wake's one act that costs anything:
**the whole gate-2 read of both seeds is already submitted and waiting on `--dependency afterok`** — nine
evaluation sets per seed (the six deciding document sets + all three guards), so the reads start the minute each
finetune ends and the next wake can decide gate 2 instead of launching it. It also **closed the deferred
train-vs-evaluation page-overlap check from a recorded run, with no new cell**, and fixed the one mis-paired
number the read-only verifier found.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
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
  against the reference finetune's own 20-step smoke **0.5168** (job 194988, same start model).
  **Corrected this wake:** 0.5168 is that smoke's run-average `train_loss`, the quantity 0.4905 also is; the
  0.5185 this file carried before is the reference smoke's LAST-STEP loss (`expQ/rebuild/ft_194988.out`), which is
  not the same quantity — the read-only verifier caught the mis-pairing. Neither number decides anything (the law:
  a training loss decides nothing).
- **The page's words cost 2.00× the reference finetune's training time per step**, like for like over steps
  100→200 at the same eval / save cadence: arm T **177.3 / 174.6 s/step** against `ft_P_s42` (job 194989) at
  **88.7 s/step**. Wake 10's 2.30× came from reading tqdm's smoothed display (75.02 s/it) as elapsed time; the
  wrong figure stays visible and marked in `CAMPAIGN.md` and `known_issues.md`. Nothing about the schedule or the
  money changed: 21.6 h per seed, `--time 27:00:00`, 43.2 GPU-h for the pair.
- **NEW THIS WAKE — the train-vs-evaluation page overlap is settled from a recorded run, 0 GPU-h, no new cell.**
  `scripts/textslots/build_ft_imgtext.py:5` takes its pages from `data/mm_ft_docpages_20k_1m_teacher` (first 4 per
  row) and adds only a transcription column, so arm T's 80,000 training pages are a **subset** of the 84,146 pages
  already measured as `ft_docpages` in `expQ/dedup/run_196450/dedup.json`. Against the deciding set
  `mm_docqa_1500_1m`: **48 training pages pixel-confirmed as near-duplicates of an evaluation page, touching 5 of
  the 1,500 deciding questions (0.33 %), `exact_hash` 0.** Ceiling on the headline: those 5 rows can move a judge
  difference by at most **0.33 pt**, against a gate band of ±2 pt. Honest caveat: that run's `health` is `FAIL` on
  its SEPARATION control only (8 of 300 "nearest other evaluation image" pairs confirmed by pixels, bar ≤ 3 —
  genuine near-duplicate pages exist inside the evaluation sets); its known-positive control passes 295/300, and a
  loose separation inflates matches, so 48 pages / 5 rows is a **ceiling, not an exact count**. This matters more
  here than usual: a shared page would put that evaluation page's transcription into training — at 5 rows it cannot
  carry the gate.

**Open, and running**
- **ARM T, BOTH FULL CELLS — the campaign's first trained models, 85 % through their one epoch.**
  `scripts/textslots/ft_ts.sbatch T <seed>`, 437 steps = **28,000 rows = 1 epoch** each (20,000 image+text
  document rows + the 8,000 unchanged photo rows), bs 1 × accum 64, lr 2e-5, bf16, CML 256, 1,003,520 px, start
  `expQ/rebuild/P/model`, `topk_docs` 4→8, `chunk_docs` false→true, `decoder_max_length` 1024→1152.
  - **seed 42 — job 205425**, RUNNING on homer-006, **23,936 of 28,000 rows seen** (step 374 of 437), 171.1 s/step
    over the last window.
  - **seed 43 — job 205426**, RUNNING on homer-012, **23,680 of 28,000 rows seen** (step 370 of 437), 170.4 s/step.
  - **Health at ≈ 23,800 rows, both clean**: 0 NaN, 0 OOM, 0 traceback (the only case-insensitive "nan" hit in
    either log is the word inside a transcribed 1956 water-analysis form); config check `7 difference(s),
    0 unexpected -> OK` at launch against each seed's OWN recorded reference. Held-out loss keeps falling —
    seed 42 0.3100 → 0.3109 → **0.2967**, seed 43 0.3023 → 0.2932 → **0.2713** at 6,400 / 12,800 / 19,200 rows;
    last training loss 0.329 / 0.341, grad norm 0.10–0.84 with no spike.
    **Lower loss than the reference is NOT a result**: the two in-training evaluation sets hold different inputs
    (text slots against none), which is also why arm T's in-training Rouge-L (0.847 / 0.882 against 0.525) says
    nothing. The judge read at the end decides.
  - **provisional (a forecast, not a measurement): both end ≈ 05:25 today**, 63 and 67 steps left at ≈ 171 s/step,
    inside `--time 27:00:00` (deadline ≈ 11:00).
- **THE GATE-2 READS ARE SUBMITTED AND WAITING ON THE FINETUNES** — jobs **206245** (seed 42, held on
  `afterok:205425`) and **206247** (seed 43, held on `afterok:205426`), both PENDING (Dependency) on `gpu-be`.
  Each is ONE `eval_seq.sbatch` job of **nine** sets: the six deciding document sets exactly as jobs 204964 /
  204965 ran them, then the three guards reset to the control's own settings. ≈ 2.33 GPU-h each. They cannot
  start if a finetune fails (`afterok`), and nothing is paired from them until health passes at the next wake.

## This wake's decisions
1. **Submitted the whole gate-2 read as a chain instead of waiting a wake to launch it** (2 of 2 submissions).
   Rationale: the finetunes end ≈ 05:25; a wake that launches reads then would put the decision near 09:00, while
   a chained read starts at 05:25 and is done by ≈ 07:45, so the NEXT wake is the deciding one. Nine sets per seed
   rather than six means the guards land with the document difference, and gate 2 can be read in full at one wake.
   - **Set line, per seed, in this order** (deciding sets FIRST so a preemption can only cost a guard):
     `DML=839 slotcheck_docqa_img_500_vl` · `DML=834 …_img_500_r2vl` · `DML=833 …_img_500_r3` ·
     `TOPK=8 CHUNK=1 CML=256 DML=1361 …_imgtext_500_vl` · `DML=1348 …_imgtext_500_r2vl` · `DML=1344 …_imgtext_500_r3` ·
     `TOPK=4 CHUNK=0 CML= DML= mm_naturalqa_1500` · `CML=4096 text_mrqa_ood_1500` · `TOPK=10 text_hotpotqa_1500`.
     Every `DML` is read from that set's own `dml.txt`. The guard resets were checked against the control reads'
     OWN logs (`expQ/firstshot/eval_seq_196714.out:3,1725,3447`, `…_196756.out:1080`, `…_198529.out:3`) and against
     the control file names under `expQ/firstshot/ctl_P_s4{2,3}/eval/`, so the arm and its control differ in the
     model path and nothing else.
   - `--env MNT=512 --env PX=1003520`, `-p gpu-be`, `--exclude='homer-[005-009]'`, `--requeue` (the launcher's
     per-set done markers make a requeued job resume at the set it reached — the arm-P reads had no `--requeue`
     and a preemption would have cost the whole job).
   - **`--time 3:30:00` is MEASURED, not guessed**: six-set line 1:18:58 (job 204964) + photographs 971 s and MRQA
     709 s of generation (job 196714, whose three sets took 1:04:08 in all, so ≈ 250 s of judge per set) +
     HotpotQA-k10 24:35 (job 198529) = **2:19:53**; ×1.25 = 2:55, and 3:30 leaves margin for a model that may
     answer at greater length than the control.
2. **Closed the deferred page-overlap check without a cell** (see Settled above): arm T's pages are a subset of an
   already-measured set, so the recorded run answers it; 5 of 1,500 deciding rows, ceiling 0.33 pt. One
   `known_issues.md` row records the derivation rule (check the builder's `--src`, never the set's name).
3. **Fixed the verifier's one mis-paired number** (the reference smoke's run-average `train_loss` is 0.5168, not
   its last-step 0.5185) and left its two "provisional" marks and the finish-time forecast as provisional.
4. **No checkpoint copy needed this wake.** `save_total_limit: 2` keeps the two newest, so `checkpoint-300`
   (19,200 rows) and `checkpoint-400` (25,600 rows) both survive to the end of the run beside the final model, and
   wake 11 already copied steps 100 and 200 aside. The rows-seen ladder for "when is the untrained head start
   erased?" is therefore complete at 6,400 / 12,800 / 19,200 / 25,600 / 28,000 rows, at 0 GPU-h.

## What happens at the next wake
It is woken when **206245 and 206247** leave the queue (`wake-when job:206245,206247 max 8h`), with `full`.
1. **Health of the two finetunes FIRST, before any number is paired** (the reads' GPU-hours are already committed
   by the chain, the CLAIM is not): 437/437 steps = 28,000 rows = 1 epoch, `sacct` COMPLETED 0:0, 0 NaN / OOM /
   traceback, config check 0 unexpected (printed at launch), `expQ/textslots/ft_T_s<seed>/model` written, last-10
   training loss beside `ft_P`'s. A cell failing health is `closed "health"` and its read discarded — no claim.
2. **Health of the reads**: every row judged, `judge_unparseable` 0, 0 `exceeds` in the LOG, ≤ 5 % of answers at
   the cap, slots per question within 2 % of 654.5 on the image+text sets, and the nine sets' `rc=0` lines.
3. **Gate 2 as the law words it** — arm T on the three image+text blocks (n 1,500) paired per `query_id` against
   `ft_P_s<same seed>` on the image blocks of jobs 204964 / 204965: **PASS = ≥ +5 pt with the CI above 0 at BOTH
   seeds** and **no guard losing ≥ 2 pt with its CI wholly below 0**; **+3 to +5 pt at both seeds = PROMISING**,
   which goes to the owner as ONE question and starts nothing. Controls for the guards are already on disk at
   today's md5s (`expQ/firstshot/ctl_P_s4{2,3}/eval/`, jobs 196714 / 196715 / 196756 / 198529).
4. **Then the law's second line at gate 2 (reports, decides nothing)**: the repeat set
   `eval_data/bigeval_docqa_imgtext_new` (3,135 new questions, `TOPK=8 CHUNK=1 CML=256 DML=1376`) at both seeds,
   paired against the control reads of jobs 204783 / 204784, plus the pooled 4,635-question figure, each with its
   interval and an explicit "passes / does not pass ≥ +2 pt pooled with both seeds positive". ≈ 1.0–1.6 GPU-h per
   seed = the two submissions of that wake.
5. `docs/textslots_results.md` rewritten whole (four tables), `expmon display --exp textslots` refreshed, and one
   `expmon handoff tell` to campaign `textonly`, which depends on this result.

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
| 205425 | **arm T seed 42, FULL** | RUNNING homer-006, 23,936 / 28,000 rows | loss .329, held-out .2967, 171 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205425.out` |
| 205426 | **arm T seed 43, FULL** | RUNNING homer-012, 23,680 / 28,000 rows | loss .341, held-out .2713, 170 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205426.out` |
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
- Jobs of the live siblings `textarm` (205957, 205959, 205958, 206202), `passes` and `textonly` (206056, 206225,
  206228) share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.3 / +3.7 pt, (ii) +0.5 / +0.2 pt | none; its numbers are the yardstick arm T must beat by training |
| **T. the text-slot finetune** (seeds 42, 43) | **BOTH FULL CELLS RUNNING, 85 % of one epoch, healthy; both gate-2 reads already queued behind them** | next wake: health, then gate 2 = **≥ +5 pt at both seeds** with no guard losing ≥ 2 pt with its interval below 0; +3 to +5 = PROMISING, one owner question, nothing started. Then the repeat set at both seeds |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) | hand-off **24e7ef is DONE** (the builder writes `doc_images` as `List(Image())` and a 40-row build concatenates with the photo set, job 206231), so arm N's twin set can be built the moment the owner opens the checkpoint — **do not resume a half-built output dir made before that fix**. Gate 3 only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- Progress read from each run's own tqdm clock: 205425 `374/437 [18:22:45<3:00:37, 172.02s/it]`, 205426
  `370/437 [18:20:54<3:10:15, 170.38s/it]` → 23,936 and 23,680 of 27,968 rows = 85.6 % / 84.7 %.
- Held-out evaluation at 19,200 rows: 205425 `eval_loss 0.2967`, Rouge-L 0.8469; 205426 `eval_loss 0.2713`,
  Rouge-L 0.8819. Both below their own step-100 and step-200 values.
- `grep -icE 'out of memory|traceback'` = 0 in both logs.
- Reference smoke `train_loss` re-read from the file: `expQ/rebuild/ft_194988.out` gives
  `{'train_runtime': '1987', …, 'train_loss': '0.5168'}` and a last step `{'loss': '0.5185', …}`.
- Page overlap: `expQ/dedup/run_196450/dedup.json` → `ft_docpages x docs_1500` =
  `{'train_images': 84146, 'train_images_matching_eval': 48, 'eval_rows_touched': 5, 'eval_rows': 1500,
  'exact_hash': 0}`; controls `known_positive_matched 295/300`, `nearest_other_confirmed_by_pixels 8`,
  `health FAIL` (separation control only, `page_hash.py:207`).
- md5 at launch of both reads, unchanged since gate 1: `eval_mm_4b.sh` b46cb720 · `eval_mm_docqa.py` ef3c2b35 ·
  `judge_mm_docqa.py` 02bc8748 · `paired_judge.py` b1b5135d · `model.py` 2a1cc007 · `mm_collator.py` 5a8bb256.
  They are re-checked from each read's own log before any pairing.
- **GPU-hours spent by this campaign: 6.45 of 115** (unchanged — nothing new started this wake). **In flight:
  43.2 of training + ≈ 4.7 of the two queued reads = 47.9 projected**, so ≈ 54 of 115 after gate 2 is read, with
  the repeat set (≈ 3.2) and arm N's round 2 (42, behind the owner) still unspent. **Cells used: 19 of 32.**
  Submissions this wake: **2 of 2.** Disk **879 G** free, floor 200 G.

## Law changed this wake
- None. `CAMPAIGN.md` and `campaign.conf` are untouched; `known_issues.md` gained one row (the derived-training-set
  dedup rule). No cap raised, no bar relaxed, no bar re-read after its data.

## Blockers / needs the owner
- None. Hand-off **24e7ef is closed** (the builder fix landed, verified by job 206231). The next owner checkpoint
  is **before arm N** (42 GPU-h), after gate 2 is read — and, if gate 2 lands between +3 and +5 pt, the law also
  sends the owner ONE question at that point and starts nothing.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference. It needs the arrow
  evaluation sets loaded, which may not happen on the login node, so it rides on a later CPU cell.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`.
- `docs/textslots_results.md` is unchanged this wake: no gate decided. It is rewritten whole at the gate-2 wake,
  including its fourth table (20,000 document rows + 8,000 photo rows, 4 pages per document row, 691.9 slots per
  row, 1.30 GPU-h of transcription, 437 steps = 1 epoch, ≈ 21.5 GPU-h per seed).
