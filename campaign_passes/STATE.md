# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 25 · 2027-01-01 18:00 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the four-pass training finished, so gate 1 opened

Woken because my own `wake-when job:208752 max 16h` was met — the training ended. **1 submission** (cap 1),
**≈ 2.2 GPU-h committed**, no code written or edited (`CAMP_PATCH_LINES=0`), no job killed, no owner file touched.

Done this wake: the four-pass training was health-listed line by line and given its verdict; the first half of
gate 1 (the page rebuild) was launched; the law was TIGHTENED with one clarification about which model arm B is
measured against; the owner-facing write-up and this file were rewritten.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **TWO PASSES OF PAGE PRETRAINING BEAT ONE ON DOCUMENT ANSWERS: +2.08 pt judge accuracy**, pooled over two
  finetune seeds (10,000 question-seed pairs on `eval_data/mm_docqa_5000_bal_1m`, **.687 against .667**,
  [+1.37, +2.83], 844 won / 636 lost, McNemar p < 0.001; `expQ/passes/gate2_pooled_A_minus_D_10000.txt`,
  jobs 208587 / 208588 against 206673 / 206773), both seeds positive (**+2.64** and **+1.52**). The owner's bar
  (2026-12-28) is pooled ≥ +1.0 pt with both seeds above 0; it also clears the +2.0-pt reading this law carried
  until that day. A read-only verifier re-derived every number of this measurement from the named files, twice.
- **FOUR PASSES NOW EXIST AND THE TRAINING IS HEALTHY ON EVERY LINE** (job 208752, **64.05 GPU-h**, 2 d 16 h on
  one A100, **restart 0**, one single segment): 4,978 / 4,978 optimizer steps = **318,578 rows = 2 of 2 passes
  of this continuation = overall pass 4 of 4**, final epoch exactly 2.0, reported `train_loss` 0.7574.
  **0 NaN and 0 inf among 527 logged loss points** (range 0.6061–0.9369, last-10 mean 0.7462, largest gradient
  norm 18.91), 0 traceback, 0 out-of-memory, 0 CUDA error in 7,105 log lines, config check **2 differences /
  0 unexpected** (both allowed by the law: number of passes, start model), the task-mix line on all four data
  workers reproducing the control's mix (text 53%, image autoencoding 20.5%, describe 14.2%, find 9.4%, image
  continuation 4.9%), model written to `expQ/passes/B/model`. **Health only — it says nothing about passes.**
- **provisional: as a RECIPE, "run stage 2 for two passes" still needs ONE repeat.** The finetune is replicated
  (seeds 42 and 43 on each side); the **page pretraining is not** — each side rests on ONE stage-2 run (seed 43):
  the two-pass run 206620 against the one-pass run campaign `firstshot` left on disk. Price of the missing
  repeat: **≈ 64 GPU-h for a second-seed stage-2 run, plus ≈ 22 GPU-h for its two finetunes**
  (`docs/passes_results.md`, section "One replicate is missing, by design"). Nobody has run it; this campaign
  cannot fund it.
- **GATE 2'S GUARDS: NOT ONE OF THE SIX HOUSE SETS LOSES, AT EITHER SEED** (jobs 208589, 208600). Eleven of the
  twelve whole-set numbers are positive; the single negative is photographs at seed 43, **−0.4 pt** [−2.3, +1.5]
  (n 1,500, 92 won / 98 lost, p 0.717) — the rule needs a ≥ 1-pt loss with the CI wholly below 0, so it does not
  fire. Pooled: photographs **+0.000 pt** (180 won / 180 lost of n 3,000), single-passage text +1.2, HotpotQA at
  10 paragraphs +2.9, house documents +3.4, held-out documents +3.7, charts +2.2 (all judge accuracy, pt).
- **COMPRESSION IS HELD CONSTANT AT 107.10 slots per page, 8 tokens per slot**, identical to the decimal in all
  four deciding reads (`expQ/passes/armC_slots_per_page.txt`: 2,141,991 slots over 20,000 pages). None of the
  gain is bought with slots.
- **GATE 1(ii), BEFORE ANY FINETUNE, THE GAIN IS ALREADY THERE: +2.9 pt on documents** (job 208640, 1.52 GPU-h;
  `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`): `mm_docqa_1500_1m` **.633 against .603** [+0.7, +5.0],
  161 won / 117 lost, McNemar p 0.010; photographs +0.1 pt (p 0.941); single-passage text +0.1 pt (p 1.000).
- **THE PRE- AND POST-FINETUNE DIFFERENCES ARE NOT COMPARED BY ANY TEST** (different model pairs). What is
  stated: the head start **did not vanish** — campaign `firstshot`'s new dataset led by **+2.3 pt** on documents
  before its finetune (judge 60.3 against 58.0, n 1,500, [+0.1, +4.5]; **job 204653**, label `evalcheck`, ledger
  2026-12-24, `EXPERIMENTS.md:2572`) and ended at −0.9 / 0.0 pt after it; here +2.9 pt before is followed by
  +2.08 pt pooled after. *(The verifier could not trace this +2.3 pt figure last wake; the job and ledger line
  above are its source, found this wake.)*
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321), share of the reference
  page's words rebuilt from the slots alone, 360 gold document pages, paired page by page: **.794 against .749**
  [+2.3, +6.7], 210 better / 88 worse, sign p 1.2e-12. On **100 dense PDF pages no stage 2 ever trained on**:
  **+12.7 pt** [+8.9, +16.6], 87 better / 13 worse. Null control (the control's file against itself) **+0.000 pt**.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (360 pages, reported, deciding nothing): numbers with
  both neighbours in order **44.9 → 52.8 = +7.9 pt** [+5.4, +10.4] (n 330); numbers rebuilt +3.5; numbers with
  their label words +6.7; capitalised names in order +6.2. Shuffle floors 7.1 / 7.7%.
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on the 5,000 questions (uncompressed .817
  against .691 and .684). The owner's "good enough" bar is within 2 pt, so a second pass closes about a seventh
  of the gap and the compressed model is still well outside that bar.
- **THE OLD / NEW SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`gate2_pooled_splits.txt`): older
  questions (n 3,730) **+3.49 pt** [+2.23, +4.72], new questions (n 6,270) **+1.24 pt** [+0.30, +2.12].
- **ARM A IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no preemption): 4,978
  of 4,978 steps = **318,578 rows = 2 of 2 passes**, final epoch exactly 2.0; 0 NaN / inf in 527 logged points;
  0 OOM; 0 traceback; config check 1 difference / 0 unexpected. Its two finetunes (208419, 208456) each ran
  437 of 437 steps = 27,968 rows = 1.0 epoch, config check 3 differences / 0 unexpected, 0 NaN.
- **THE YARDSTICK PAIRS — arm C is CLOSED** (206673, 206773): the 1,500 gating rows inside the 5,000 give back
  each control model's stored 1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive
  uncompressed minus control **+15.2 / +14.8 pt** (bar ≥ +10). Two seeds of one recipe differ by only +0.4 pt
  [−0.6, +1.3] on this set, so the pooled +2.08 pt is five times the seed spread.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0 → 44.9% = +5.9 pt [+2.8, +9.1]
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floors 6.0 / 6.2 / 7.2% (bar ≤ 10).
- **ARM B'S TWO PLUMBING CELLS BOTH PASS, AT 0.43 GPU-h IN TOTAL.** Config check 208750 (0 GPU-h, CPU): exactly
  2 differences from the one-pass control recipe, both allowed and both listed in the law. Smoke 208751:
  **20 of 20 steps**, COMPLETED 0:0 in 00:25:50 on one A100 = **0.43 GPU-h**, train_loss 0.7872, 0 NaN / inf,
  config check 3 differences / 0 unexpected, arm D's task mix. Plumbing only — it decides nothing about passes.
- **ARM B PAIRS WITH ARM A ON TRAINING CODE**: the seven training-code md5s printed by arm B's own training job
  are identical to arm A's run 206620 — `0c35864a 6edaec6d 2a1cc007 5a8bb256 c3ddfd97 62303305 29ad1852`
  (`expQ/passes/pt_passes_208752.out` lines 6-12 against `pt_passes_206620.out` lines 6-12). Its reads pair too:
  23 of 23 code-md5 checks came back SAME last wake (`expQ/passes/armB_pairing_preflight.txt`), and the ten
  recall md5s were re-checked this wake at launch time — still 10 of 10 identical to job 208321's. No control
  re-read is owed.
- **THE SIBLING CAMPAIGNS WERE TOLD ARM A'S RESULT**: news items `na03600` (the +2.08 pt decision with its guards
  and slot count) and `nc4767d` (the head start survived the finetune here, unlike campaign `firstshot`'s new
  dataset), posted 2026-12-31 to `pisco` and recorded in `.expmon/campaign/passes/news.auto.json`. *(Whether
  `bidi` and `textonly` actually read them is not checkable from disk — their `news.seen` holds only a timestamp
  cursor — so the earlier claim "read by bidi and textonly" is withdrawn; both campaigns are switched off now.)*

**Open, and running**

- **GATE 1(i) FOR ARM B — THE PAGE REBUILD.** Job **211464**, launched this wake, RUNNING on homer-012,
  `scripts/passes/recall_passes.sbatch` unedited, `-p gpu-be --exclude=homer-[005-009] --time 2:40:00`
  (measured: job 208321 is this exact shape — 360 gold pages + 100 held-out dense pages + the plumbing pass —
  and took 02:13:34; × 1.25 rounded up). Two specs in ONE job so both rebuilds are made on one node:
  `b_docqa` (360 gold document pages of `mm_docqa_1500_1m`, 120 per source — the deciding half) and
  `b_heldout` (100 held-out dense PDF pages — reported only, the memorisation read). Expect ≈ 2.2 GPU-h.
- **GATE 1(ii) FOR ARM B — the answer read with no finetune — IS NOT LAUNCHED YET**: the per-wake submission cap
  is 1 and it was spent on 211464. It goes out next wake (`scripts/longdoc/eval_seq.sbatch`, `MNT=512
  PX=1003520`, the launch line of job 208640 with only the model path changed, ≈ 1.5 GPU-h).
- **The training-loss curve of the four passes, HEALTH ONLY — a loss alone decides nothing (owner).** Stored and
  re-derivable: `expQ/passes/armB_curve_vs_armA_final.txt`, built from both runs' `trainer_state.json`
  (497 logged points each). Mean training loss over each whole pass of the 159,353 rows: pass 1 **0.9446**,
  pass 2 **0.7993** (arm A), pass 3 **0.7793**, pass 4 **0.7353** (arm B). Pass 3 − pass 2 = −0.020,
  pass 4 − pass 3 = −0.044. Arm B's learning-rate schedule restarts at pass 3, so these are NOT comparable rungs
  of one curve, and none of this is evidence about answers.

**Waiting on the owner**

- **Nothing.** No question is open; the law's single owner checkpoint was reached, asked and answered on
  2026-12-30 ("run four passes, take your recommendation").

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 211464 | **B, gate 1(i): page rebuild — THE LIVE CELL** | RUNNING | launched 17:5x | 360 gold + 100 held-out dense pages, 2 specs, 1 job | ≈ 2.2 GPU-h expected, `--time 2:40:00`; 10/10 recall md5s pair with 208321 |
| 208752 | **B, four passes (continued) — THE MAIN CELL** | COMPLETED 0:0 | 2-16:03:12 | 4,978/4,978 steps = 318,578 rows = overall pass 4 of 4 | verdict `best`, **64.05 GPU-h**, restart 0 |
| 208751 | B, 20-step smoke | COMPLETED 0:0 | 00:25:50 | 20/20 steps, train_loss 0.7872 | verdict `best`, **0.43 GPU-h**, plumbing only |
| 208750 | B, config check (CPU) | COMPLETED 0:0 | 00:00:58 | 2 allowed differences, 0 unexpected | verdict `best`, **0 GPU-h** |
| 208640 | gate 1(ii) for ARM A, no-finetune read (report) | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0`, all judged | verdict `best`, 1.52 GPU-h; documents **+2.9 pt** |
| 208600 | gate 2, guards, seed 43 | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0` | verdict `best`, 1.77 GPU-h; no set loses |
| 208589 | gate 2, guards, seed 42 | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0` | verdict `best`, 1.76 GPU-h; no set loses |
| 208588 | gate 2, deciding read, seed 43 | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt** |
| 208587 | gate 2, deciding read, seed 42 | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt** |
| 208456 | A-ft, finetune, seed 43 | COMPLETED 0:0 | 10:58:33 | 437/437 steps = 27,968 rows | verdict `best`, 10.98 GPU-h |
| 208419 | A-ft, finetune, seed 42 | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows | verdict `best`, 11.16 GPU-h |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps | verdict `best`, 0.59 GPU-h |
| 208321 | A, gate 1(i): page rebuild | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out pages | verdict `best`, 2.23 GPU-h |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 = 318,578 rows = 2 passes | verdict `best`, 63.8 GPU-h |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps | verdict `best`, 0.42 GPU-h |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored | verdict `best`, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s | 00:00:00 | — | verdict `closed`, 0 GPU-h |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs are the expmon daemon (204808, unlabelled) and the Reranking project's
198427. None was touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** | none |
| **C. control reads** | **CLOSED** | none |
| **A. two passes** | **DECIDED: gate 1 and gate 2 both passed**, +2.08 pt pooled | none — a candidate recipe awaiting one stage-2 repeat (not funded here) |
| **B. four passes (continued)** | **TRAINED AND HEALTHY; gate 1(i) running** | read 211464 paired, launch gate 1(ii), then the stop-or-go call |
| follow-up: same training on NEW pages | **DEFERRED by the owner** ("wait for the new pages"): its own campaign, after arm B | none here; the page set still has to be built |

## The law was tightened this wake (allowed; never relaxed)
`CAMPAIGN.md`, gate 1, one added clarification **for arm B only**. The gate's text names the one-pass control as
the comparator — written when arm A was the only trained arm. Arm B *continues* arm A's model, so a comparison
with the one-pass control would be large whatever the two extra passes did, and the stop could never fire. The
addition: **for arm B the stop ALSO fires when BOTH readings against arm A are inside ±1.2 pt**, with the literal
rule against the one-pass control left in force beside it. This can only make the stop fire more often, which is
why it is a tightening and not a relaxation. Both pairings will be computed and both reported; the one against
arm A answers "does a third and a fourth pass add anything to the second". **Gate 2 needs no change**: arm A's
finetune reads on the 5,000 questions already exist (jobs 208587 / 208588), so both comparisons come free from
files on disk.

## The submission order from here, and why
1. **Next wake (when 211464 ends, ≈ 2.2 h): launch gate 1(ii)** — the four-pass model read with NO finetune on
   the 1,500 document questions (`scripts/longdoc/eval_seq.sbatch`, `MNT=512 PX=1003520`, job 208640's launch
   line with only the model path changed), ≈ 1.5 GPU-h. In the same wake, pair 211464's rebuild files at 0 GPU-h:
   B − A (the extra-passes question) and B − D (the law's literal text), both against
   `expQ/rebuild/recall/ref_docqa.json` through `scripts/longdoc/recall_pair.py`, plus the 100 held-out dense
   pages and `scripts/evalcheck/binding.py` for numbers in order.
2. **Then the stop-or-go call.** If BOTH gate-1 readings against arm A are inside ±1.2 pt, the law stops arm B
   before its finetunes: BLOCKED.md with the table, recommendation "stop", NEXT `waiting-owner`. `known_issues.md`
   row 1 applies in that case — a flat read before the finetune has NOT been shown to mean a flat result after
   it (campaign qv read +0.7 pt [−1.5, +2.9] with no finetune and gave +2.6 pt after one), so the BLOCKED.md
   must put both readings with their CIs beside that case and say whether paying the two finetunes is
   recommended anyway.
3. **Otherwise gate 2**: two finetunes (seeds 42 and 43, ≈ 22 GPU-h, a 20-step smoke first) and four reads
   (≈ 6.4 GPU-h), bar unchanged — pooled ≥ +1.0 pt with both seeds positive, no guard losing. A null is written
   "two more passes continued from the two-pass model did not move documents", never "four passes do not help"
   (`known_issues.md`, the schedule-restart row).

## Decisions taken by the wake itself this time
- **Arm B's training was health-listed from its own files before being called healthy**, not assumed: 527 logged
  loss values parsed and checked for NaN / inf, 7,105 log lines searched for traceback / out-of-memory / CUDA
  error, the config-check line read, the task-mix line read on all four workers, the saved model files listed.
- **Gate 1(i) was launched the same wake the training ended** (the cap allows one submission), with its `--time`
  taken from the measured twin job 208321, not guessed, and its ten recall code-md5s re-verified against that
  job at launch time.
- **The comparator ambiguity was settled in writing, in the law, before the data arrives** — not after seeing it.
- **The verifier's four provisional marks were worked through.** Two are now fixed: the firstshot "+2.3 pt before
  the finetune" figure has its source (job 204653, ledger 2026-12-24), and the unverifiable half of the
  news-posting claim ("read by bidi and textonly") is withdrawn. One is corrected: the missing-replicate price is
  ≈ 64 GPU-h for the stage-2 run **plus ≈ 22 GPU-h for its two finetunes**, not 64 in total. One stays
  provisional on purpose — no second stage-2 seed exists and this campaign cannot fund one.

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 208752`: COMPLETED 0:0, 2-16:03:12, homer-005, 1 × A100-SXM4-80GB = 64.05 GPU-h.
- `expQ/passes/pt_passes_208752.out`: `4978/4978 [64:00:43<00:00, 44.13s/it]`;
  `{'train_runtime': '2.304e+05', 'train_loss': '0.7574', 'epoch': '2'}`; `[config_check] 2 difference(s),
  0 unexpected -> OK`; `restart 0`; `=== EXIT CODE 0 ===`; 0 matches for `Traceback`, `out of memory`,
  `CUDA error`; 0 word-boundary matches for `nan` or `inf`.
- `expQ/passes/B/checkpoint-4978/trainer_state.json`: `global_step` 4978, `epoch` 2.0, 497 logged loss points.
- `expQ/passes/B/model`: `connector.pt` (84 MB), `decoder_state.pt` (1.9 GB), `compressor/`, `config.json`,
  written 17:31.
- New file this wake: `expQ/passes/armB_curve_vs_armA_final.txt`.
- Job 211464 RUNNING on homer-012 at 18:00, its log past model load.
- Disk 2.5 T free under the project (floor 200 G); 52 GPUs free cluster-wide at wake time.

## Spend
- **167.6 GPU-h of 210 finished over 20 runs** (103.5 before arm B's training + 64.05 for it), plus ≈ 2.2 GPU-h
  committed in flight by job 211464. **20 cells of the law's ≈ 26.**
- Arm B needs ≈ 6 more cells after gate 1(i): the no-finetune read, a finetune smoke, 2 finetunes, 2 six-set
  reads, 2 deciding reads — which takes the campaign to ≈ 27 cells. `CAMP_MAX_CELLS` is advisory, not enforced,
  and the law's own per-arm list already adds up to more than 26; flagged so the overrun stays visible.
- Projected total if arm B runs to a gate-2 decision: 167.6 + 3.8 (gate 1) + 22 (finetunes) + 6.4 (gate-2 reads)
  ≈ **200 of 210**, leaving ≈ 10 h of margin. If gate 1 stops arm B, ≈ 171 are spent.

## Deviations this wake, stated plainly
- **1 submission** (cap 1): job 211464, gate 1(i). No code written or edited (`CAMP_PATCH_LINES=0`); nothing is
  owed `--after-commit`. No job killed, no owner file created or deleted, nothing written under another label's
  directory.
- Files written: this file, `NEXT`, `CAMPAIGN.md` (the gate-1 tightening above), `docs/passes_results.md`
  (section 7 rewritten: arm B trained, its health, the per-pass loss table, the comparator paragraph, the
  budget), `display_passes.html`, `expQ/passes/armB_curve_vs_armA_final.txt`, three ledger entries
  (`expmon note` ×2, `expmon verdict`) and one `expmon probe`. `known_issues.md` unchanged — no new symptom was
  resolved this wake.

## Blockers / needs the owner
**None.** The campaign runs arm B unattended. The next owner-facing moment is either a gate-1 stop (which needs
his word to close the arm) or arm B's gate-2 result.
