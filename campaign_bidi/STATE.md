# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 7 — 2026-12-31 19:10, model claude-opus-5. Submissions **2 of 2** (both CPU, 0 GPU-h). GPU-hours:
**14.2 spent, 0 running — 14.2 of the law's 30**. Cells 7 of 12. Woken by the owner's REQUEST.
**The campaign is finished: gate 1 is read, the answer is no, and the seed rule closes it at one seed.**

## What this wake did
The owner answered the open question with "yes" (`REQUEST` 2026-12-31 18:52 = option 1 of `BLOCKED.md`): the
control is **this campaign's own reading of the reference model**, made by the same script on the same machine.
I executed it — two CPU cells, 0 GPU-h, 14 s and 3 s — and gate 1 now has its number. It is negative on both
deciding sets, so the law's seed rule closes the campaign at one seed; seed 43 (12.2 GPU-h) was never launched.
`docs/bidi_results.md` was rewritten with the answer, the twelve pairings and the scope limits; the deliverable
page was refreshed; the siblings were told (news `nf01939`); `REQUEST` was archived and the answered
`BLOCKED.md` deleted. No GPU job was launched or killed. Nothing in `scripts/` or `pisco/` was touched
(`CAMP_PATCH_LINES=0`).

## TL;DR — the answer (readable as an email)

**A bidirectional compressor — the memory slots of a chunk seeing each other instead of only what came before —
does not give the decoder better slots. On out-of-domain text read in 256-token chunks it scores 0.20 points
LOWER than the same recipe with today's causal mask (93 questions won against 96 lost of 1,500); on multi-hop
text it scores 1.33 points lower. The bar, written before any cell ran, was +1.5 points. The text chains keep
the causal compressor. 14.2 of the 30 GPU-hours were spent; the second seed was not trained because a change
that is below zero at the first seed cannot reach a bar that needs both seeds positive.**

### Settled
- **GATE 1 REGISTERS NO GAIN AT SEED 42** (job 210256, verdict `best`, CPU, 0 GPU-h, COMPLETED 0:0 in 14 s;
  evidence `expQ/bidi/gate1/pooled.md` and `expQ/qgen/cpu_210256.out`). Judge accuracy, n **1,500 paired
  questions** per set, arm B minus the control read of the reference (job 208765, same launcher, same node
  homer-012): out-of-domain text in 256-token chunks **−0.002 = −0.20 pt**, 95% CI [−1.9, +1.5] pt; multi-hop
  text at 10 paragraphs **−0.013 = −1.33 pt**, CI [−3.1, +0.5] pt. Both inside the law's ±1.5 pt band
  ("nothing is a result"), **neither above 0**.
- **The deciding set's exact counts** (job 210257, verdict `best`, 3 s): arm B .721 against the control .723,
  **93 won / 96 lost = net −3 questions of 1,500**, SE 0.009, CI [−0.019, +0.017], **McNemar p 0.884**. Per
  source (250 questions each, pt): BioASQ +1.2, DROP +0.8, DuoRC −1.2, RACE −0.4, RelationExtraction −0.4,
  TextbookQA −1.2 — no source moves beyond its own interval. The arm was put FIRST on the command line, so the
  printed `diff` IS B − R (known_issues row 89).
- **The seed rule therefore closes the campaign at one seed** (`CAMPAIGN.md:33`, owner 2026-12-30): seed 43 runs
  only if seed 42's B − R is above 0 on one of the two sets. It is not. Written as the law prescribes: *no gain
  registered at one seed (n 1,500 per set); the chains keep the causal compressor.*
- **Reported, deciding nothing — against the RECORDED reference read** (the control the law originally named):
  out-of-domain text in chunks **+0.33 pt** (net +5 of 1,500), multi-hop text **−0.87 pt** (net −13),
  out-of-domain text one chunk **−1.07 pt** (net −16). Same answer either way.
- **The offset between the two readings of the SAME reference model, re-derived with the validated instrument**:
  **+0.53 pt** on out-of-domain text in chunks (net +8 of 1,500, CI [−0.2, +1.3]) and **+0.47 pt** on multi-hop
  text (net +7, CI [−0.1, +1.1]). This reproduces gate 0(e)'s finding with `scripts/paired_judge.py`'s own
  statistics instead of an inline computation, and is why the owner's choice of control mattered.
- **Gap to the uncompressed decoder on the same questions** (owner's good-enough bar 2 pt — **not met, and not
  met by the causal reference either**): arm B **+8.6 pt** (out-of-domain text in chunks), **+8.7 pt** (one
  chunk), **+10.8 pt** (multi-hop text); the reference's own gaps are +8.9 and +9.9 pt.
- **The instrument was re-derived on these same files in the same job** (blocking control, `CAMPAIGN.md:55`):
  uncompressed minus the reference recovers **+8.9** and **+9.9 pt** exactly, every file paired with itself gives
  **0.000** on all twelve lines, `RESULT pooled_controls=PASS`.
- **Arm B seed 42's READ is healthy on every line** (job 208940, verdict `best`): COMPLETED exit 0 in
  **03:09:36** on one A100 (homer-012) = **3.16 GPU-h**. 3 of 3 parts rc=0; **1,500 of 1,500 rows judged in
  each**; `unparseable: 0` three times; **0** `exceeds` in the log; **0** NaN / OOM / traceback / CUDA error over
  5,206 lines; **0 answers at the 512-token cap** (longest 740 / 706 / 632 characters); all **nine** code md5s
  equal the control read 208765's. Read WITH its mask (`checkpoint bidi_slots = True`, `[bidi] loaded … 
  bidi_slots=True bidi_pairs=True` in all three parts). Its own judge accuracy: **72.07 / 71.93 / 70.40 %**
  (out-of-domain text chunked / one chunk, multi-hop at 10 paragraphs), at 8 tokens per slot and 54.6 / 53.3 /
  177.3 slots per question. Evidence `expQ/bidi/health/armB_s42_read_208940.txt`.
- **Arm B seed 42 is TRAINED and healthy** (job 208747, verdict `best`): COMPLETED exit 0 in 08:40:25 on
  homer-012 = **8.67 GPU-h**, **781 of 781 steps = epoch exactly 1 = 99,936 question rows**, `[config_check] 5
  difference(s), 0 unexpected -> OK`, **0** NaN / inf / OOM / traceback in 4,486 lines, training loss 0.7596 →
  0.5709 (mean of the last 10 points 0.5911, below its own first point), `RESULT … bidi_slots=true model=saved`.
- **It really was trained with the new mask** (job 208938, verdict `best`, 0.10 GPU-h): `RESULT gate_b=PASS
  flag_saved=True off_maxdiff_fp32=0 off_maxdiff_bf16=0 kernel_min_cos_fp32=1.000000 pad_min_cos=1.00000` on 64
  passages / 1,749 slots.
- **Reported, never a health condition and NOT the answer** (`CAMPAIGN.md:57`): on the **trained** model the mask
  barely moves the slots any more. Slot cosine mask ON against OFF, fp32, 1,749 slots: **median 0.9987, minimum
  0.8775, 0.7% under 0.99** (job 208938) against **median 0.9713, 91.0% under 0.99** on the start model (job
  208673); the finished causal reference sits at 0.9909 (208678), the 20-step bidirectional smoke at 0.9993
  (208677). Read together with the judge result: after one bidirectional epoch the slots no longer depend on
  seeing their neighbours, and the answers do not change.
- **Reported, decides nothing** (owner 2026-12-24, a loss decides nothing). Against the same recipe run causally
  (reference `ft_S2_s42`, job 205740, same 781 steps, same rows, same lr): training loss first point 0.7596 vs
  0.7603, last 0.5709 vs 0.5710, mean over the run 0.6169 vs 0.6166, held-out at epoch 1 0.5718 vs 0.5834 (n =
  64 rows). Point by point over the 15 logged points: only **3 of 15** within 0.001, largest gap **0.0120**, mean
  |gap| 0.0040, mean signed +0.00046 (`expQ/bidi/health/curve_points_208747_vs_205740.txt`).
- **Gate 0(a) PASSES** (job 208746, CPU, 0 GPU-h, `expQ/bidi/gate0/instrument.txt`) and was re-derived this wake
  inside job 210256; **gates 0(b), 0(c), 0(d) passed before arming** (jobs 208654–208704, commit 0936ef1): flag
  off = today's model, largest slot difference **0** in fp32 and bf16 over 1,749 slots; flag on, text positions
  unchanged (**0**); the two attention code paths agree to minimum slot cosine **1.000000** fp32 (bar 0.9999); no
  padding leak (**1.000000**, bar 0.999); 6 of 6 unit tests; two 20-step smokes saving a model that carries its
  arm.
- **GATE 0(e) DID NOT MEET ITS BAR, and the owner settled what to do about it** (job 208765, verdict `closed`,
  2.22 GPU-h, healthy on every line): the **same** reference model read by this campaign's launcher differs from
  its recorded read by **30 of 1,500** verdicts on out-of-domain text in chunks and **19 of 1,500** on multi-hop
  text (bar: 0 each); 289 and 202 of 1,500 answer TEXTS differ. Owner's answer, `REQUEST` 2026-12-31 18:52
  ("yes" to option 1): pair arm B against **this** read, not against the recorded one. Done; both readings are
  in the deliverable.
- **provisional: the cause of that difference is not this campaign's code, not the judge, not the inputs and not
  the graphics card.** The code and card halves are measured with the campaign's own checked tools; the judge and
  input halves came from an inline computation in a tick log, not from `scripts/paired_judge.py`, so they stay
  provisional. Measured at 0 GPU-h: the judge (0 of 1,211 identical answer texts flip on out-of-domain text, 1 of
  1,298 on multi-hop), the inputs (`mems_used` and `decoder_prompt_tokens` identical on 1,500/1,500 in both
  sets), the code path (flag off calls `super().compress`, `scripts/bidi/bidi_pisco.py:94-95`; gate 0(b)(i) max
  |Δ| **0** in fp32 and bf16), the card (0 of 1,500 either way).
- **provisional: what is left is the machine** — the recorded read 206055 ran on **homer-010**, this campaign's
  on **homer-012** (`expQ/bidi/gate0/nodes.txt`); the answers agree for ~100 characters and then split. **Not
  proven**: it is elimination plus a plausible signature, and the node is still confounded with the five-day gap
  and with the executed wrapper. Proving it would cost one 2.2 GPU-h re-read pinned to homer-010, which the
  owner's answer made unnecessary.
- **provisional: the physical graphics card does not move a read** (measured this campaign, 0 GPU-h): same model,
  same 1,500 **page** questions, same node homer-010, two different A100 cards (jobs 196288 vs 196714) — 0 of
  1,500 answer texts and 0 of 1,500 verdicts differ, judge accuracy 65.00 against 65.00. Provisional because it
  is one card pair on one model and on page questions, not on this campaign's text sets (`expQ/bidi/gate0/cards.txt`).
- **provisional: the project's "a re-read changes 0 verdicts" was a cross-CARD test on one machine, never a
  cross-NODE one** (`docs/lost_questions.md` section 3). The measured pair is confirmed; the mapping of those
  table rows to jobs 195853 / 196288 / 196714 is inferred from done-markers, not recorded, so the claim stays
  provisional.
- **Three ✗ jobs of this label are the pisco chat's pre-arming debugging, closed, never to relaunch**:
  208655 / 208656 (config check FAIL exit 3, superseded by 208663 / 208664) and 208657 (out of memory, two fp32
  models on one 80 GB card, superseded by 208662 / 208673 / 208703).

### Open
- **Nothing. The campaign is CLOSED and on standby** (`STAND-DOWN` written 2026-12-31; the crontab is untouched,
  the owner runs `expmon campaign disarm` when convenient). Gate 1 is read, the seed rule closed the second
  seed, the deliverable carries the one answer with gate 2's page limit, and the stop rule of `CAMPAIGN.md:109`
  is met. Close-out done this wake: `REPORT.md` / `REPORT.json`, `RETRO.md` (Lessons + the read-only reviewer's
  findings), `SYNC.md` (**the owner pastes this one into `~/.claude/SYNC.md` — a wake may not**), the retro
  journal line, `display_bidi.html`, and news `nf01939` to the sibling campaigns.
- **What this result does NOT close**, stated in the deliverable so nobody over-reads it: (i) a compressor
  **pretrained** bidirectionally from the start — the mask here reached 8 of 32 layers of a causally pretrained
  compressor, for one 781-step question finetune; (ii) **pages** — the mechanism has never been run on an image
  row (gate 2 is a written limit, not a cell); (iii) mechanisms 2 to 4 (whole-chunk bidirectional, a pure
  attention backbone, the `<MEM>` mixer), each its own owner question. Each needs the owner's go-ahead
  (`CAMPAIGN.md:77`); none is proposed by this wake.

## Owned jobs (jobid | arm | state | elapsed | note)
- 210256 | gate 1, the twelve pairings | COMPLETED 0:0, 00:00:14 homer-014 | 0 GPU-h, CPU | verdict `best`
- 210257 | gate 1, the deciding set's exact counts | COMPLETED 0:0, 00:00:03 homer-014 | 0 GPU-h, CPU | `best`
- 208940 | B seed 42, the read | COMPLETED 0:0, 03:09:36 homer-012 | 3.16 GPU-h | verdict `best`
- 208938 | B seed 42, saved-model check | COMPLETED 0:0, 00:06:11 homer-011 | 0.10 GPU-h | verdict `best`
- 208747 | B seed 42, the training | COMPLETED 0:0, 08:40:25 homer-012 | 8.67 GPU-h | verdict `best`, 781/781
  steps = 1 epoch = 99,936 rows
- 208765 | gate 0(e) read-path check, now the CONTROL read | COMPLETED 0:0, 02:13:23 homer-012 | 2.22 GPU-h |
  verdict `closed`: bar not met, files kept and used as the control on the owner's word
- 208746 | gate 0(a) instrument | COMPLETED exit 0, < 2 min | 0 GPU-h, CPU | verdict `best`
- Pre-arming G0 cells 208654 / 208662 / 208663 / 208664 / 208672 / 208673 / 208674 / 208675 / 208676 / 208677 /
  208678 / 208679 / 208680 / 208703 / 208704: all carry a verdict (14 `best`, 208676 `closed` as superseded).

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208752 is campaign passes' four-pass training; 204808 the expmon daemon; 198427 the Reranking project;
  210252 (`pagefast_yesno`) is a pisco chat's own cell. Campaign textonly's last two cells (208610 / 208611)
  have ended and were never touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (208654–208704) | DONE, all verdicts recorded | none |
| G0a. the instrument | **PASS** (208746), re-derived inside 210256 | none |
| read-path check, gate 0(e) | **FAIL on its bar**; the owner made this read the control (208765) | none |
| B. seed 42, the training | **TRAINED and healthy** (208747), **arm proven** (208938) | none |
| B. seed 42, the read | **DONE, healthy, and now PAIRED** (208940 vs 208765) | none |
| B. seed 43 | **never launched** — the seed rule forbids it (seed 42's B − R is below 0 on both sets) | none |
| R, the control | **settled** by the owner, 2026-12-31: job 208765 | none |
| gate 1 | **READ: no gain registered at one seed** (210256 / 210257) | none — campaign closes |

## Health evidence (numbers, not adjectives)
- 210256: `RESULT pooled_controls=PASS`, twelve lines each with `self-pair 0.000 ok`, the two expect-bearing
  lines recovering +0.089 and +0.099; `=== EXIT CODE 0 ===`. Table `expQ/bidi/gate1/pooled.md`, log
  `expQ/qgen/cpu_210256.out`, spec `campaign_bidi/gate1_pairs.tsv`.
- 210257: `[paired_judge] n: A 1500, B 1500, paired 1500`; `ALL 1500 0.721 0.723 -0.002 0.009 [-0.019, +0.017]
  93 96 0.884`; `=== EXIT CODE 0 ===`. Log `expQ/qgen/cpu_210257.out`.
- 208940: `=== eval_bidi set 1/2/3 rc=0` at log lines 1750 / 3487 / 5205; `unparseable: 0` at 1748 / 3485 / 5203;
  `grep -ciE "nan|out of memory|traceback|cuda error"` = **0**; nine md5s at log lines 1–9 equal 208765's.
  Full list `expQ/bidi/health/armB_s42_read_208940.txt`.
- 208747: `781/781 [8:38:28<00:00, 39.83s/it]`, `{'train_runtime': '3.111e+04', 'train_loss': '0.6169',
  'epoch': '1'}`, `[config_check] 5 difference(s), 0 unexpected -> OK`, `=== EXIT CODE 0 ===`. Full list
  `expQ/bidi/health/armB_s42_208747.txt`.
- Budget: **14.2 GPU-h spent** (2.22 + 8.67 + 0.10 + 3.16), 0 running, **of 30**; this wake spent **0** (both
  cells are CPU). Seed 43 would have added 12.2 and was not run. Cells **7 of 12**. The tick's counter says
  15.7 GPU-h over 23 runs of this label: that is these 14.2 plus the **1.6** the pisco chat spent on the
  pre-arming G0 cells, which `CAMPAIGN.md` places outside the 30.

## Method notes a reader should not have to re-derive
- **Two frozen tools split a pairing gate.** `scripts/spread/slice_pairs.py --pooled <spec>.tsv` runs any number
  of pairs in ONE CPU cell with a self-pair control per line, but prints no McNemar and only 3 decimals;
  `scripts/paired_judge.py A.json B.json` runs one pair with the exact McNemar, won/lost and per-source split.
  Spend one cell on each. The spec is data, so it may be written while `CAMP_PATCH_LINES=0`.
- **Put the ARM first on a `paired_judge` line** and the printed `diff` is arm − control, the direction the law
  states its bar in. Say which way round you did it (known_issues row 89).
- **Derive net question counts from the two marginals × 1,500**, never from the rounded 3-decimal difference
  (known_issues row 115): −0.20 pt is exactly −3 questions of 1,500, −1.33 pt exactly −20.
- **`--nodelist` pins the node, never the card — and that is enough.** Two A100s of one node gave byte-identical
  reads; two nodes did not (30 / 19 of 1,500 verdicts, ~0.5 pt). A read whose GPU UUID differs from its
  control's is not a reason to relaunch.
- **Hold the machine constant when pairing a fresh read against a recorded one.** Either pin both
  (`--nodelist`) or re-read the control beside the arm (≈ 2.2 GPU-h for the two text sets).
- **Never describe a training CURVE from its endpoints and its mean** — dump the points side by side first.
- **A trained model's slots stop caring about the mask** (0.9713 start → 0.9987 after a bidirectional epoch,
  0.9909 after a causal one). Reported, never a health condition.
- **A missing loss line is not a fault.** Both launchers run `pixi run python` without `-u`, so the Trainer's
  stdout is block-buffered; the first eight loss points appear in one burst near step 400.
- `expQ/bidi/ref_S2_s42/model` is a symlink to `expQ/textonly/ft_S2_s42/model`; `eval_mm_4b.sh` takes
  `dirname "$CKPT"`, so the control read's files land under `expQ/bidi/` and campaign textonly's are only read.

## Blockers / needs the owner
**None.** The owner's question was answered on 2026-12-31 and executed this wake; `BLOCKED.md` is deleted and
`REQUEST` archived under `campaign_bidi/ticks/`. The campaign has nothing left to launch, decide or ask.
