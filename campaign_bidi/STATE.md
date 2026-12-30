# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 6 — 2026-12-30 13:10, model claude-opus-5. Submissions **0 of 2** (nothing left to launch). GPU-hours:
**14.2 spent, 0 running — 14.2 of the law's 30**. Cells 5 of 12. Woken because the read I was waiting on ended.
One question is still with the owner (`BLOCKED.md`, `expmon answer c133f3 "<answer>"`, 9 h old).

## What this wake did
Job 208940 — arm B seed 42's reading of the 4,500 questions — ended COMPLETED. Its health was checked line by
line against the law's list and recorded as a **health-only** verdict: **no score was paired with anything**,
because the open question decides which reading of the reference is the control. While checking it I found that
the node pin had not pinned the graphics card, tested whether that matters on files already on disk (**it does
not**), and wrote that into the deliverable, `known_issues.md`, the sibling campaigns and the owner's question.
No job was launched or killed. Nothing in `scripts/` was touched (`CAMP_PATCH_LINES=0`).

## TL;DR — where this leaves the question (readable as an email)

**The bidirectional model is trained, proven to be the arm it claims, and now read — all three healthy. Not one
number has been compared with another, and none will be until the owner picks the control reading. One free
measurement this wake removed the last doubt about the recommended option: two graphics cards in one machine
read identically, so pinning the machine was enough.**

### Settled
- **Arm B seed 42's READ is healthy on every line** (job 208940, verdict `best`): COMPLETED exit 0 in
  **03:09:36** on one A100 (homer-012) = **3.16 GPU-h**. 3 of 3 parts returned 0; **1,500 of 1,500 rows judged
  in each**; `unparseable: 0` three times; **0** `exceeds` in the log; **0** NaN / out-of-memory / traceback /
  CUDA error over 5,206 lines; **0 answers at the 512-token cap** (longest 740 / 706 / 632 characters); and all
  **nine** code md5s equal the control read 208765's. It was read WITH its mask — `checkpoint bidi_slots =
  True` and `[bidi] loaded expQ/bidi/ft_B_s42/model: bidi_slots=True bidi_pairs=True` in all three parts, the
  line that prevents the failure of 2026-11-02. Evidence `expQ/bidi/health/armB_s42_read_208940.txt`.
- **Reported, paired with nothing, deciding nothing — arm B's own judge accuracy** (↑ %, full system, n 1,500
  each, 8 tokens per slot): out-of-domain text in 256-token chunks **72.07** (54.6 slots per question),
  out-of-domain text one chunk **71.93** (53.3 slots), multi-hop text at 10 paragraphs **70.40** (177.3 slots).
  Mean answer 177.3 / 181.2 / 169.7 characters. By source and the full table: `docs/bidi_results.md` 2c.
- **THE PHYSICAL GRAPHICS CARD DOES NOT MOVE A READ; THE MACHINE DOES** (measured this wake, **0 GPU-h**, files
  already on disk). Same model (`expQ/rebuild/ft_P_s42/model`), same 1,500 page questions, same node homer-010,
  generation and judge code md5-identical, **two different A100 cards** — `GPU-0e3489bc…` (job 196288) against
  `GPU-26c8ba63…` (job 196714): **0 of 1,500 answer texts differ, 0 of 1,500 verdicts differ**, judge accuracy
  **65.00 against 65.00**, `mems_used` identical on 1,500 of 1,500. Against that, two different nodes
  (gate 0(e)) differ on 30 / 19 of 1,500 verdicts and ~0.5 pt. Evidence `expQ/bidi/gate0/cards.txt`,
  `docs/bidi_results.md` Table 1c. Posted to the siblings as news `n631f21`.
- **Why that mattered:** arm B's read was pinned `--nodelist=homer-012` to match the control read, but SLURM gave
  it a **different card** on that node (`GPU-cf109b63…` against `GPU-beb42a26…`, `expQ/bidi/eval_bidi_208940.out:17`
  and `…_208765.out:18`). The pin therefore still held the only thing that moves answers.
- **Corrected by that measurement** (wake 5 said it, this wake measured it): the project's "a re-read changes 0
  verdicts" (`docs/lost_questions.md` section 3) **was** a cross-card test on one machine and it passed — jobs
  196288 and 196714 sat on different cards of homer-010. It was never a cross-**node** test. That half stands.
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
  (208677). Read it as the numbers, not as a slogan: after a bidirectional epoch 0.7% of slots fall under cosine
  0.99 against 91.0% on the start model, while the causal reference still has 47.2% under 0.99 and 3.9% under 0.9.
- **Reported, decides nothing** (owner 2026-12-24, a loss decides nothing). Against the same recipe run causally
  (reference `ft_S2_s42`, job 205740, same 781 steps, same rows, same lr): training loss first point 0.7596 vs
  0.7603, last 0.5709 vs 0.5710, mean over the run 0.6169 vs 0.6166, held-out at epoch 1 0.5718 vs 0.5834 (n = 64
  rows). Point by point over the 15 logged points: only **3 of 15** within 0.001, largest gap **0.0120**, mean
  |gap| 0.0040, mean signed +0.00046 — the curves wander around each other with no direction
  (`expQ/bidi/health/curve_points_208747_vs_205740.txt`).
- **The measuring instrument works: gate 0(a) PASSES** (job 208746, CPU, 0 GPU-h). It reproduces all four
  recorded text differences to the printed digit and gives exactly 0.000 for a file paired with itself, n 1,500
  each: uncompressed decoder − text reference **+8.9 pt** [+6.6, +11.3] on out-of-domain text in 256-token chunks
  and **+9.9 pt** [+7.5, +12.5] on multi-hop text; uncompressed − page model **+9.5** (bar ≥ +5) and **+23.4**
  (bar ≥ +10). Evidence `expQ/bidi/gate0/instrument.txt`.
- **Gates 0(b), 0(c), 0(d) passed before arming** (jobs 208654–208704, commit 0936ef1): flag off = today's model,
  largest slot difference **0** in fp32 and bf16 over 1,749 slots; flag on, text positions unchanged (**0**); the
  two attention code paths agree to minimum slot cosine **1.000000** fp32 (bar 0.9999); no padding leak
  (**1.000000**, bar 0.999); 6 of 6 unit tests; two 20-step smokes saving a model that carries its arm.
- **GATE 0(e) DOES NOT MEET ITS BAR** (job 208765, verdict `closed`, 2.22 GPU-h, healthy on every line). The
  **same** reference model read by this campaign's launcher differs from its recorded read by **30 of 1,500**
  verdicts on out-of-domain text in 256-token chunks (.7227 vs .7173 = **+0.53 pt** [−0.20, +1.27], 19/11,
  McNemar p .200) and **19 of 1,500** on multi-hop text (.7173 vs .7127 = **+0.47 pt** [−0.07, +1.07], 13/6,
  p .167); **289 and 202 of 1,500 answer TEXTS** differ. Bar: 0 on each.
- **provisional: the cause is not this campaign's code, not the judge, not the inputs and not the card.** The
  code and card halves are measured with the campaign's own checked tools; the judge and input halves came from an
  inline python in a tick log, not from the gate-0(a)-validated `scripts/paired_judge.py`, so they stay
  provisional. Excluded by measurement at 0 GPU-h: the judge (0 of 1,211 identical answer texts flip on out-of-domain text, 1 of 1,298 on
  multi-hop), the inputs (`mems_used` and `decoder_prompt_tokens` identical on 1,500/1,500 in both sets), the code
  path (flag off calls `super().compress`, `scripts/bidi/bidi_pisco.py:94-95`; gate 0(b)(i) max |Δ| **0** in fp32
  and bf16), and now the graphics card (0 of 1,500 either way).
- **provisional: what is left is the machine.** Recorded read 206055 ran on **homer-010**, the campaign's read on
  **homer-012** (`expQ/bidi/gate0/nodes.txt`); the answers agree for ~100 characters and then split. **Not
  proven** — it is elimination plus a plausible signature. Proving it costs one 2.2 GPU-h re-read pinned to
  homer-010, which is option 2 of `BLOCKED.md`.
- **Three ✗ jobs of this label are the pisco chat's pre-arming debugging, closed, never to relaunch**:
  208655 / 208656 (config check FAIL exit 3, superseded by 208663 / 208664) and 208657 (out of memory, two fp32
  models on one 80 GB card, superseded by 208662 / 208673 / 208703).

### Open
- **One question with the owner, 9 h old** (`BLOCKED.md`, `expmon answer c133f3 "<answer>"`): which reading of
  the reference model arm B is compared against. Recommended, **0 extra GPU-h**: the reading this campaign's own
  launcher made (job 208765), with arm B's read on the same machine — which it is. The law's named alternative on
  a gate 0(e) failure, a causal twin at both seeds (≈ 24 GPU-h), does not fit the 30 and was declined by the
  owner on 2026-12-30 (`CAMPAIGN.md:68`). An update section was appended to `BLOCKED.md` this wake with the two
  new facts; the question itself is untouched.
- **Nothing is known yet about the question the campaign exists for** (does the new mask give better slots). No
  arm read has been scored against anything.
- **Nothing else in this law can move.** Seed 43 is gated on seed 42's `B − R` being positive, which is exactly
  the comparison the open question decides.

## Owned jobs (jobid | arm | state | elapsed | note)
- 208940 | B seed 42, the read | COMPLETED 0:0, 03:09:36 homer-012 | 3.16 GPU-h | verdict `best` (HEALTH ONLY)
- 208938 | B seed 42, saved-model check | COMPLETED 0:0, 00:06:11 homer-011 | 0.10 GPU-h | verdict `best`
- 208747 | B seed 42, the training | COMPLETED 0:0, 08:40:25 homer-012 | 8.67 GPU-h | verdict `best`, 781/781
  steps = 1 epoch = 99,936 rows
- 208765 | gate 0(e) read-path check | COMPLETED 0:0, 02:13:23 homer-012 | 2.22 GPU-h | verdict `closed`: bar not
  met (30 / 19 verdicts), files KEPT — the candidate control read
- 208746 | gate 0(a) instrument | COMPLETED exit 0, < 2 min | 0 GPU-h, CPU | verdict `best`
- Pre-arming G0 cells 208654 / 208662 / 208663 / 208664 / 208672 / 208673 / 208674 / 208675 / 208676 / 208677 /
  208678 / 208679 / 208680 / 208703 / 208704: all carry a verdict (14 `best`, 208676 `closed` as superseded).
  None is relaunched.

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208610 (`ft_to.sbatch`, RUNNING) and 208611 (`eval_seq.sbatch`, PENDING on its dependency) are **campaign
  textonly's last two cells**, named in this law's Mission: never touched, never re-read.
- 208752 is campaign passes' four-pass training; 204808 the expmon daemon; 198427 the Reranking project.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (208654–208704) | DONE, all verdicts recorded | none |
| G0a. the instrument | **PASS** (208746) | none |
| read-path check, gate 0(e) | **FAIL on its bar, cause narrowed to the machine, not proven** (208765) | the owner's answer `c133f3` |
| B. seed 42, the training | **TRAINED and healthy** (208747), **arm proven** (208938) | none |
| B. seed 42, the read | **DONE and healthy** (208940), **unpaired** | the owner's answer `c133f3`, then the pooled / per-seed pairings and `docs/bidi_results.md` Table 2 |
| B. seed 43 | not started | only if seed 42's `B − R` is positive on chunked MRQA or on HotpotQA (seed rule, owner 2026-12-30) — which cannot be computed before `c133f3` is answered. Needs its own control read (+2.2 GPU-h) |
| R, the control | **in question** | `c133f3` |

## Health evidence (numbers, not adjectives)
- 208940: `=== eval_bidi set 1/2/3 rc=0` at log lines 1750 / 3487 / 5205; `unparseable: 0` at 1748 / 3485 / 5203;
  `grep -ciE "nan|out of memory|traceback|cuda error"` = **0**; nine md5s at log lines 1–9 equal 208765's;
  longest answer 740 characters against a 512-token cap. Full list `expQ/bidi/health/armB_s42_read_208940.txt`.
- 208747: `781/781 [8:38:28<00:00, 39.83s/it]`, `{'train_runtime': '3.111e+04', 'train_loss': '0.6169',
  'epoch': '1'}`, `[config_check] 5 difference(s), 0 unexpected -> OK`, `=== EXIT CODE 0 ===`. Full list
  `expQ/bidi/health/armB_s42_208747.txt`.
- 208938: `[fp32] (i) flag OFF against the stock model: max |diff| over 1749 slots = 0 (bar 0)`;
  `flag as saved in the checkpoint: bidi_slots=True`; `RESULT gate_b=PASS gate_c=PASS flag_saved=True`.
- Budget: **14.2 GPU-h spent** (2.22 + 8.67 + 0.10 + 3.16), 0 running, **of 30**; this wake spent 0. If seed 43
  opens: + 8.67 + 0.10 + 3.4 + 2.2 (its own control read) = **28.6 of 30**, reserve 1.4. If that reserve is too
  thin at launch time, the lever is to drop the third read part (one-chunk out-of-domain text), which the law
  reports but does not decide on (−2.4 GPU-h, total 26.2).
- Cells used since arming: **5 of CAMP_MAX_CELLS=12** (instrument, read-path check, training, saved-model check,
  read). The tick's own counter says **15.7 GPU-h over 23 runs of this label**: that is these 14.2 plus the
  **1.6** the pisco chat spent on the pre-arming G0 cells, which `CAMPAIGN.md` places outside the 30.

## Method notes a reader should not have to re-derive
- **`--nodelist` pins the node, never the card — and that is enough.** Two A100s of one node give byte-identical
  reads (0 of 1,500 answers, 0 of 1,500 verdicts); two nodes do not (30 / 19 of 1,500, ~0.5 pt). A read whose GPU
  UUID differs from its control's is not a reason to relaunch. Every launcher here prints
  `GPU 0: … (UUID: …)` once per part, so the check is one `grep '^GPU 0:'`.
- **Hold the machine constant when pairing a fresh read against a recorded one.** Either pin both
  (`--nodelist`) or re-read the control beside the arm (≈ 2.2 GPU-h for the two text sets).
- **Never describe a training CURVE from its endpoints and its mean.** Wake 4 did and the verifier falsified it
  from the same logs. Dump the points side by side into a file first, then quote the largest gap, the mean gap
  and how many points meet whatever closeness is claimed.
- **A trained model's slots stop caring about the mask** (0.9713 start → 0.9987 after a bidirectional epoch,
  0.9909 after a causal one). Reported, never a health condition; it is a reading to explain whichever way the
  judge read lands.
- **A missing loss line is not a fault.** Both launchers run `pixi run python` without `-u`, so the Trainer's
  stdout is block-buffered; the first eight loss points appear in one burst near step 400.
- **The flag-off read path is a literal pass-through.** `BidiPISCO.compress` returns `super().compress(...)` when
  `bidi_slots` is false, so the control read 208765 ran today's model, not an explicit-mask control; a
  kernel-path control read would need `--config_override bidi_slots=true bidi_pairs=false`.
- `expQ/bidi/ref_S2_s42/model` is a symlink to `expQ/textonly/ft_S2_s42/model`; `eval_mm_4b.sh` takes
  `dirname "$CKPT"`, so the check's files land under `expQ/bidi/` and campaign textonly's files are only read.

## Blockers / needs the owner
- `BLOCKED.md` / `expmon answer c133f3 "<answer>"`, written 2026-12-30 04:35, updated 13:25, unanswered: which
  reading of the reference model arm B is compared against. **Everything else in the law is done.** The campaign
  spends nothing and decides nothing until that answer arrives.
