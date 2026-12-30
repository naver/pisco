# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 4 — 2026-12-30 09:40, model claude-opus-5. Submissions 2 of 2. GPU-hours: **11.0 spent, 3.4 running —
14.4 of the law's 30**. Cells 5 of 12. One question is still with the owner (`BLOCKED.md`, 5 h old).

## TL;DR — where this leaves the question (readable as an email)

**The bidirectional model is trained and proven to be the arm it claims. Its reading is running. Nothing has
been compared with anything, and nothing will be until the owner answers the one open question.**

**Settled**
- **Arm B seed 42 is TRAINED and passes every line of the law's health list** (job 208747, verdict `best`).
  COMPLETED exit 0 in 08:40:25 on one A100 (homer-012) = **8.67 GPU-h**, one segment, no requeue. **781 of 781
  optimizer steps = epoch exactly 1 = 99,936 question rows** of `maxoul/pisco_finetuning_data`. `[config_check]
  5 difference(s), 0 unexpected -> OK`, all five on the law's allow-list. **0** NaN / inf / out-of-memory /
  traceback / CUDA error in the 4,486-line log. Training loss 0.7596 at the first logged point → 0.5709 at the
  last, **mean of the last 10 points 0.5911**, below the run's own first point; `train_loss` 0.6169, held-out
  loss 0.5718 (n = 64 rows). `RESULT arm=B seed=42 rows=100000 bidi_slots=true model=saved`. Evidence
  `expQ/bidi/health/armB_s42_208747.txt`.
- **It really was trained with the new mask** (job 208938, verdict `best`, COMPLETED exit 0 in 6 min =
  **0.10 GPU-h**): `RESULT gate_b=PASS flag_saved=True off_maxdiff_fp32=0 off_maxdiff_bf16=0
  kernel_min_cos_fp32=1.000000 pad_min_cos=1.00000` on 64 passages / 1,749 slots. The law requires this before
  a cell can be scored — a model trained bidirectional and read causally is the failure of 2026-11-02.
- **Reported, never a health condition and NOT the answer** (law `CAMPAIGN.md:57`): on the **trained** model,
  turning the mask off barely changes the slots any more. Slot cosine, mask ON against OFF, fp32, same 64
  passages / 1,749 slots: **median 0.9987, minimum 0.8775, 0.7 % of slots under 0.99** (job 208938) — against
  **median 0.9713 and 91.0 % under 0.99 on the start model** (job 208673). The finished *causal* reference sits
  at 0.9909 (job 208678) and the 20-step bidirectional smoke at 0.9993 (job 208677). So a question finetune of
  either kind makes the slots largely independent of whether they were allowed to see each other. Table 1b of
  `docs/bidi_results.md`.
- **Reported, decides nothing** (owner 2026-12-24: a loss alone decides nothing). Against the *same* recipe run
  causally (the reference `ft_S2_s42`, job 205740, same 781 steps, same rows, same lr): training loss first
  point 0.7596 vs 0.7603, last 0.5709 vs 0.5710, mean over the run 0.6169 vs 0.6166, held-out at epoch 1
  0.5718 vs 0.5834 (n = 64 rows). The two curves differ by ≤ 0.001 at every one of the 15 logged points.
- **The measuring instrument works: gate 0(a) PASSES** (job 208746, exit 0, CPU, 0 GPU-h). On judged
  question-by-question files already on disk it reproduces all four recorded text differences to the printed
  digit and gives exactly 0.000 for a file paired with itself, n 1,500 pairs each: uncompressed decoder − the
  text reference = **+8.9 pt** [+6.6, +11.3] on out-of-domain text in 256-token chunks and **+9.9 pt**
  [+7.5, +12.5] on multi-hop text at 10 paragraphs; uncompressed − the page model **+9.5** (bar ≥ +5) and
  **+23.4** (bar ≥ +10). Evidence `expQ/bidi/gate0/instrument.txt`.
- **Gates 0(b), 0(c), 0(d) passed before the campaign was armed** (jobs 208654–208704, all now carrying a
  verdict, commit 0936ef1): flag off = today's model, largest slot difference **0** over 64 passages / 1,749
  slots in fp32 and bf16; flag on, text positions unchanged (**0**); the two attention code paths agree to a
  minimum slot cosine **1.000000** in fp32 (bar 0.9999); no padding leak (**1.000000**, bar 0.999); 6 of 6 unit
  tests; two 20-step smokes at 40 s/step saving a model that carries its arm.
- **GATE 0(e) DOES NOT MEET ITS BAR, AND THE CAUSE IS NOT THIS CAMPAIGN'S CODE** (job 208765, verdict `closed`,
  COMPLETED 0:0 in 02:13:23 on homer-012 = **2.22 GPU-h**, healthy on every line: both parts rc=0, 1,500/1,500
  rows judged in each, `unparseable: 0` twice, 0 `exceeds` in the log, mean answer 180.6 / 169.8 characters,
  six eval-code md5s equal the recorded read's). The **same** reference model read by this campaign's launcher
  differs from its recorded read by **30 of 1,500** verdicts on out-of-domain text in 256-token chunks (judge
  accuracy ↑ .7227 vs .7173 = **+0.53 pt** [−0.20, +1.27], won/lost 19/11, McNemar p .200) and **19 of 1,500**
  on multi-hop text at 10 paragraphs (.7173 vs .7127 = **+0.47 pt** [−0.07, +1.07], 13/6, p .167); **289 and
  202 of 1,500 answer TEXTS** differ. Bar: 0 on each. Excluded by measurement at 0 GPU-h: the judge (0 of 1,211
  identical answer texts flip on MRQA, 1 of 1,298 on HotpotQA), the inputs (`mems_used` and
  `decoder_prompt_tokens` identical on 1,500/1,500 in both sets) and this campaign's code (flag off calls
  `super().compress`, `scripts/bidi/bidi_pisco.py:94-95`; gate 0(b)(i) max |Δ| **0** in fp32 and bf16).
- **provisional: what is left is the machine.** Recorded read 206055 ran on **homer-010**, this one on
  **homer-012**; the answers agree for ~100 characters and then split. The node records are now in a file —
  `expQ/bidi/gate0/nodes.txt` — not only in a tick log (the verifier's point). Still **not proven**: proving it
  costs one 2.2 GPU-h re-read pinned to homer-010, which is option 2 of `BLOCKED.md`.
- **provisional: the project's "a re-read changes 0 verdicts" was never a cross-machine test.** The three jobs
  behind `docs/lost_questions.md` section 3 — **195853, 196288, 196714** — all ran on **homer-010**, the same
  node as the read they were compared with (`expQ/bidi/gate0/nodes.txt`). Weaker than it reads, and marked so
  in the deliverable: the three job numbers were recovered from the result files' done-markers, not from that
  document, and those three were **page** reads while gate 0(e) is a **text** read. Posted to the sibling
  campaigns as news `n0d8fea`.
- **Three ✗ jobs of this label are the pisco chat's pre-arming debugging, closed, never to relaunch**:
  208655 / 208656 (config check FAIL exit 3, superseded by 208663 / 208664) and 208657 (out of memory, two
  fp32 models on one 80 GB card, superseded by 208662 / 208673 / 208703).

**Open, and running**
- **Arm B seed 42's reading of the 4,500 questions: RUNNING** (job 208940, homer-012, started 09:52), held
  `afterok:208938` so no GPU-hour could be spent on a model whose arm was unproven, and **pinned
  `--nodelist=homer-012`**, the node of the control read 208765. Three parts: out-of-domain text one chunk,
  out-of-domain text in 256-token chunks (deciding), multi-hop text at 10 paragraphs; `MNT=512 PX=1003520`,
  wall 4:30:00 against a measured 3 h 10 for a three-part read. ≈ 3.4 GPU-h.
  **Its score will NOT be paired with anything until the owner answers** — see the next bullet and
  `known_issues.md`, last row.
- **One question with the owner, 5 h old** (`BLOCKED.md`, `expmon questions` id `c133f3`): which reading of the
  reference model arm B is compared against. Recommended, **0 extra GPU-h**: the reading this campaign's own
  launcher made (job 208765), with arm B's read on the same machine. The law's named alternative on a gate 0(e)
  failure — a causal twin at both seeds, ≈ 24 GPU-h — does not fit the 30 and was declined by the owner on
  2026-12-30. It did **not** come back under the owner's standing auto-accept rule (`CAMP_AUTO_ACCEPT_GPU_H=5`),
  which is consistent: changing the control of the deciding comparison is a choice of direction, so it is his.
- **Nothing is known yet about the question itself** (does the new mask give better slots). No arm read has been
  scored.

## Owned jobs (jobid | arm | state | elapsed | note)
- 208940 | B seed 42, the read | RUNNING homer-012 | started 09:52 | `-p gpu-be --exclude=homer-[005-009]
  --nodelist=homer-012 --dependency afterok:208938 --time 4:30:00`, `MNT=512 PX=1003520`; writes
  `expQ/bidi/ft_B_s42/eval/`; ≈ 3.4 GPU-h
- 208938 | B seed 42, saved-model check | COMPLETED 0:0, 00:06:11 homer-011 | 0.10 GPU-h | verdict `best`,
  `gate_b=PASS flag_saved=True`
- 208747 | B seed 42, the training | COMPLETED 0:0, 08:40:25 homer-012 | 8.67 GPU-h | verdict `best`, 781/781
  steps = 1 epoch = 99,936 rows
- 208765 | gate 0(e) read-path check | COMPLETED 0:0, 02:13:23 homer-012 | 2.22 GPU-h | verdict `closed`: bar
  not met (30 / 19 verdicts), files KEPT — the candidate control read
- 208746 | gate 0(a) instrument | COMPLETED exit 0, < 2 min | 0 GPU-h, CPU | verdict `best`
- Pre-arming G0 cells 208654 / 208662 / 208663 / 208664 / 208672 / 208673 / 208674 / 208675 / 208676 / 208677 /
  208678 / 208679 / 208680 / 208703 / 208704: all given a verdict this wake (14 `best`, 208676 `closed` as
  superseded). None is relaunched.

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208610 (`ft_to.sbatch`, RUNNING) and 208611 (`eval_seq.sbatch`, PENDING on its dependency) are **campaign
  textonly's last two cells**, named in this law's Mission: never touched, never re-read.
- 208752 is campaign passes' four-pass training; 204808 the expmon daemon; 198427 the Reranking project.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (208654–208704) | DONE, all verdicts recorded | none |
| G0a. the instrument | **PASS** (208746) | none |
| read-path check, gate 0(e) | **FAIL on its bar, cause diagnosed, not proven** (208765) | the owner's answer `c133f3` |
| B. seed 42, the training | **TRAINED and healthy** (208747), **arm proven** (208938) | none |
| B. seed 42, the read | RUNNING (208940) | when it ends: the law's read health list, verdict on HEALTH only. **No `B − R`, no pairing, until `c133f3` is answered** |
| B. seed 43 | not started | only if seed 42's `B − R` is above 0 on chunked MRQA or on HotpotQA (seed rule, owner 2026-12-30) — which cannot be computed before `c133f3` is answered. Needs its own control read (+2.2 GPU-h) |
| R, the control | **in question** | `c133f3` |

## Why arm B's read was launched while a question is open (the judgement of this wake)
The open question is about the **pairing**, not about the read. Of the four options in `BLOCKED.md`, three (pair
against this campaign's own control read; the same after proving the cause; a causal twin) all need arm B read
through `eval_bidi.sbatch`, and the first two want it on the **same node as the control read** — homer-012, which
is what it was pinned to. Only "stop the campaign" would make it wasted. The law also forbids an owner checkpoint
inside this exact step (`CAMPAIGN.md:77`: "none inside the test the owner chose … B at seed 42 … **their reads and
checks**") and keeps reads running while a question waits (`:78`). Gate 0(e)'s clause is "BLOCKED.md **before any
B read is read**" — BLOCKED.md exists and stands; the read is being *made*, its score is not being *consumed*.
The next wake records health only. Recorded as a row in `known_issues.md`.

## Health evidence this wake (numbers, not adjectives)
- 208747: `781/781 [8:38:28<00:00, 39.83s/it]`, `{'train_runtime': '3.111e+04', 'train_loss': '0.6169',
  'epoch': '1'}`; `grep -ciE "nan|out of memory|traceback|cuda error"` = **0**; `[config_check] 5 difference(s),
  0 unexpected -> OK`; `RESULT … bidi_slots=true model=saved`; `=== EXIT CODE 0 ===`. Full list:
  `expQ/bidi/health/armB_s42_208747.txt`.
- 208938: `[fp32] (i) flag OFF against the stock model: max |diff| over 1749 slots = 0 (bar 0)`;
  `[fp32] (iii) … minimum slot cosine 0.999999 (bar 0.999)`; `flag as saved in the checkpoint: bidi_slots=True`;
  `RESULT gate_b=PASS gate_c=PASS flag_saved=True`; `=== EXIT CODE 0 ===`.
- 208940: RUNNING on the pinned node; nothing read from it yet.
- Budget: **11.0 GPU-h spent** (2.22 + 8.67 + 0.10) **+ 3.4 running = 14.4 of 30**. If seed 43 opens:
  + 8.67 + 0.10 + 3.4 + 2.2 (its own control read) = **28.8 of 30**, reserve 1.2. If that reserve is too thin at
  launch time, the lever is to drop the third read part (one-chunk out-of-domain text), which the law reports but
  does not decide on (−2.4 GPU-h, total 26.4).
- Cells used since arming: **5 of CAMP_MAX_CELLS=12** (instrument, read-path check, training, saved-model check,
  read).

## Method notes a reader should not have to re-derive
- **Hold the machine constant when pairing a fresh read against a recorded one.** Two A100 nodes give the same
  model different answers on 13–19 % of questions and about half a point of score (gate 0(e) above). Either pin
  both reads (`--nodelist`) or re-read the control beside the arm (≈ 2.2 GPU-h for the two text sets).
- **A trained model's slots stop caring about the mask.** fp32 slot cosine mask-on against mask-off: 0.9713 on
  the start model, 0.9987 after a bidirectional epoch, 0.9909 after a causal one. Reported, never a health
  condition; it is the reading that will have to be explained whichever way the judge read lands.
- **A missing loss line is not a fault.** Both launchers run `pixi run python` without `-u`, so the Trainer's
  stdout is block-buffered; the first eight loss points appear in one burst near step 400.
- **The flag-off read path is a literal pass-through.** `BidiPISCO.compress` returns `super().compress(...)` when
  `bidi_slots` is false. The read of the reference (208765) therefore ran today's model, not the explicit-mask
  control; a kernel-path control read would need `--config_override bidi_slots=true bidi_pairs=false`.
- `expQ/bidi/ref_S2_s42/model` is a symlink to `expQ/textonly/ft_S2_s42/model`; `eval_mm_4b.sh` takes
  `dirname "$CKPT"`, so the check's files land under `expQ/bidi/` and campaign textonly's files are only read.

## Blockers / needs the owner
- `BLOCKED.md` / `expmon questions c133f3`, written 2026-12-30 04:35, unanswered at 09:40: which reading of the
  reference model arm B is compared against. **Everything else in the law is now done or running**: after
  job 208940's health is recorded, the campaign has nothing left to do until that answer arrives.
