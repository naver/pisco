# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 3 — 2026-12-30 04:35, model claude-opus-5. Submissions 0 of 2. GPU-hours: **2.2 spent, 8.6 committed and
running, 3.5 planned for seed 42 — 14.3 of the law's 30**. One question is with the owner (`BLOCKED.md`).

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **The measuring instrument works: gate 0(a) PASSES** (job 208746, exit 0, 0 GPU-h, CPU). On judged
  question-by-question files already on disk it reproduces all four recorded text differences to the printed
  digit and gives exactly 0.000 for a file paired with itself, n 1,500 pairs each: uncompressed decoder − the
  text reference model = **+8.9 pt** judge accuracy [+6.6, +11.3] on out-of-domain text read in 256-token chunks
  and **+9.9 pt** [+7.5, +12.5] on multi-hop text at 10 paragraphs (recorded +8.9 / +9.9, tolerance 0.1 pt);
  uncompressed − the page model = **+9.5 pt** (bar ≥ +5) and **+23.4 pt** (bar ≥ +10). Evidence
  `expQ/bidi/gate0/instrument.txt`.
- **Gates 0(b), 0(c), 0(d) were passed before the campaign was armed** (the pisco chat, jobs 208672–208704,
  commit 0936ef1): the new forward equals today's model with the flag off (largest slot difference **0** over
  64 passages / 1,749 slots, fp32 and bf16); with the flag on, the text positions are unchanged (**0**) and the
  two attention code paths agree to a minimum slot cosine **1.000000** in fp32 (bar 0.9999); no padding leak
  (minimum cosine **1.000000**, bar 0.999); the mask does reach the slots (median cosine **0.9713** flag on
  against off — wiring, never a stop rule, owner 2026-12-30); 6 of 6 unit tests; two 20-step smokes at 40 s/step
  that save a model carrying `bidi_slots=true`.
- **GATE 0(e) DOES NOT MEET ITS BAR, AND THE CAUSE IS NOT THIS CAMPAIGN'S CODE** (job 208765, COMPLETED 0:0,
  02:13:23 on homer-012 = **2.22 GPU-h**, healthy on every line of the law's read list: both parts rc=0,
  1,500/1,500 rows judged in each, `unparseable: 0` twice, 0 `exceeds` in the log, 0 empty answers, 0 answers
  over 1,200 characters, mean answer 180.6 / 169.8 characters, six eval-code md5s equal the recorded read's).
  The **same** reference model read by this campaign's launcher differs from its recorded read by **30 of 1,500**
  verdicts on out-of-domain text in 256-token chunks (judge accuracy ↑ .7227 against .7173 = **+0.53 pt**
  [−0.20, +1.27], won/lost 19/11, McNemar p .200) and **19 of 1,500** on multi-hop text at 10 paragraphs (.7173
  against .7127 = **+0.47 pt** [−0.07, +1.07], 13/6, p .167); **289 and 202 of 1,500 answer TEXTS** differ.
  Bar: 0 on each. Excluded by measurement, at 0 GPU-h: the judge (0 of 1,211 identical answer texts flip on
  MRQA, 1 of 1,298 on HotpotQA), the inputs (`mems_used` and `decoder_prompt_tokens` identical on 1,500/1,500 in
  both sets), and this campaign's code (flag off calls `super().compress`, `scripts/bidi/bidi_pisco.py:94-95`,
  the wrapped layers pass through `:55-59`, and gate 0(b)(i) measured max |Δ| **0** in fp32 and bf16).
  **What is left is the machine**: recorded read 206055 on homer-010, this read on homer-012; answers agree for
  ~100 characters and then split. Not proven — proving it costs one 2.2 GPU-h re-read pinned to homer-010.
- **provisional: the project's "a re-read changes 0 verdicts" was never a cross-machine test.**
  `docs/lost_questions.md` section 3 rests on jobs **195853, 196288, 196714**, and `sacct -X` puts all three on
  **homer-010**, the same node as the read they were compared with. Marked provisional because it rests on three
  job records, not on a new measurement. Posted to the sibling campaigns as news `n0d8fea`.
- **Three ✗ jobs of this label are the pisco chat's pre-arming debugging, closed, never to relaunch**: 208655 /
  208656 (config check FAIL exit 3, no resolved config yet — superseded by 208663 / 208664, "0 unexpected → OK")
  and 208657 (out of memory, two fp32 models on one 80 GB card — superseded by 208662 / 208673 / 208703).

**Open, and running**
- **Arm B, seed 42 — the one trained cell the question needs: RUNNING and healthy** (job 208747, homer-012,
  started 00:52). **313 of 781 steps at 04:20 = 40,064 of 99,936 rows (1 epoch)**, 39.5 s/step → ≈ 8.6 GPU-h,
  ends about 09:40, inside its 14 h wall. 0 NaN, 0 out-of-memory, 0 traceback. Config check "5 difference(s),
  0 unexpected → OK". No `{'loss': …}` point yet: stdout is block-buffered, the first burst is due near step 400
  (known_issues row, wake 2).
- **One question with the owner** (`BLOCKED.md`): which reading of the reference model does arm B get compared
  against. Recommended, **0 extra GPU-h**: the reading this campaign's own launcher just made (job 208765), with
  arm B's read pinned to the same machine. The law's named alternative on a gate 0(e) failure — a causal twin K
  at both seeds, ≈ 24 GPU-h — does not fit the 30 and was declined by the owner on 2026-12-30.
- **Nothing is known yet about the question itself** (does the new mask give better slots): no trained cell has
  been read.

## Owned jobs (jobid | arm | state | elapsed | step/total | eta | note)
- 208747 | B seed 42 | RUNNING homer-012 | 3.5 h | 313 / 781 steps (1 epoch = 99,936 rows) | ≈ 5.2 h left |
  `-p gpu --requeue --time 14:00:00`, 1 A100, writes `expQ/bidi/ft_B_s42/`; launched `afterok:208746`
- 208765 | gate 0(e) read-path check | COMPLETED 0:0, 2.22 GPU-h | 2.2 h | 2 of 2 parts rc=0 | — | verdict
  `closed`: bar not met (30 / 19 verdicts), files KEPT — they are the candidate control read for arm B
- 208746 | gate 0(a) instrument | COMPLETED exit 0 | < 2 min | — | — | CPU only, verdict `best`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208610 (`ft_to.sbatch`, RUNNING) and 208611 (`eval_seq.sbatch`, PENDING on its dependency) are **campaign
  textonly's last two cells**, named in this law's Mission: never touched, never re-read.
- 208752 is campaign passes' four-pass training; 204808 the expmon daemon; 198427 the Reranking project.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (jobs 208672–208704) | DONE before arming | none |
| G0a. the instrument | **PASS** (208746) | none |
| read-path check, gate 0(e) | **FAIL on its bar, cause diagnosed** (208765) | the owner's answer in `BLOCKED.md`: pair arm B against this read (0 GPU-h) or against the recorded one |
| B. slot-to-slot bidirectional, seed 42 | RUNNING (208747), 313 / 781 steps | when it ends: the law's health list, then the 0.1 GPU-h saved-model check (`bidi_check.sbatch --model expQ/bidi/ft_B_s42/model`), which is NOT blocked; its read waits for the owner |
| B. seed 43 | not started | only if seed 42's B − R is above 0 on chunked MRQA or on HotpotQA (seed rule, owner 2026-12-30). Needs its own control read (+2.2 GPU-h) under the recommendation |
| R, the control | **in question** | recorded `expQ/textonly/ft_S2_s4{2,3}` (never re-run) vs this campaign's own read `expQ/bidi/ref_S2_s42/eval/` (208765) |

## Health evidence this wake (numbers, not adjectives)
- 208747: progress bar `313/781 [3:29:28<5:08:49, 39.59s/it]`; `grep -ciE "nan|out of memory|Traceback"` = **0**;
  `[config_check] 5 difference(s), 0 unexpected -> OK`.
- 208765: `=== eval_bidi set 1 rc=0` (:1751) and `set 2 rc=0` (:3469); `[1500/1500]` in both parts (:1690, :3428);
  `unparseable: 0` (:1749, :3467); `exceeds` count 0; the launcher's copy of the eval driver differs from
  `eval_mm_4b.sh` by exactly the one changed line; `checkpoint bidi_slots = None` and
  `[bidi] loaded … bidi_slots=False bidi_pairs=True` — the reference was read causally, as it was trained.
- Budget: 2.22 GPU-h spent (208765) + 8.6 running (208747) + 0.1 + 3.4 planned for seed 42 = **14.3 of 30**.
  With seed 43 and its control read: 28.6 of 30, reserve 1.4; the lever if that is too thin is to drop the third
  read part (one-chunk out-of-domain text), which the law reports but does not decide on (−2.4 GPU-h).
- Cells used since arming: 3 of CAMP_MAX_CELLS=12.

## Method notes a reader should not have to re-derive
- **Hold the machine constant when pairing a fresh read against a recorded one.** Two A100 nodes give the same
  model different answers on 13–19% of questions and about half a point of score (above). Either pin both reads
  (`--nodelist`) or re-read the control beside the arm (≈2.2 GPU-h for the two text sets).
- **A missing loss line is not a fault.** Both launchers run `pixi run python` without `-u`, so the Trainer's
  stdout is block-buffered; in the reference run of this recipe the first eight loss points appear in one burst
  near step 400.
- **The flag-off read path is a literal pass-through.** `BidiPISCO.compress` returns `super().compress(...)` when
  `bidi_slots` is false, and the wrapped layers only touch `attention_mask` when a context is set. The read of
  the reference (208765) therefore ran today's model, not the explicit-mask control; a kernel-path control read
  would need `--config_override bidi_slots=true bidi_pairs=false` (`scripts/bidi/eval_bidi.py:5-7`).
- `expQ/bidi/ref_S2_s42/model` is a symlink to `expQ/textonly/ft_S2_s42/model`; `eval_mm_4b.sh` takes
  `dirname "$CKPT"` textually, so the check's result files land under `expQ/bidi/`, and campaign textonly's
  recorded files are only read.

## Blockers / needs the owner
- `BLOCKED.md`, written this wake: which reading of the reference model arm B is compared against. The
  recommendation costs **0 extra GPU-h**, weakens no judge, guard or rule of this law, changes nothing about what
  is being tested, and can be undone — so it is sized for the owner's standing rule. Arm B's training, its health
  list and its saved-model check are not blocked; only the pairing of its read is.
