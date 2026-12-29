# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 2 — 2026-12-30 01:45, model claude-opus-5. Submissions 1 of 2. GPU-hours: **about 1.1 spent, 11.2 committed
of the law's 30** (training 8.7 + read-path check 2.5; the instrument cell was CPU-only, 0).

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
- **Three ✗ jobs of this label are the pisco chat's pre-arming debugging, closed, never to relaunch**: 208655 /
  208656 (config check FAIL exit 3, no resolved config yet — superseded by 208663 / 208664, "0 unexpected → OK")
  and 208657 (out of memory, two fp32 models on one 80 GB card — superseded by 208662 / 208673 / 208703).
  Their campaign POINT ("three-jobs-of-this-label-are = 208655/208656") was the tick's fraction scraper reading
  two job ids as a metric; closed this wake, +1 filed on gripe 57cf94ec.

**Open, and running**
- **The last gate-0 check is RUNNING: do the two read paths pair?** (job 208765, started 01:47 on homer-012,
  `gpu-be`, ≈ 2.5 GPU-h.) The recorded text reference model is read by THIS campaign's own script on both sets
  that gate 1 can pass on. Bar: **0 of 1,500 verdicts differ on each** against its recorded read. The log
  confirms the reference is read causally, as it was trained (`checkpoint bidi_slots = None`,
  `[bidi] loaded … bidi_slots=False`), and that the launcher's copy of the eval driver differs from the frozen
  one by exactly the one line that swaps in this campaign's loader.
- **Arm B, seed 42 — the one trained cell the question needs: RUNNING and on track** (job 208747, homer-012,
  started 00:52). 67 of 781 steps at 01:42 = 8,576 of 99,936 rows (1 epoch), 39.9 s/step → ≈ 8.7 h, inside its
  14 h wall. 0 NaN, 0 OOM, 0 traceback in the log. Config check "5 difference(s), 0 unexpected → OK".
- **Nothing is known yet about the question itself** (does the new mask give better slots): no trained cell has
  been read, and none may be paired with the reference until gate 0(e) passes.

## Owned jobs (jobid | arm | state | elapsed | step/total | eta | note)
- 208747 | B seed 42 | RUNNING homer-012 | 1.0 h | 67 / 781 steps (1 epoch = 99,936 rows) | ≈ 7.7 h left |
  `-p gpu --requeue --time 14:00:00`, 1 A100, writes `expQ/bidi/ft_B_s42/`; launched `afterok:208746`
- 208765 | gate 0(e) read-path check | RUNNING homer-012 | 0.1 h | set 1 of 2 | ≈ 2.4 h left |
  `-p gpu-be --exclude=homer-[005-009] --time 4:30:00`, env `MNT=512 PX=1003520`; writes
  `expQ/bidi/ref_S2_s42/eval/` (the model path is a symlink and the driver takes its dirname, so nothing is
  written into campaign textonly's dir)
- 208746 | gate 0(a) instrument | COMPLETED exit 0 | < 2 min | — | — | CPU only, verdict `best`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208610 (`ft_to.sbatch`, RUNNING) and 208611 (`eval_seq.sbatch`, PENDING on its dependency) are **campaign
  textonly's last two cells**, named in this law's Mission: never touched, never re-read.
- 208752 is campaign passes' four-pass training; 204808 the expmon daemon; 198427 the Reranking project.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (jobs 208672–208704) | DONE before arming | none |
| G0a. the instrument | **PASS** (208746) | none — quoted above and in `docs/bidi_results.md` |
| read-path check, gate 0(e) | **RUNNING** (208765) | read it when the job ends: 0 differing verdicts on each set → arm B's read may be paired; any difference → BLOCKED.md naming the causal twin K (≈ 24 GPU-h) as the owner's option, before any B read is read |
| B. slot-to-slot bidirectional, seed 42 | RUNNING (208747), 67 / 781 steps | at the end: health list, then the 0.1 GPU-h saved-model check and the three-part read, chained |
| B. seed 43 | not started | only if seed 42's B − R is above 0 on chunked MRQA or on HotpotQA (seed rule, owner 2026-12-30) |
| R, the control | recorded, adopted | never re-run: `expQ/textonly/ft_S2_s4{2,3}` |

## Health evidence this wake (numbers, not adjectives)
- 208747: progress bar `67/781 [47:10<7:55:18, 39.94s/it]`; `grep -ciE "nan|out of memory|Traceback"` = **0**;
  `[config_check] 5 difference(s), 0 unexpected -> OK` (allowed keys `model_name_or_path`,
  `attn_implementation=sdpa`, `bidi_slots=True`, `torch_dtype=bfloat16`, `frozen_base_dtype=None`).
- 208765 start-up: nine md5s printed, `pisco/model.py 2a1cc007…` equals the reference read's; the driver copy
  differs from `eval_mm_4b.sh` by 2 diff lines = the one changed line (the launcher exits 3 otherwise);
  `FACTORS … mode=pisco ckpt=ref_S2_s42 data=text_mrqa_ood_1500 limit=all topk=4 max_pixels=1003520
  max_new_tokens=512`; compressor max length 256, decoder 1024 — the chunked read gate 1 needs.
- Capacity at launch: `gpucap land a100 1` = yes, 13 free nodes, `gpu` QOS 3 of 8 used. Disk 4.7 T free.
- Cells used since arming: 3 of CAMP_MAX_CELLS=12 (instrument, training, read-path check).

## Method notes a reader should not have to re-derive
- **A missing loss line is not a fault.** Both launchers run `pixi run python` without `-u`, so the Trainer's
  stdout is block-buffered: in the reference run of this recipe (`expQ/textonly/ft_to_205740.out`) the first
  eight loss points (steps 50…400) all appear in one burst where the bar reads `400/781`. Arm B's first burst is
  due about 4.4 h in. New known_issues row; judge an in-flight training by the bar and by NaN/OOM/traceback
  counts instead.
- Gate 0(a) ran through the frozen driver `scripts/spread/slice_pairs.py --pooled` (md5 c2115294), which imports
  `scripts/paired_judge.py`'s statistics unedited, because `cpu.sbatch` runs one python file and
  `paired_judge.py` takes exactly two files. No code was written or edited in either wake.
- `expQ/bidi/ref_S2_s42/model` is a symlink to `expQ/textonly/ft_S2_s42/model`; `eval_mm_4b.sh` takes
  `dirname "$CKPT"` textually, so the check's result files land under `expQ/bidi/`, and campaign textonly's
  recorded files are only read.

## Blockers / needs the owner
(none)
