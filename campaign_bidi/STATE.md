# STATE — campaign bidi   (rewritten WHOLESALE by every LLM wake; never append)
wake 1 — 2026-12-30 00:40, model claude-opus-5. Submissions 2 of 2. GPU-hours spent by this campaign so far: 0
(the instrument cell is CPU-only); 8.7 committed to the training now running, of the law's 30.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **The measuring instrument works: gate 0(a) PASSES.** On question-by-question files already on disk it reproduces
  all four recorded text differences to the printed digit and gives exactly 0.000 for a file paired with itself
  (n 1,500 pairs each): uncompressed decoder − the text reference model = **+8.9 pt** judge accuracy
  [+6.6, +11.3] on out-of-domain text read in 256-token chunks and **+9.9 pt** [+7.5, +12.5] on multi-hop text at
  10 paragraphs (recorded +8.9 / +9.9, tolerance 0.1 pt); uncompressed − the page model = **+9.5 pt** (bar ≥ +5)
  and **+23.4 pt** (bar ≥ +10). Job 208746, exit 0, 0 GPU-h; evidence `expQ/bidi/gate0/instrument.txt`.
- **Gates 0(b), 0(c) and 0(d) were passed before the campaign was armed** (the pisco chat, jobs 208672–208704):
  the new forward equals today's model with the flag off (max difference 0), the mask reaches the slots
  (median slot cosine 0.9713 with the flag on against off), 6 of 6 unit tests, two 20-step smokes at 40 s/step,
  and the saved model carries `bidi_slots=true` and is loaded with the flag on by this campaign's read script.
- **Three ✗ jobs of this label are the chat's pre-arming debugging, now closed, never to relaunch**: 208655 /
  208656 (config check FAIL, exit 3, no resolved config yet — superseded by 208663 / 208664, "0 unexpected → OK")
  and 208657 (out of memory: a second fp32 model on the same 80 GB card — superseded by 208662 / 208673 / 208703).

**Open, and running**
- **Arm B, seed 42 — the one trained cell this question needs: RUNNING** (job 208747, node homer-012, started
  00:52). It is the text reference recipe with ONE change, the compressor's attention mask: the memory slots of a
  chunk see each other in both directions, the text stays causal. 99,936 rows = 1 epoch = 781 steps, about 8.7
  GPU-h. Config check "5 difference(s), 0 unexpected → OK" and the five shared training files are byte-identical
  to the reference run's own (job 205740: `train.py 6edaec6d`, `model.py 2a1cc007`, `collator.py b788786d`,
  `collator_utils.py 5784a146`, `finetune.yaml 4c10b275`).
- **The read-path check (gate 0(e)) is not launched yet** — next wake, while the training runs. Until it passes,
  no result of arm B may be paired with the recorded reference reads.
- Nothing is known yet about the question itself (does the new mask give better slots): no trained cell has been
  read.

## Owned jobs (jobid | arm | state | elapsed | epoch or step/total | eta | note)
- 208747 | B seed 42 | RUNNING on homer-012 | started 00:52 | 0 of 781 steps (1 epoch = 99,936 rows) | ≈ 8.7 h |
  launched `--dependency afterok:208746`, so it started only because the instrument passed; `-p gpu --requeue`,
  `--time 14:00:00`, 1 A100, writes `expQ/bidi/ft_B_s42/`
- 208746 | gate 0(a) instrument | COMPLETED exit 0 | < 2 min | — | — | CPU only (gres=gpu:0), verdict `best`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 208610 (`ft_to.sbatch`, RUNNING) and 208611 (`eval_seq.sbatch`, PENDING on its dependency) are **campaign
  textonly's last two cells**, named in this law's Mission: never touched, never re-read.
- 204808 the expmon daemon, 198427 the Reranking project. Not this campaign's.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0. feasibility of the code (jobs 208672–208704) | DONE before arming, nothing to repeat | none |
| G0a. the instrument | **PASS** (208746) | none — quoted above and in `docs/bidi_results.md` when it is written |
| read-path check, gate 0(e) | NOT LAUNCHED | launch next wake (2.5 GPU-h, `gpu-be`): the reference model read by this campaign's own script must give **0 of 1,500 differing verdicts** against its recorded read, on BOTH deciding sets |
| B. slot-to-slot bidirectional, seed 42 | RUNNING (208747) | at the end: health list, then the 0.1 GPU-h saved-model check and the three-part read |
| B. seed 43 | not started | only if seed 42's B − R is above 0 on chunked MRQA or on HotpotQA (seed rule, owner 2026-12-30) |
| R, the control | recorded, adopted | never re-run: `expQ/textonly/ft_S2_s4{2,3}` |

## Health evidence this wake (numbers, not adjectives)
- Gate 0(a): 4 of 4 recorded differences re-derived, 4 of 4 self-pairs exactly 0.000, n 1,500 pairs each,
  `RESULT pooled_controls=PASS`, exit 0 (`expQ/qgen/cpu_208746.out`, copied to `expQ/bidi/gate0/instrument.txt`).
- Training 208747: `[config_check] 5 difference(s), 0 unexpected -> OK`; the five allowed keys are
  `model_name_or_path`, `attn_implementation=sdpa`, `bidi_slots=True`, `torch_dtype=bfloat16`,
  `frozen_base_dtype=None`. No loss point logged yet (the recipe logs every 50 steps).
- Capacity at launch: `gpucap land a100 1` = yes, 13 free nodes, `gpu` QOS 1 of 8 used. Disk 5.0 T free.
- Cell counter: the brief reads "18 run(s) of CAMP_MAX_CELLS=12" because the chat's pre-arming jobs carry the
  label; the law's 12 counts cells since arming, of which this wake used 2. The counter is not enforced.

## Method notes a reader should not have to re-derive
- The law names `scripts/paired_judge.py` through `scripts/qgen/cpu.sbatch` for gate 0(a), but that launcher runs
  ONE python file per job and `paired_judge.py` takes exactly two files, so the five readings the gate needs
  cannot fit the 2-submission cap. They ran in one cell through the frozen driver
  `scripts/spread/slice_pairs.py --pooled` (md5 c2115294), which imports `paired_judge.py`'s own statistics
  unedited and exits 3 if any control fails. No code was written or edited this wake; the only new file is the
  data spec `campaign_bidi/gate0_pairs.tsv` (md5 c08a7dab), which lists the six recorded result files.
- The training was submitted in the same wake as that gate but `--dependency afterok:208746`, so no GPU-hour
  could be spent unless the instrument passed. The gate's numbers were then read here, as the law asks.

## Blockers / needs the owner
(none)
