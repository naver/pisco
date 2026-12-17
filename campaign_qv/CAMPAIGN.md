# CAMPAIGN qv — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-16 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-03-16** (launches allowed through that day 23:59) · owner  · wakes run `claude-opus-5`

## Mission
Does a stage 2 that also trains the decoder to answer detail questions and to write a page's values (chart data
tables, the lines that hold a number) from the `<MEM>` slots make the slots keep more exact detail, and does that
reach the finetuned model's document score? Owner, 2026-12-16: "one arm with detail questions and value targets
together". Evidence behind it (`EXPERIMENTS.md`, 2026-12-15/16; `expQ/qgen/*.txt`): generated detail questions lose
14.5 pt against the uncompressed decoder (n 2,400), 18.8 pt when the answer holds a number; number recall in page
rebuilds is 6 to 15 pt under other words; chart rows had only a caption as target. Slots stay question-independent:
questions and instructions reach the decoder only.
**Headline score:** judge accuracy on documents (`eval_data/mm_docqa_1500_1m`, n 1,500, answer cap 512, 8 tokens per
slot), finetuned from the first-shot stage 2: `expQ/firstshot/ft_D_s42` / `ft_D_s43` (files
`expQ/firstshot/ft_D_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`); target +3 pt paired at
both seeds. Every table also gives the gap to the uncompressed decoder on the same questions and the tokens per slot
(owner's good-enough bar, 2026-12-14: within 2 pt of uncompressed at <= 8 tokens per slot).

## Arms — what varies, what is held constant
| arm | recipe file (committed) | factors (what varies) | held constant | gate (metric ≥ X vs whom) | budget (GPU-h) |
|---|---|---|---|---|---|
| **QV. the stage 2 with questions and values** (launched 2026-12-16 by the pisco chat, job 199964) | `scripts/qgen/pt_qv.sbatch` | the collator ONLY: `pisco.mm_value_collator.MultimodalValuePretrainingCollator`, `p_qa` 0.2 (detail questions, `data/qgen/merged/qa.jsonl`), `p_val` 0.1 (verified chart tables + number lines, `data/qgen/targets/`); the five old tasks keep their proportions in the other 70% | everything of the first-shot stage 2 `expQ/firstshot/D` (data, start `pt_text_5M_spread`, 160,000 rows = 2,500 steps = 1 epoch, bs 8 x accum 8, lr 3e-5, KL .5 with teacher inputs, 1,003,520 px, fp32 trainable + bf16 frozen base, seed 43) | gate 1 (a guard) | 40 |
| **F. finetunes from QV**, seeds 42 and 43 | `scripts/qgen/ft_qv.sbatch <42\|43>` | the start model ONLY (`expQ/qgen/QV/model`) | the recipe of `scripts/firstshot/ft_fs.sbatch` (28,000 rows = 437 steps = 1 epoch, bs 1 x accum 64, lr 2e-5, bf16, 1,003,520 px, seed) | gate 2 vs `expQ/firstshot/ft_D_s<same seed>` | 22 + 6 evals |
| recall reads (both gate sets in ONE job; D's reads are already on disk) | `scripts/firstshot/recall.sbatch` (run, never edited; outputs land in `expQ/firstshot/recall/` under names starting `qv_`) | the stage-2 model | sets, pages, pixel budget of the first-shot gate 1 | gate 1 | 2 |

Rules: every arm is a committed recipe file, never raw overrides on the launch line. Before launching two arms
that will be compared, diff their resolved configs and list EVERY difference in this table — a comparison with
an unlisted difference is not a result (splare lost both headline claims this way). A relaunch repeats the
original command exactly (a flag left at its default is not a factor, but a changed default is a confound).
- **How the recall pairing is protected now that D's rebuilds predate this campaign (wake 2, 2026-12-17).** D's two
  gate-set rebuilds were produced on 2026-12-14 by campaign firstshot (jobs 198524 / 198525), so "QV and D in one
  job" is no longer possible. Instead: QV's two passes run in ONE job (200735) and the pairing is valid only while
  the nine code md5s `recall.sbatch` prints match that job's header AND the node exclusion matches
  (`--exclude homer-[005-009]`). Checked at launch, all nine identical: `mem_recall.py` 9f241620, `model.py`
  2a1cc007, `mm_collator.py` 5a8bb256, `recall.sbatch` ca2c425b, `eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py`
  ef3c2b35, `judge_mm_docqa.py` 02bc8748, `paired_judge.py` b1b5135d, `probe_mem_recall.py` 14730fed. If any of
  them differs at read time, the QV reads pair with nothing and D must be re-read in the same job.
- Config checks (`scripts/rebuild/config_check.py`, run inside the launchers, never edited): QV against `expQ/firstshot/D/training_config.yaml`, allow only `collator_class, collator_kwargs.{p_qa,qa_path,p_val,val_paths}` (verified: CPU job 199931, 5 differences, 0 unexpected; 20-step smoke job 199942 exit 0, loss 2.41 then 1.73). F against the reference finetune's config exactly as `ft_fs.sbatch` does.
- Evals of arm F: the six sets the control finetunes were read on (`ls expQ/firstshot/ft_D_s42/eval/`): documents, photos (`mm_naturalqa_1500`), text (`text_mrqa_ood_1500`), HotpotQA, held-out documents, held-out charts. Launch each exactly as the control's read was launched (the rows of exp `firstshot`, stage `A`, in `.expmon/runs.jsonl`: `scripts/longdoc/eval_seq.sbatch`, `--env MNT=512 --env PX=1003520`), with the model path changed and `-o/-e` under `expQ/qgen/`. Two files pair only when the md5s of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py` in their logs match. **Checked, wake 1 (2026-12-16): they match** — the control's read logs (jobs 199747 / 199748) carry `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007 and the launcher `scripts/longdoc/eval_seq.sbatch` a0a2a212, all identical to the working tree today; `pisco/mm_collator.py` 5a8bb256 is the blob of commit f15c672 (the control read's commit) and is clean in git, and `scripts/paired_judge.py` b1b5135d is clean and is the same binary on both sides of any pairing. So arm F pairs straight against the recorded `ft_D` reads: **no control re-read is needed and its 5 GPU-h are released** (re-check this block if any of those files changes before arm F is read; the fallback stays: re-read `ft_D_s42` / `ft_D_s43` through a symlink under `expQ/qgen/`, <= 8 GPU-h, pre-authorised).
- Outputs under `expQ/qgen/**` only (recall files excepted, see the table). Image answers move on homer-[005-009]: exclude them for evals.
- The generated-question probe set `eval_data/qgen_probe_2400` holds questions the QV stage 2 TRAINED on: it may be reported as a seen-data sanity read, never as evidence.

## Decision gates
Noise band 1.2 pt on the fast metric: below it nothing is a result.
- **Health.** QV: 2,500 / 2,500 steps = 160,000 rows = 1 epoch, no NaN, the start-up lines `[mm-qa]` and `[mm-val]` show the mix (`qa` 0.3 = questions 0.2 + values 0.1), the last task-count line shows `qa` near 30% of image rows minus the `qa_no_question` fallbacks (photos and navigation frames have few questions and no value target: expected). The loss is NOT comparable with D's (different tasks): report it, decide nothing on it. F: 437 / 437 steps, no NaN, last-10 loss beside the control's, config check 0 unexpected. Evals: all rows judged, `judge_unparseable` 0, 0 `exceeds` in the eval LOG, <= 5% of answers at the cap. A cell failing health is `closed "health"` and relaunched once.
- **Gate 1 — a guard, before the finetunes.** Page word recall, QV − D, paired per page, both models in one job per set (`scripts/longdoc/recall_pair.py`): eval gold pages (`mm_docqa_1500_1m`, 120 per source, n 360) and held-out dense PDF pages (`slotcheck_dense100_heldout`, n 100). The finetunes start unless QV − D on eval gold pages is <= −3 pt with its 95% CI wholly below 0 (the new tasks cost the slots their general content): then BLOCKED.md with the table, NEXT `waiting-owner`. Reported beside it, deciding nothing: recall by word class (`scripts/qgen/recall_by_class.py`: numbers, name-like, other words; D's numbers are in `expQ/qgen/recall_by_class.txt`) and new-type pages (`firstshot_recall_pages`).
  - **Number recall now HAS its known positive** (wake 1, CPU job 200032, 0 GPU-h; the question review asked for it): on the 100 dense pages the slotcheck overfit model was TRAINED on, number recall reads .607 for the start model and .922 for the overfit, and the number-minus-other-words deficit collapses from −11.0 pt [−15.5, −6.6] to −0.6 pt [−2.5, +1.1] (n 98 pages). The metric registers a large known difference and the number deficit is something training removes. **So number recall may now carry a reported claim** — QV − D paired per page, with a bootstrap CI and a sign test (`scripts/qgen/recall_by_class.py --pair D,QV`, added wake 1, off by default; paired form of the known positive: job 200036) — at n 360 eval gold pages and n 100 held-out dense pages. It still gates nothing: PASS/FAIL stays with gate 2.
- **Gate 2 — the decision (n 1,500 paired per house set, cap 512, seeds 42 AND 43).** Arm F against `ft_D_s<same seed>`, `scripts/paired_judge.py`. **PASS = documents >= +3 pt with the CI above 0 at BOTH seeds; no guard (photos, text) loses >= 1 pt with its CI wholly below 0.** Reported beside it, deciding nothing: held-out documents, held-out charts, HotpotQA, per-source rows, questions whose reference answer holds a digit against the others (the split of `scripts/qgen/free_probes.py`), the share of answers at the cap, tokens per slot, and the uncompressed decoder on the same questions (`expQ/base_qwen35_4b/eval/*_mnt512_*.json`) with the remaining gap.
  - Known positive the pairing must recover (blocking): the uncompressed decoder beats `ft_D_s42` by >= +10 pt on documents on the same questions.
  - Both seeds always run. If seed 42's documents difference has its CI wholly below 0, stop at one seed → BLOCKED.md.
  - Held-out charts gaining >= +3 pt with the CI above 0 at both seeds while documents miss the bar reads **PARTIAL: chart gain, no document gain**, never PASS; the owner decides.
- **Reads added after the question review (2026-12-16), all reported, none gating:**
  - *Against the model in use (0 GPU-h):* gate 2's table is also paired against the production finetunes `expQ/rebuild/ft_P_s42` / `ft_P_s43` (their reads exist at the same sets; pair only on matching code md5s). The control `ft_D` is −0.9 pt / 0.0 pt against them on documents, so a gain over `ft_D` is not automatically a gain over the best model.
  - *Ceiling before the finetunes (0 GPU-h, CPU job):* among the 1,500 document questions that `ft_D_s42` answers wrongly, the share whose gold answer is missing from D's rebuild of the gold page (the join of `expQ/firstshot/gate2_tools/`, as `recall_vs_answer.txt`). Printed next to the +3-pt bar in STATE.md before arm F is launched; it does not stop arm F.
  - *Manipulation check BEFORE the finetunes (~1 GPU-h, question review 2026-12-16): did the two new tasks take at all?* Two reads, launched with the gate-1 recall reads and finished before arm F is submitted. **Value task:** gate 1's number recall, QV − D paired per page (0 extra GPU-h — same job as gate 1). **Question task:** the QV stage-2 model and the D stage-2 model read on `eval_data/qgen_probe_2400` (`eval_mm_4b.sh`, `pisco` mode, `TOPK=1 MNT=512 PX=1003520`, as job 199546 was launched; 2,400 questions, 27:38 measured wall, so `--time 1:30:00` each). This is SEEN data for QV and an untrained task for D, so it is **a wiring check, favourable to QV by construction** — it says the tasks were learned, nothing about generalisation, and it closes nothing. **Stop condition:** if QV does not beat D on the probe by a wide margin (>= +10 pt, CI above 0) AND number recall QV − D is inside ±1.2 pt, the arm is mis-wired, not null: BLOCKED.md before the 22 GPU-h of finetunes.
  - *Detail questions on pages QV never trained on (<= 3 GPU-h):* the question generator and its needs-the-image check (`scripts/qgen/qgen.sbatch`, `check_questions_vllm.py`, then `build_probe.py` adapted in a NEW file) run over the pages of `eval_data/heldout_docs_1m` and `heldout_charts_1m`; one kept question per page, n = the pages with a kept question (expected 600 to 850; under 300 → not run). `ft_QV_s42` and `ft_D_s42` are read on it at one page per question, paired with each other and with the uncompressed decoder. It answers one thing if gate 2 misses: did the new tasks change what the slots give on unseen pages (QV − D with its CI), written as "held-out detail questions", a NEW metric that closes nothing.
- **Stage 2 without the finetune (owner 2026-12-16: "add the limits and the no-finetune read"; reported, not gating; <= 4 GPU-h).** QV trains detail questions on the finetune's own prompt format, so the finetune may add little. After QV ends, read `expQ/qgen/QV/model` directly, with the launcher and settings of arm F's evals, on documents, photos and text (n 1,500 each), and `expQ/firstshot/D/model` the same way as its control (through a symlink under `expQ/qgen/`). Table: QV stage 2, D stage 2, `ft_QV_s42`, `ft_D_s42`, the uncompressed decoder, same questions, paired differences QV stage 2 − `ft_QV_s42` and QV stage 2 − D stage 2. It answers "does the finetune still add anything after this stage 2"; it closes nothing. If a stage-2 model cannot be read as is (dtype, missing adapter), that is reported, not patched.
- **Known limits of arm QV (measured 2026-12-16 by two chats: `expQ/qgen/replay_shares.json`, job 200063, 6,000 rows; `scripts/qgen/check_loss_weights.py`, job 200068, 4,000 other rows). They go in `docs/qv_results.md` beside every reading of gate 2, and a gate-2 miss is written "no gain at this weight of the new tasks", never "the tasks do not help".**
  - Value targets are 4.8% of the rows, not 10%: only 73,216 of 149,353 images have one, and a value draw on another image becomes a question example or an image rebuild. Chart tables are 0.5% of the rows (about 850; each chart meets its table 0.09 times). Detail questions are 19.6% of the rows. The owner kept the shares knowing this.
  - Weight in training: questions 4.6% and values 6.2% of the cross-entropy (the old tasks 89.2%: a rebuild row trains about 250 tokens, a question row 29); questions 31.6% and values 17.9% of the distillation term (weight 0.5, chat rows only).
  - The distillation term covers 75% of the question answer tokens: `PISCO.kd_loss` keeps the last K positions of a row and a multi-turn row has early answers before that window. They still get the cross-entropy. Fix (in `pisco/model.py`, for a later round, not while campaigns run): start K at the first target token.
  - About 11% of value rows are number lists cut at the 512-token cap: the target stops mid-page with its end-of-turn marker while the instruction says "every line" (it teaches an early stop). A wording fix for a later round.
  - Target noise: 586 of 64,743 number lists repeat 30% or more of their lines; 3 pages hold a line over 1,500 characters. Not measured: whether the distillation term pulls against the cross-entropy on number lists (their target is the page text, not the teacher's output).
  - The training log does not print the value share (`_val_counts` is not logged; both new tasks are counted under `qa`): use the replay file for it, not the log.
- Small cells (a 20-step smoke, any `--limit` run) are plumbing: they decide nothing.
- A NEW metric (one the wake designs itself) closes nothing until its row here states its n (cells or pairs) and
  a known-positive control it recovers (variety shipped a null built from one seed pair). Next to any threshold count, report the paired per-item test —
  navmem's count showed nothing where a paired sign test found the one real effect (98 closer / 59 farther, p=0.002; control p=0.22).
- Headline claims in STATE.md and the ledger are prefixed `provisional:` until the next critic pass, or until the
  next wake re-derives them from `expmon grid`.
- **Diagnose on the whole set before choosing a fix (owner 12 Nov).** A fix target is a CAUSE shared by many items,
  not one failing item and not one check. Before a fix arm opens: (1) the set is sound: its size is stated against
  the effect it must show, every setting varies, each check both passes and fails, a fresh set is held back; (2) the
  failing items are grouped by shared condition across checks, and causes are ranked by items repaired, each lead
  confirmed on the fresh set; (3) the fix is judged on the large set, paired, with the compared count stated: nothing
  else worse, no item lost. A check that fails on (almost) every item, or on the accepted references, is a fault of
  the check: source its limit before any fix.
- **Promising, then ONE repeat (owner 12 Nov).** An arm whose paired gain clears the usual bar (sign test p < 0.05,
  positive in every seed, no guard subset losing beyond its floor) but not the noise band is PROMISING, never closed
  as a fail. It gets exactly one repeat on NEW evaluation data (another split or held-out set, never more seeds on the
  same data), with its own baseline evaluated on that data, size fixed before launch, judged once at the usual bar. It
  passes if the repeat clears that bar; otherwise it is closed with both reads. Never extend a read until it passes,
  never a second repeat.
  - **Which data the repeat would use, named before the finetunes (wake 1, question review 2026-12-16): there is no
  ready one, and the wake may not start building one.** VisRAG's three document sources hold 1,865 questions in all
  (SlideVQA 556, InfoVQA 718, MP-DocVQA 591): 1,500 are the house set and the remaining 365 are
  `eval_data/heldout_docs_1m`. At n 365 the half-width is about ±4.1 pt (±2.0 × √(1500/365)), so that set **cannot**
  confirm the 2-to-3-pt gain the repeat rule is for — it is reported, never the repeat. The pools no eval and no
  training set uses are ArxivQA (816 questions, multiple choice) and PlotQA (about 9,156 left after
  `heldout_charts_1m` took 437): both are figures, not document pages, so a document claim cannot repeat there.
  A repeat at n >= 1,200 therefore needs a NEW document set built from a source this project has never read, with its
  own uncompressed-decoder baseline and its own `ft_D` reads (about 10 GPU-h), plus a page-hash dedup against the
  stage-1 and stage-2 training pages (`scripts/dedup/page_hash.py`) and a check that the source is reachable with
  `HF_HUB_OFFLINE=1`. That is a spend and a choice of direction: **if arm F lands PROMISING it goes to the owner as ONE
  question at that moment; the wake reports arm F as promising and starts nothing.**
- **Owner checkpoint:** none before arm QV or arm F: the owner decided the arm on 2026-12-16 ("one arm with detail questions and value targets together") knowing its cost. A checkpoint is needed before any second arm (a split of the two tasks, other shares), before any re-run of a finished cell, and before any spend past the budget.
- **While waiting:** during the ~35-h stage 2 the campaign runs what does not depend on it: the md5 comparison of the eval code against the control's reads (and the control re-reads if they differ), the CPU checks, STATE.md. NEXT is `waiting-owner` only when nothing else in this law is left.
- **Gate check:** gate 1, eval gold pages n 360: measured CI half-width ±2.2 to ±2.5 pt (`campaign_firstshot/CAMPAIGN.md`, Gate check), so the −3-pt guard with a CI wholly below 0 is outside the noise; held-out dense n 100 has ±4 pt of noise and only reports. Gate 2, n 1,500: half-width ±2.0 pt, finetune seed floor on documents 0.6 / 0.9 pt, so the +3-pt bar is outside both; the guards need a CI wholly below 0. The known positive (uncompressed above the control by >= +10 pt on documents) is read on files that exist before any eval is paid for.
- **On acceptance:** nothing is switched on by the wake. A passing chain reaches the pisco chat as a candidate stage-2 recipe and the owner as ONE question (opt-in: no tool un-adopts a trained recipe, and the recall readout has no planted-case test).

## Budget and caps
- GPU-hours for the whole campaign: **80** (stage 2 without the finetune 4, stage 2 40, finetunes 22, evals 6, recall 2, held-out detail questions 3,
  manipulation-check probe read 1; total 74 with margin). The 5 GPU-h once held for control re-reads are **released**:
  wake 1 showed the eval code is byte-identical to the control's reads (Config checks above). Past 75: owner checkpoint.
  Spent so far (wake 2, 2026-12-17 20:00): arm QV 24.9 of its 40 GPU-h (74% of one pass); reads 0.1 GPU-h running
  (job 200734) and 2.6 GPU-h committed but not started (200735 recall ≈ 1.6, 200736 wiring check ≈ 1.0); jobs
  200031 / 200032 / 200036 are CPU, 0 GPU-h.
- at most CAMP_MAX_TRAIN trainings in flight; at most CAMP_MAX_SUBMIT_PER_WAKE new submissions per wake (campaign.conf)
- every launch: `--time` from measured s/step × steps × 1.25; `--mem`/`--cpus` right-sized from a profile run
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL

## Deliverable — how results reach the owner
`docs/qv_results.md` (written by the wake, committed by the tick): gate 1's recall table and gate 2's answer table.
Every column names its metric, unit and what it measures; every table has the uncompressed decoder on the same
questions, the gap to it, and tokens per slot. Plus `expmon display --exp qv`.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a campaign job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, a wall-time misestimate) | relaunch the same recipe, `--time` re-derived | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing jobs at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| collapse: grad→0 ∧ l0→0, or loss pinned at ln(#candidates) for 2 probes, or NaN | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a run older than 1 h | `expmon occupancy`; if the recipe is the cause: kill, `expmon optimize` (profile rung), relaunch the best-fit | 1 optimize sweep per arm |
| a grid cell of a listed arm is missing | `expmon sweep --exp qv --dry-run …`, then the real sweep | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h for Resources with an oversized request | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| a job PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| the expmon daemon is gone | `expmon daemon` | — |
| a probe/eval straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
Anything else: BLOCKED.md and stop.

## Patchable
Freely patchable: `scripts/qgen/**` (launchers and readers of this campaign). Never: `pisco/**` (including
`pisco/mm_qa_collator.py` and `pisco/mm_value_collator.py` once QV has started: a collator change voids the arm),
`pisco/configs/**`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`, `scripts/paired_judge.py`, `eval_mm_4b.sh`,
`scripts/firstshot/**`, `scripts/longdoc/**`, `scripts/rebuild/**`, `data/qgen/**` (the training targets).

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted. A campaign seeded
deliberately unfinished names the properties the wake may not weaken while fixing (GUIDE.md).

## Hard rules
1. Submissions only via `expmon launch --exp qv` / `expmon sweep --exp qv`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND a replicate.
5. Report epochs / rows seen, never bare step counts (steps are incomparable across effective batch).
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Project rules and dead ends (owner): no route-then-expand, raw-page or picked-page proposals (2026-11-18); slots are
   computed WITHOUT the question, nothing OSCAR-style (2026-12-10); one variable per round: never stack a second
   change into this arm (2026-10-30); never train on `data/qgen/targets/charts_table.jsonl` (unverified tables, 11%
   are axis guesses), only on `charts_table_verified.jsonl`; no edit to training or eval files while cells run.

## Wake checklist (expmon grid tooling)
1. `expmon grid qv` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon sweep --exp qv --stage <S> --parent <jid> --dry-run <launcher> 'V=a,b'`, then for real.
4. `expmon probe <jid> --step <epoch> <metric>=<val>` for in-flight arms.
5. Rewrite STATE.md; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails  and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO qv: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
