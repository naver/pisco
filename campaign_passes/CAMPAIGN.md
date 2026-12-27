# CAMPAIGN passes — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-24 · kind **train** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2027-03-24** (launches allowed through that day 23:59) · owner  · wakes run `claude-opus-5`

## Mission
Successor of campaign 'firstshot' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_firstshot/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm.
**The question (owner, pisco chat 2026-12-24, `campaign_passes/QUESTION.md`): page pretraining (stage 2) shows each of its 160,000 rows ONCE. Does running it for 2 and for 4 passes instead make the slots hold more of a page (page words rebuilt, numbers rebuilt with both neighbours in order, n 360 gold pages), and does that gain reach the answers AFTER the finetune (judge accuracy on the 5,000 document questions of `eval_data/mm_docqa_5000_bal_1m`, seeds 42 and 43)?** The decision it serves: whether the next chains use a longer stage 2 — whether the AMOUNT of page pretraining, not the content of its dataset, is the lever on documents.
Why it is askable (`QUESTION.md:18-24`): the 1-pass run's training loss falls 1.28 → 0.84 and is flat only where the linear schedule has taken the rate near zero (`expQ/firstshot/D/checkpoint-2489/trainer_state.json`); only ~18% of its rows are page transcription (`expQ/firstshot/pt_fs_196755.out`); slot capacity is not the limit (an over-trained model rebuilds .921 of a dense page's words against .702, `campaign_slotcheck/STATE.md:28`).
**The trap this campaign must not fall in:** a gain before the finetune predicts nothing after it — the new dataset led by +2.3 pt before the finetune and by −0.9 / 0.0 pt after it, and two finetune seeds end further apart in weight space (1.45) than either moved (1.1) (`expQ/evalcheck/stage_weights.json`, ledger 2026-12-24). Pre-finetune reads here only STOP the campaign early; they never decide it.
**Entry rule, waived for this one campaign by the owner (pisco chat, 2026-12-26, choice "Arm it, new pass bar").** The owner's rule of 2026-12-24 asks a training campaign for a +3-pt case measured by a probe without training; this campaign has none (`docs/eval_power_proposal.md:130` lists more stage-2 passes under "no gain expected, or no number stated"; the prediction at the end of this law is 0 to +2 pt). It runs on the owner's word, with the current deciding test and pass bar. A wake never cites this campaign as a precedent for another one.
If it replicates or extends a paper, `papers/<slug>.md` (`expmon paper`, skill `paper`) is the source of every number
quoted here — cite the card, not the PDF.
**Headline score:** judge accuracy on documents on the larger document test (`eval_data/mm_docqa_5000_bal_1m`, n 5,000, balanced 1,667 per source, 4 pages per question; `docs/big_document_test.md`), Qwen3-8B rubric judge, answer cap 512, 8 tokens per slot, 92 to 118 slots per page, finetuned from the stage 2 under test. Now: the control finetunes `expQ/firstshot/ft_D_s42` / `ft_D_s43` are **not read on this set yet** (control reads, arms table); on its 1,500 gating questions (`eval_data/mm_docqa_1500_1m`, a subset of the set, `parts.json`) they read **.641 / .646**. Uncompressed decoder on the 5,000 questions **.817** (job 204890), on the 1,500 **.824**. **Target (owner, 2026-12-28, REQUEST "passes at +1" — the project rule of that day, CLAUDE.md "Setting a campaign's pass bar"): the pooled difference of the two seeds is at least +1 pt and both seeds are positive, no other test set lost, same compression.** From 2026-12-24 until that REQUEST this target was +2 pt (`docs/big_document_test.md` section 5); every gate-2 table reports the result under **+1 pt (deciding)** with the **+2-pt** reading beside it. The 1,500 gating questions are reported as a subset, with the earlier bar (+3 pt at both seeds) beside it, deciding nothing. Every table gives the gap to the uncompressed decoder and the tokens per slot (owner's good-enough bar 2026-12-14: within 2 pt at ≤ 8 tokens per slot).

## Arms — what varies, what is held constant
| arm | recipe file (committed) | factors (what varies) | held constant | gate (metric ≥ X vs whom) | budget (GPU-h) |
|---|---|---|---|---|---|
| **G0. feasibility** — the instrument on files and checkpoints that already exist | `scripts/passes/recall_passes.sbatch` (written 2026-12-24, port of `scripts/firstshot/recall.sbatch`, outputs under `expQ/passes/recall/`) + `scripts/evalcheck/binding.py`, `scripts/longdoc/mem_recall.py` (run as tools, never edited) | nothing trained: `expQ/firstshot/D/checkpoint-2250` (epoch 0.904) and `checkpoint-2489` (epoch 1.0) | 360 gold pages of `mm_docqa_1500_1m` (120 per source), 1,003,520 px, reference `expQ/rebuild/recall/ref_docqa.json` | gate 0 — failing it STOPS the campaign | 2.5 |
| **A. two passes**, fresh from stage 1 | `scripts/passes/pt_passes.sbatch 2` (written 2026-12-24, port of `scripts/qgen/pt_qv.sbatch`, `ALLOW=hf_training.num_train_epochs`, output `expQ/passes/A/`) | `++hf_training.num_train_epochs=2` ONLY → 4,978 steps = 318,578 rows = 2 passes | everything of `expQ/firstshot/D` (the first-shot sets, 159,353 rows; start `expQ/archq3/pt_text_5M_spread/model`; bs 8 × accum 8; lr 3e-5 linear; KL .5 with teacher inputs; 1,003,520 px; fp32 trainable + bf16 frozen base; seed 43) | gate 1 (a stop), then gate 2 | 71 |
| **A-ft. finetunes from A**, seeds 42 and 43 | `scripts/passes/ft_passes.sbatch A <42\|43>` (written 2026-12-24, port of `scripts/qgen/ft_qv.sbatch`) | the start model ONLY (`expQ/passes/A/model`) | the recipe of `scripts/firstshot/ft_fs.sbatch` (28,000 rows = 437 steps = 1 epoch, bs 1 × accum 64, lr 2e-5, bf16, 1,003,520 px, seed) | gate 2 vs `expQ/firstshot/ft_D_s<same seed>` | 22 + 7 reads (per seed: the six-set read 1.9, the 5,000-question read 1.5) |
| **C. control reads on the deciding set** — the two control finetunes, never read on the 5,000 questions | `scripts/lowrate/eval_rate.sbatch <pointer dir> pisco PX=1003520 /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m` with `--env MNT=512 --exclude=homer-[005-009]` (the command of `docs/big_document_test.md` section 5; run, never edited), through pointer dirs `expQ/passes/ctl_D_s42`, `ctl_D_s43` so the files land under `expQ/passes/` | nothing trained: `expQ/firstshot/ft_D_s42`, `ft_D_s43` | the launcher, env, exclusion and one-set-per-job form that gate 2's 5,000-question reads of the arms then repeat exactly | health + the two checks of gate 2's "control reads" line; run during arm A's training | 3 |
| **B. four passes** — behind the owner checkpoint | `scripts/passes/pt_passes.sbatch 4` (fresh, one schedule) or `… cont 2` continued from A | the number of passes ONLY (fresh); continued = one extra listed difference, the linear schedule restarts | as arm A | gate 1, then gate 2 at both seeds | 68–135 + 22 + 7 |
| pre-finetune reads of each trained arm (one recall job + one no-finetune read per arm; D's reads are on disk) | `scripts/passes/recall_passes.sbatch`, `scripts/longdoc/eval_seq.sbatch` (run, never edited) | the stage-2 model | sets, pages, pixel budget and env of gate 0 (`MNT=512 PX=1003520`) | gate 1 | 3 per arm |

Rules: every arm is a committed recipe file, never raw overrides on the launch line. Before launching two arms
that will be compared, diff their resolved configs and list EVERY difference in this table — a comparison with
an unlisted difference is not a result (splare lost both headline claims this way). A relaunch repeats the
original command exactly (a flag left at its default is not a factor, but a changed default is a confound).
- **The base is the first-shot stage-2 recipe alone (`expQ/firstshot/D`), not campaign qv's** (draft's choice, confirmed by the owner 2026-12-26) — its control finetunes and its rebuild files are on disk, so the whole comparison pairs for free, and qv's tasks missed their bar (+2.6 / +0.7 pt, `campaign_qv/REPORT.md`).
- **Arm A is a FRESH run with ONE linear schedule over 2 passes** (draft's choice, confirmed by the owner 2026-12-26), not a continuation of D: D is itself a fresh one-schedule run, so "number of passes" stays the only difference.
- Config checks (`scripts/rebuild/config_check.py`, run inside the launchers, never edited): arm A/B against `expQ/firstshot/D/training_config.yaml`, allow ONLY `hf_training.num_train_epochs` (+ `hf_training.max_steps` for a smoke); the finetunes against `expQ/ft_mm_4b_184778` / `184780` exactly as `ft_fs.sbatch` does. Before a full training run: the CPU `cfg` cell and a 20-step smoke (0.4 GPU-h, firstshot's figure) — plumbing, deciding nothing.
- **Pairing protection (copied from campaign qv, `campaign_qv/CAMPAIGN.md:30-39`).** A recall file pairs only when the nine code md5s the recall launcher prints match the job that wrote D's files (198524) and the node exclusion matches (`--exclude homer-[005-009]`). An answer file pairs only when the six eval-code md5s (`eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py`) match the control read's log (jobs 199747 / 199748 for the finetunes, 201221 for D's no-finetune read). Checked at launch; if any differs, the control is re-read through a pointer dir under `expQ/passes/` in the same conditions (pre-authorised, ≤ 4 GPU-h).
- Outputs under `expQ/passes/**` only. Image answers move on homer-[005-009]: exclude those nodes for every read.
- Wall time: arm A is 4,978 steps × 48.9 s/step = 67.6 h, past the 2-day `--time` the stage-2 launchers carry. Ask `--time 3-12:00:00`; if partition `gpu` refuses that limit, submit at its maximum and let the resume path finish it (`pisco/train.py:249` resumes from the last `checkpoint-N` in the same run dir; at most 250 steps ≈ 3.4 h are lost per segment, counted as spend).

## Decision gates
Noise band 1.2 pt on the fast metric: below it nothing is a result; a tie triggers a seed replicate; above it once still needs a replicate to be "adopted".
Mid-run gate: compare each probe with the incumbent's curve at the same epoch — "on track to tie" is a reason to
redirect, not to finish.
- **Health.** Arm A: 4,978 / 4,978 steps = 318,578 rows = 2 passes (report passes, never bare steps), 0 NaN / 0 inf in the logged loss points, 0 OOM, 0 traceback, config check 1 difference / 0 unexpected, the `[mm-pretrain] task counts` line showing D's mix (text .5, image AE .2, image continuation .05, desc .15, find .1), and after any resume a `global_step` strictly above the previous segment's. Finetunes: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, config check 3 differences / 0 unexpected, last-10 loss beside the control's (health only, decides nothing). Reads: every row judged, `judge_unparseable` 0, 0 `exceeds` in the eval log, ≤ 5% of answers at the cap. A cell failing health is `closed "health"` and relaunched once.
- **Gate 0 — feasibility, ALONE, before any training cell (2.5 GPU-h).**
  (a) *Known positive, CPU, 0 GPU-h, blocking:* `scripts/evalcheck/binding.py --ref expQ/rebuild/recall/ref_docqa.json --model P=expQ/rebuild/recall/p_docqa.json P2=expQ/firstshot/recall/p2_docqa.json D=expQ/firstshot/recall/d_docqa.json --pair P,D P2,D --self-test` must recover, from files already on disk: new minus old ≥ **+2.8 pt** on numbers with both neighbours in order (recorded 39.0 → 44.9 = +5.9 pt [+2.8, +8.9]), reference against itself ≥ 95% (recorded 98.7) and the shuffled floor ≤ 10% (recorded 6–7, the three MODEL rows; the reference row's own shuffled floor is 12.8 and is not one of them) — `QUESTION.md:28-33`.
  *Path corrected by wake 1 (2026-12-26), a clarification, no bar touched:* the old-dataset file is `expQ/rebuild/recall/p_docqa.json` (job 194828); `expQ/firstshot/recall/p_docqa.json` does not exist. `p2_docqa.json` (job 198524, the SAME job that wrote `d_docqa.json`, so the file the pairing-protection md5 rule prefers) is scored beside it; job 206311 shows the two agree to 0.1 pt on all six paired metrics. Run it through a CPU runner, unedited, with its log redirected into this campaign's dir: `expmon launch --exp passes --stage g0a -p gpu-be --cpus-per-task 2 --mem 8G --time 0:45:00 --exclude='homer-[005-009]' -o <R>/expQ/passes/g0a_%j.out -e <R>/expQ/passes/g0a_%j.out -- scripts/qgen/cpu.sbatch scripts/evalcheck/binding.py …` (31 s, `--gres=gpu:0` is in that runner; the `--` before the script path is required for `-o`/`-e`, known_issues row 79).
  (b) *The instrument on a checkpoint, 2.5 GPU-h:* the recall launcher rebuilds the 360 gold pages from `checkpoint-2250` and from `checkpoint-2489` in ONE job; its 5-page plumbing pass must print stride 8 and non-empty text, and both passes must write 360 records.
  **FAIL of (a), or of (b)'s plumbing / record counts, STOPS the campaign**, with that as the finding: the pre-finetune reads cannot screen a longer stage 2, so the question cannot be asked below the price of a whole chain (97 GPU-h per arm).
  Reported, deciding nothing: checkpoint-2489 minus checkpoint-2250, paired per page. Read it as the late-schedule slope ONLY — over those 239 steps the linear schedule holds the rate at ≈ 3.1e-6, a tenth of the 3e-5 peak (derived from `checkpoint-2250/trainer_state.json`, warmup 139 steps) — so a flat result there does NOT say a second pass at full rate is flat.
- **Gate 1 — a stop, after each stage-2 arm, before its 22 GPU-h of finetunes (3 GPU-h).** (i) Page word recall, arm minus D, paired per page (`scripts/longdoc/recall_pair.py --ref expQ/rebuild/recall/ref_docqa.json`): 360 eval gold pages, and 100 held-out dense PDF pages (`slotcheck_dense100_heldout`) beside it. (ii) The stage-2 model read with NO finetune on the 1,500 document questions (`scripts/longdoc/eval_seq.sbatch`, `MNT=512 PX=1003520`), paired against D's read (.603, job 201221, `expQ/qgen/D_s2/eval`).
  **The finetunes start unless BOTH (i) on gold pages and (ii) are inside ±1.2 pt** — a pass that changes neither what the slots rebuild nor what they answer leaves the finetune nothing new to use: then BLOCKED.md with the table, recommendation "stop", NEXT `waiting-owner` (this stop rule is the draft's choice, confirmed by the owner 2026-12-26). Same stop if page word recall is ≤ −3 pt with its CI wholly below 0 (qv's gate-1 guard, `campaign_qv/CAMPAIGN.md:46`): repeating the rows cost the slots their general content.
  Reported, deciding nothing: numbers rebuilt and numbers with both neighbours in order (`scripts/evalcheck/binding.py --pair`), the 100 held-out dense pages (±4 pt, job 200735) as the memorisation read — a rise on pages the stage 2 never saw is not memorisation — and whether pass 2's training loss drops faster than pass 1's (a loss alone decides nothing, owner).
- **Gate 2 — the decision (the 5,000 document questions, paired per question, cap 512, seeds 42 AND 43).** Two reads per seed of the arm's finetune, each launched exactly as its control's: (1) **the deciding read**, `eval_data/mm_docqa_5000_bal_1m`, one job, the command of arm C; (2) the six house sets the control was read on, ONE job (`scripts/longdoc/eval_seq.sbatch`, `--env MNT=512 --env PX=1003520`, same set order and `--exclude`), for the guards. Both against `expQ/firstshot/ft_D_s<same seed>`, compared with `scripts/paired_judge.py`. **PASS (owner, 2026-12-28, REQUEST "passes at +1") = on the 5,000 questions the pooled difference of the two seeds (10,000 question-seed pairs, each seed against its own control) is ≥ +1.0 pt AND each seed's own difference is above 0; no guard loses ≥ 1 pt with its CI wholly below 0** (guards, one per modality as the owner requires: photographs `mm_naturalqa_1500`, text `text_mrqa_ood_1500`, HotpotQA at 10 paragraphs); same compression (8 tokens per slot). Reported beside it, deciding nothing: **the same pooled number read against the +2.0-pt bar this law carried from 2026-12-24 to 2026-12-28** (the owner asked for +1 deciding, +2 beside it), each seed's difference with its CI and McNemar counts, the 1,500 gating questions as a subset (`parts.json`) with the earlier bar (+3 pt at both seeds), the held-out and the new questions, per source.
  - **Control reads (arm C), before any arm read is paid for:** health as every read (5,000 rows judged, 0 unparseable, 0 `exceeds`); the control's 1,500 gating rows inside the set give back its stored 1,500-question file (0 verdicts differ; measured on the reference finetunes, `docs/big_document_test.md` section 3 — a difference means the two reads do not pair: BLOCKED.md); and the known positive on this set: the uncompressed decoder (job 204890's file) beats `ft_D_s42` by ≥ +10 pt (the reference finetunes sit 15.3 / 15.6 pt under it).
  - Pair only reads made alike (`docs/batching_diagnosis.md`): same launcher, same one-set-per-job form, same precision, the six eval-code md5s equal.
  - Blocking known positive the pairing must recover: the uncompressed decoder beats `ft_D_s42` on documents by ≥ +10 pt on the same questions (recorded +18.3 pt [+15.9, +20.5], ledger 2026-12-18 wake 4). Run on existing files before any eval is paid for.
  - Both seeds always run. If seed 42's documents difference has its CI wholly below 0, stop at one seed → BLOCKED.md.
  - Reported, deciding nothing: held-out documents (n 365) and charts, per source, the digit split (`scripts/qgen/gate2_split.py`), the share of answers at the cap, tokens per slot, and the gap to the uncompressed decoder.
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
  - Which data a repeat would use: **there is none ready, and the wake may not build one.** The held-out documents (n 365) and the new questions are now INSIDE the deciding set. A PROMISING arm goes to the owner as ONE question and the wake starts nothing.
- **Owner checkpoint:** before arm B (four passes) — it is the larger part of the budget (68 to 135 GPU-h) and its cheapest form depends on arm A's answer. At it the wake recommends the cheapest sound option first: two more passes continued from arm A (+68 GPU-h, ONE extra listed difference — the schedule restarts) against a fresh 4-pass run (135 GPU-h, no confound). **This is the only owner checkpoint** (draft's choice, confirmed by the owner 2026-12-26); gate 0, the control reads and arm A (≈ 106 GPU-h to a decision) run without one, as campaign qv's arm did, because the owner asked for this campaign knowing one extra pass costs 32 GPU-h (`QUESTION.md:61`).
- **While waiting:** during arm A's ~68 h of training, and while the arm-B question is open, the campaign runs what does not depend on it: gate 0's CPU readings, the control reads on the 5,000 questions (arm C), the eval-code md5 comparison against the control reads (and the control re-reads if they differ), the health curves from `trainer_state.json`, `docs/passes_results.md`, STATE.md. NEXT is `waiting-owner` only when nothing else in this law is left.
- **Gate check:** gate 0 (a): n 360, a re-derivation of recorded numbers; threshold +2.8 pt = the recorded CI's lower bound (draft's choice, confirmed by the owner 2026-12-26). Gate 1 (i): n 360, measured half-width ±2.2 to ±2.5 pt with a seed floor of 1.9 pt on this set (ledger 2026-12-14, job 198524), so the ±1.2-pt "no change" band is INSIDE the noise — it is read as "no change was registered", never as "the models are equal", and it only stops, never passes. Gate 1 (ii): n 1,500, half-width ±2.0 pt. Gate 2: n 5,000 per seed, measured standard error 0.56 pt per seed and 0.43 pt pooled, so the set detects 1.5 pt with one seed and about 1.2 with two (`docs/big_document_test.md` section 3, `scripts/bigeval/power_big.py`); under the bar in force since 2026-12-28 (pooled ≥ +1.0 pt, both seeds positive) a change truly worth +3 pt passes 100% of the time, +2 pt 99%, +1.5 pt 88%, +1 pt 50%, +0.5 pt 12%, and a true 0 pt passes 1% (200,000-draw simulation on the measured per-seed 0.56 / pooled 0.43 pt standard errors, `expQ/passes/gate2_power_bar1.txt`, wake 9; under the +2-pt bar this law carried until then the same chain read 99 / 50 / 12 / 1 / 0 / 0%, `docs/eval_power_proposal.md` section 5). The guards are n 1,500 (half-width ±2.0 pt); the 1,500-question subset, the held-out documents (n 365, ±4.1 pt) and the held-out dense pages (n 100, ±4 pt) only report. Every sign test here has ≥ 100 pairs. Each gate is run once on files that already exist before a GPU-hour is spent.
- **On acceptance:** nothing is switched on by the wake. Of the five parts of a proper judge this project has three: the judge is frozen for the wake (`scripts/judge_*.py`, `scripts/paired_judge.py` are "never" in "## Patchable" and `CAMP_PATCH_LINES=0`), its blocking known positive runs at every gate (uncompressed − `ft_D_s42` ≥ +10 pt on documents), and every comparison is paired per question on sets no arm tuned on. MISSING: a second program testing the judge on planted cases (`scripts/judge_agreement.py` exists but its human sheet still waits on the owner, `HANDOFF.md:62`), and any tool that reverts a trained recipe on a worse yardstick. So a passing chain is **opt-in**: it reaches the pisco chat as a candidate stage-2 recipe and the owner as ONE question with the table; it is never left switched off in silence.

## Budget and caps
- **GPU-hours for the whole campaign: 200** (owner, 2026-12-24: "budgets ok"). Built from measured costs: one stage-2 pass 32.0 h (job 196755) / 33.8 h at 48.9 s/step (job 199964); one finetune 10.9 / 11.0 h (201166 / 201167); a six-set judged read 1.9 h (201219); a three-set read 1.1–1.6 h (201168 / 201221); a two-pass recall job 2.1 h (200735). a read of the 5,000 questions 1.2–1.6 h (204891 / 204892). Arm A to a decision ≈ 106 (gate 0 2.5 · control reads 3 · stage 2 71, including one resume's lost steps · gate-1 reads 3 · finetunes 22 · reads 7); arm B continued ≈ 100 more, which takes the campaign to ≈ 206 — said at the checkpoint, the owner decides. A FRESH 4-pass arm B costs 167 more and takes the campaign to ≈ 273: that is its own owner decision at the checkpoint. Over 200: BLOCKED.md.
- Cells ≈ 26 (`CAMP_MAX_CELLS=26`; per trained arm — cfg, smoke, 1–2 training segments, recall, no-finetune read, 2 finetunes, 2 six-set reads, 2 reads of the 5,000 questions, 2 CPU readings — plus the 2 control reads). Wakes ≈ 30 (qv used 4 over 3 days, firstshot 15 over 7). Both figures are the draft's, confirmed by the owner 2026-12-26.
- **Set in campaign.conf by the pisco chat on 2026-12-26 (the wake may not edit it, hard rule 3):** `CAMP_PARTITIONS='gpu gpu-be'` (the reads and CPU cells run on `gpu-be`), `CAMP_COMMIT_PATHS='scripts/passes docs/passes_results.md'`, `CAMP_RELATED='textarm'`, `CAMP_MAX_CELLS=26`, `CAMP_PACE=0`. `CAMP_PATCH_LINES=0` stays (the pisco chat wrote the three launchers: owner, 2026-12-24). `CAMP_MAX_TRAIN=2`, `CAMP_MAX_SUBMIT_PER_WAKE=1`, `CAMP_GPU_TYPE='a100'`, `CAMP_NOISE_PT=1.2` stand.
- at most CAMP_MAX_TRAIN trainings in flight; at most CAMP_MAX_SUBMIT_PER_WAKE new submissions per wake (campaign.conf)
- every launch: `--time` from measured s/step × steps × 1.25; `--mem`/`--cpus` right-sized from a profile run. Trainings: 1 A100, `-p gpu`, `--requeue`, `--mem 120G`, after `gpucap land a100 1`. Reads and CPU cells: `-p gpu-be --exclude=homer-[005-009]`, CPU with `--gres=gpu:0`.
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL
- **Stop rule:** the campaign closes when gate 0 fails, when a gate-1 stop is confirmed by the owner, or when gate 2 is read at both seeds for every launched arm.

## Deliverable — how results reach the owner
`docs/passes_results.md` (written by the wake, committed by the tick): gate 0's slope table, gate 1's rebuild table,
gate 2's answer table (the 5,000 questions per seed and pooled, then the 1,500 gating questions as a subset and the guards). Every column names its metric, unit and direction; every table carries the uncompressed decoder
on the same questions, the gap to it, and the compression column (tokens per slot, slots per page), and reports passes
and rows seen, never bare step counts. Plus the default page `expmon display --exp passes` (Settled / Open, the
family's results table with live state). A result that exists only as a number in a log is not delivered; lacking
tooling for it is a gripe (`expmon gripe`), not an excuse.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a campaign job FAILED / NODE_FAIL / TIMEOUT for a transient cause (preemption without resume, node failure, a wall-time misestimate) | relaunch the same recipe, `--time` re-derived | max 2 relaunches per cell, then BLOCKED.md |
| a TRAINING cell of this campaign ends TIMEOUT with its run dir intact and a `checkpoint-N` newer than the previous segment's | relaunch the SAME recipe (it resumes from that checkpoint); record passes done and steps lost | max 4 resume relaunches per training cell, and only while `global_step` advanced since the previous segment |
| the six eval-code md5s (or the nine recall md5s) differ from the control read's log at read time | re-read the control model through a pointer dir under `expQ/passes/`, same launcher, env and exclusions | ≤ 4 GPU-h, once per control model |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing jobs at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| collapse: grad→0 ∧ l0→0, or loss pinned at ln(#candidates) for 2 probes, or NaN | `expmon kill`, `expmon verdict <jid> closed "<why>"` | never relaunch the same cell |
| `starved util=NN%` on a run older than 1 h | `expmon occupancy`; if the recipe is the cause: kill, `expmon optimize` (profile rung), relaunch the best-fit | 1 optimize sweep per arm |
| a grid cell of a listed arm is missing | `expmon sweep --exp passes --dry-run …`, then the real sweep | within CAMP_MAX_SUBMIT_PER_WAKE |
| a job PENDING > 6 h for Resources with an oversized request | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| a job PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| the expmon daemon is gone | `expmon daemon` | — |
| a probe/eval straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
Before any relaunch and before any counted run (each rule cost real runs; the cases are named):
- **Look before a retry.** The verdict of the failed run quotes one line of that run's OWN output with its `path:line`
  (log, build log, dump). No quote, no relaunch: a guess is not a cause (nle_sim uetools: 8 cells relaunched on a guess;
  each cause was in the run's own files).
- **First run on real output.** Every new script (a check, a parser, a judge) runs once on a tiny real case, and its
  check reads REAL tool output, before any counted run. A self-test on hand-written text never counts (uetools: a
  checker passed 5/5 on hand-written dumps and had never read a real one).
- **Smoke before a scarce run.** After any change to the code a counted run executes, one cheap smoke (the smallest
  case) runs first. A smoke is not a counted run and is named as one in its verdict (nle_sim ownengine: 13 scarce pod
  jobs lost, mostly to faults a 3-pose smoke shows).
- **Dry runs in a named folder.** A CPU dry run writes under `<out>/dryrun/<tag>/`, each path written out in full: not
  `/tmp`, no shell variable for the folder, no `rm -rf` to clean it (rename it `VOID_<tag>`). The wake hook refuses
  those, and three refusals end the wake (ownengine).
Anything else: BLOCKED.md and stop.

## Patchable
`none` while `CAMP_PATCH_LINES=0` (campaign.conf): the wake may not edit or create code, so the three launchers this law
needs — `scripts/passes/pt_passes.sbatch`, `scripts/passes/ft_passes.sbatch`, `scripts/passes/recall_passes.sbatch`,
written and smoke-tested by the pisco chat on 2026-12-24 (owner: "yes, write the launcher scripts") — must be committed
before the first arm. A launcher that needs a change is a hand-off to the pisco chat, never a wake's edit.
Never, whatever that setting: `pisco/**`, `pisco/configs/**`, `scripts/eval_mm_docqa.py`, `scripts/judge_*.py`,
`scripts/paired_judge.py`, `eval_mm_4b.sh`, `scripts/firstshot/**`, `scripts/longdoc/**`, `scripts/rebuild/**`,
`scripts/evalcheck/**`, `scripts/qgen/**`, `data/**`, and every `expQ/` dir of another label.

## Live siblings and what this campaign keeps off
- **Three campaigns of this project are live (2026-12-26):** `textslots` (page transcription as extra slots; 2 finetunes ending, then reads), `textarm` (more text rows in the finetune; 2 finetunes running, 2 more to come from `expQ/firstshot/D/model`) and `textonly` (text-only training ladder; one finetune at a time). Each brief lists them with their state. They share partition `gpu` with this campaign (per-user cap: 8 running jobs; a job of this campaign PENDING on that cap is not a fault and is never moved or killed), the A100s, and the training/eval file freeze.
- **This campaign writes only under `expQ/passes/**`, `scripts/passes/**`, `campaign_passes/**` and `docs/passes_results.md`** (plus the fixed log files of the launchers it runs unedited, `expQ/longdoc/eval_seq_<job>.out`, `expQ/lowrate/eval_rate_<job>.out`), launches only with `--exp passes`, and never kills, duplicates or re-reads another label's job. It touches no file under another campaign's folder, `scripts/firstshot/` or `expQ/firstshot/`. Their files it READS: D's recall files, D's and the control finetunes' eval files, `expQ/evalcheck/stage_weights.json`, the uncompressed decoder's read of the 5,000 questions.
- The pisco chats run their own cells under the labels `evalcheck` and `bigeval` on the same A100s.
- **The Reranking project** runs its own jobs on these partitions (`lw-100k-mix_v2_qwen4`, `pisco_yesno`, `mm_query`, `mm_bench`, `expmon-Reranking` in the drafting queue): GPUs are shared, never reserved, and a job this campaign does not own is never touched.
- Owner rule binding here: **no edit to training or eval files while any campaign or chat has cells running or queued** (`CLAUDE.md`). This campaign adds no row to any dataset, so `scripts/dedup/page_hash.py` is not needed (it is required only when rows are added).

## Dead ends — do not retry (each with its source)
- More passes or more rows in the FINETUNE (stage 3): held-out loss flat from step 100 (.365 → .369, `expQ/rebuild/ft_P_s42`; `campaign_textarm/QUESTION.md:47`). This campaign lengthens stage 2 only.
- The CONTENT of the stage-2 dataset: new page sources gave documents −0.9 / 0.0 pt (`campaign_firstshot/REPORT.md`, `docs/firstshot_results.md`); detail questions + value targets +2.6 / +0.7 pt against a +3 bar (`campaign_qv/REPORT.md`).
- Route-then-expand, raw page / raw tile, picked-page tricks — as an arm OR as a proposal (owner 2026-11-18, `docs/review_2026-11-18.md`). Question-dependent slots / OSCAR-style (owner 2026-12-10, `HANDOFF.md:8-10`).
- Freezing a compressor for a task it was not finetuned on: HotpotQA −4.6 / −4.5 pt (firstshot gate 3, `campaign_firstshot/REPORT.md`).
- Long stage-1 chunks at 1,024 / 2,048 tokens (−4 to −6 pt documents, `HANDOFF.md:58`); training at 16 or 32 tokens per slot (16: −7 pt documents, `HANDOFF.md:57`); cleaned finetune labels (campaign rebuild, arm L: no gain).
- Never train on `data/qgen/targets/charts_table.jsonl` (unverified tables, 11% axis guesses).
- **Out of scope here, named so the wake does not drift** (draft's choice, confirmed by the owner 2026-12-26) — the same number of steps on NEW pages (it separates "more practice" from "memorising the pages") and the stage-2 learning-rate sweep (the owner's other word, "LR"). Each is a second variable and its own campaign; if arm A passes, the new-pages control is the first follow-up and goes to the owner as ONE question.

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted. A campaign seeded
deliberately unfinished names the properties the wake may not weaken while fixing (GUIDE.md).
**Prediction, written before any cell, kept and marked if wrong:** arm A raises page word recall on the 360 gold pages
by +2 to +5 pt and moves the no-finetune document read by +1 to +3 pt, so gate 1 does not stop it; gate 2 lands between
0 and +2 pt on documents at both seeds. The predicted NUMBERS are kept exactly as written; the BAR under them has moved twice — +3 pt at both seeds until the deciding test changed on 2026-12-26, +2 pt pooled until the owner's REQUEST of 2026-12-28, **+1 pt pooled now** — so the same prediction now STRADDLES the bar: its top half (+1 to +2 pt) would pass, its bottom half (0 to +1 pt) would not, where under the +2-pt bar no part of it passed. Guards flat, because the finetune has
erased every stage-2 head start measured so far.

## Hard rules
1. Submissions only via `expmon launch --exp passes` / `expmon sweep --exp passes`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` a run dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND a replicate.
5. Report epochs / rows seen, never bare step counts (steps are incomparable across effective batch).
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left.
7. Project rules (owner): one variable per arm, never stacked into a running arm (2026-10-30); two seeds (42, 43) and
   the paired Qwen3-8B rubric judge at cap 512 decide — a training loss alone decides nothing (2026-12-24); documents
   are compressed WITHOUT the question (2026-12-10); every capability is read on text, images and mixed documents;
   never compute on the login node; see "## Dead ends — do not retry".

## Wake checklist (expmon grid tooling)
1. `expmon grid passes` — where every cell stands (state, verdict, factors, RESULT / latest probe).
2. `expmon verdict <jid> closed|best "<why>"` for decided arms.
3. Fill missing cells: `expmon sweep --exp passes --stage <S> --parent <jid> --dry-run <launcher> 'V=a,b'`, then for real.
4. `expmon probe <jid> --step <epoch> <metric>=<val>` for in-flight arms.
5. Rewrite STATE.md; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails  and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO passes: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
