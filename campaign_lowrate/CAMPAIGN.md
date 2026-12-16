# CAMPAIGN lowrate — pisco   (the law; the agent re-reads this every wake; rewrite, never append)

created 2026-12-14 · kind **probe** · root `/beegfs/scratch/user/hdejean/pisco` · window until **2026-12-31** (launches allowed through that day 23:59) · owner  · wakes run `claude-opus-5`

A probe campaign runs many short inference/evaluation cells (minutes each) and decides on counts or metrics
against a baseline cell — not on training curves. The binding constraint is submissions per wake and queue
time, not GPU-hours (navmem: 0.4 of 12 GPU-h used, cells of 1m42–3m17).

## Mission
**Question (owner 2026-12-14, `campaign_lowrate/QUESTION.md`):** for long documents, do more `<MEM>` slots help?
Read today's finetunes at a LOWER compression rate — 4 and 2 tokens per slot instead of the trained 8, so 2× and 4×
more slots — **at inference only, no training**, and see how accuracy behaves with document length. Lower rates were
never read on long documents (QUESTION.md:5-7).
**What decides (owner, QUESTION.md:34-39; reported, not a training decision):** rate R − rate 8 per set and seed —
judge accuracy, 95% CI, McNemar — plus slots per question, share of answers at the cap, and the length pattern from
4 to 10 to 40 pages. Owner's reading, fixed in advance: **a gain ≥ +3 pt with the CI above 0 at both seeds on 10 AND
40 pages** → a trained low-rate chain is worth proposing; a gain at 10 pages but a loss at 40 → the decoder must
first be trained to read many slots; no gain anywhere → more slots is not the lever.
**Regime of every number:** judge accuracy in [0, 1], pt = .01, Qwen3-8B rubric judge (`scripts/judge_mm_docqa.py`,
greedy), **answer cap `MNT=512`**, `PX=1003520`, paired per `query_id` by `scripts/paired_judge.py` (bootstrap 95% CI
+ exact McNemar). Sets, read as campaign longread read them: `eval_data/longdoc_pages_1500_p10` and `…_p40`
(1,407 questions each, 10 / 40 consecutive pages of one PDF, `TOPK=1000 CML=1024`), house documents
`eval_data/mm_docqa_1500_1m` (1,500 questions, 4 pages, `TOPK=4`) as the short-document guard. Both seeds always
(an effect under ~3 pt needs two, QUESTION.md:13).
**Models, held fixed, nothing is trained here:** `expQ/rebuild/ft_P_s42/model`, `expQ/rebuild/ft_P_s43/model`
(HANDOFF.md:104; `config.json`: `compr_rate` 8, `compressor_mem_layout` spread, `mem_position_stride` 8,
`image_max_pixels` 1003520). The ONE variable is `eval_mm_4b.sh`'s 5th positional argument → `--image_compr_rate`
(`eval_mm_4b.sh:24,33`, file suffix `_r<RATE>`). The stride stays the checkpoint's 8: changing it is a second variable.
**Rate-8 references (read, never re-launched unless the same-code check below says so):** control s42 .505 / .419 and
s43 .514 / .444 at 10 / 40 pages, .650 / .646 on house documents; uncompressed decoder on the same questions
.672 / .659 / .824 (`docs/longread.md:20-29`). Files: `expQ/longread/ctl_P_s4{2,3}/eval/` (pre-merge code) and
`expQ/longread/ctl_P_s43_m2/eval/` (post-merge, job 196490, all five sets); `expQ/base_qwen35_4b/eval/` (uncompressed).
**Headline score:** none: measures only — owner OK: "can you just try first with low compression rate (20 to see how it behave" and "yess and 20 means rate=2" (pisco chat, 2026-12-14); retrieval, equal-token raw baseline and the missing control reads: "ok yes ... prepare all" (same day). The owner reads the tables to decide whether a model TRAINED at rate 4 / 2, or retrieval, is worth a round.
whether a model TRAINED at rate 4 or 2 (≈ 60 GPU-h, a new chain from stage 1) is worth a round" (QUESTION.md:34-37,
2026-12-14). The scores it bears on are the control's .505 / .514 (10 pages), .419 / .444 (40 pages) and .650 / .646
(house documents) above; this campaign moves none of them, it reads the same models differently.
**Text is out of scope here, and why:** the eval exposes only `--image_compr_rate`; a text slot rate at inference
would need a change in `scripts/eval_mm_docqa.py` / `pisco/**`, which are "never" paths (owner rule, `CLAUDE.md`).
Named as a limitation in the deliverable and as a hand-off candidate, never patched here.
If it replicates or extends a paper, `papers/<slug>.md` (`expmon paper`, skill `paper`) is the source of every number
quoted here — cite the card, not the PDF.

## Arms — what varies, what is held constant
Launcher for every cell: `scripts/lowrate/eval_rate.sbatch` (WRITTEN by the pisco chat 2026-12-14: a copy of
`scripts/longdoc/eval_seq.sbatch` that passes env `RATE` as `eval_mm_4b.sh`'s 5th argument and env `LIMIT` as its 3rd;
smoke it with `LIMIT=20` first). Models are
symlinks `expQ/lowrate/m_s4{2,3}/model` → `expQ/rebuild/ft_P_s4{2,3}/model`, so files land in `expQ/lowrate/m_s4X/eval/`
and no recorded dir is written. `--decoder_max_length` per cell (`DML`; a prompt over it is an error, never a trim,
`scripts/eval_mm_docqa.py:285-289`), from the recorded max slots (`docs/longdoc_diagnosis.md:285-294`) × 8/rate + 440:
house r4 2048 (default) · house r2 3072 · p10 r4 3328 · p10 r2 6144 · p40 r4 11264 · p40 r2 21504.
| arm | cell launcher (committed) | factors (what varies) | held constant | baseline cell | gate (metric vs baseline) | cells |
|---|---|---|---|---|---|---|
| **F. feasibility trials** (ALONE, first; seed 42) | `scripts/lowrate/eval_rate.sbatch` with `LIMIT=20`, one job per set, rates 8 → 4 → 2 inside it | the rate, on 20 questions | model, set, PX, TOPK, CML, MNT, node | the rate-8 run of the same job | **feasibility gate below; failing it on 10 pages STOPS the campaign** | 3 |
| **S. same-code check** (owner, QUESTION.md:30-31) — **DONE 2026-12-15, PASSED** | same launcher, rate 8, `LIMIT=100`, one job per seed (p10 then p40) | nothing; today's code on the recorded questions | everything | the recorded rate-8 file of that model and set | 100 / 100 identical answers → pair with the recorded file; else that set is re-read in full at rate 8 (arm R). **Result: 100/100 predictions, judge verdicts and slot counts on BOTH long sets, job 198727.** Seed 43 needed no cell (its twin `ctl_P_s43_m2` is already post-merge) | 2 planned, **1 spent** |
| **A. rate 4** (the main arm) | same launcher, `RATE=4`, one job per seed: house → p10 → p40 on one node | 8 → 4 tokens per slot | model, sets, PX, TOPK, CML, MNT, judge, stride 8 | the rate-8 file of the same model and set | gate G1 + G2 | 2 |
| **B. rate 2** | same launcher, `RATE=2`; per seed: house → p10 in one job, p40 in its own job | 8 → 2 tokens per slot | as arm A | as arm A | gate G1 + G2; the p40 cell runs only if arm F passed it | 3-4 |
| ~~**R. reference re-read** (contingency, only on an S failure)~~ **CLOSED UNUSED 2026-12-15** | — | — | — | — | arm S passed 100/100 on BOTH long sets (job 198727), so every seed-42 cell pairs with the recorded pre-merge file; no re-read is owed. 1.2 GPU-h returned to the budget | **0** |
| **E. equal-token raw baseline** (owner 2026-12-14, "prepare all") | same launcher, MODE `base` (the uncompressed decoder), `PX` = 125,952 / 251,904 / 501,760 px (≈ 123 / 246 / 490 visual tokens per page = the slots of a page at rate 8 / 4 / 2); `MINPX` below each PX | the pixel budget only | sets, TOPK, CML, MNT, judge | the compressed read at the SAME tokens per page (rate 8 ↔ 125,952 px, 4 ↔ 251,904, 2 ↔ 501,760) | reported: a rate is worth TRAINING only if compressed at that rate beats the raw page shrunk to the same tokens; house + p10 + p40, no seed (base model) | 3 |
| **T. retrieval, top-K pages kept as slots** (owner 2026-12-14) | `scripts/lowrate/rank_topk.sbatch <set>` (WRITTEN by the pisco chat: ColQwen2 ranks each question's own pages, then builds `eval_data/<set>_colqwen_top{4,8}` with the top-K pages in document order) for p10 and p40; then the same eval launcher, rate 8, on those sets, both seeds, and MODE `base` once | which pages are read (top 4 / top 8 of the document) | model, rate 8, PX, CML, MNT, judge; nothing raw: compressed pages stay slots | the all-pages read of the same model and length (p10 / p40, rate 8) | reported: top-K − all pages per seed and length (judge, paired); the build prints recall@K (share of questions whose answer page survives); fixed reading below | 2 rank + 3 eval |
| **C. missing control reads** (owner 2026-12-14) | same launcher, rate 8, both seeds | nothing (new sets for the fp32 control) | as arm A | the 184778 / 174908 files recorded on these sets (different models: reported side by side, never paired across models) | reported: gives the fp32 control on 20 pages (`longdoc_pages_1500_p20`), long text (`longdoc_text_1500`, CML 1024), mixed (`longdoc_mixed_1500_m10/m20/m40`) and MP-DocVQA whole documents (`mm_docqa_longdoc_1m`, TOPK 20) | 2 |
| **M. do the extra slots hold more of the page?** (question review 2026-12-14) | `scripts/lowrate/recall_rate.sbatch` (this campaign's launcher, written 2026-12-14: spec `NAME:ARM:SET:PER_SOURCE:RATE`, passes `--image_compr_rate RATE` to `scripts/longdoc/mem_recall.py`, the stride-aware recall probe, never the legacy `probe_mem_recall.py`; outputs `expQ/lowrate/recall/`) at rates 8 / 4 / 2 on the control's STAGE-2 model `expQ/rebuild/P/model` (the transcription task lives in stage 2), eval gold pages `mm_docqa_1500_1m`, 120 per source, reference `expQ/rebuild/recall/ref_docqa.json` | the rate | pages, reference, model | rate 8 of the same job | reported: page word recall per rate, paired per page (`scripts/longdoc/recall_pair.py`). Known positive first: the rate-8 row must reproduce the recorded `expQ/rebuild/recall/p_docqa.json` (same model, pages, 120 per source) within ±1 pt of page word recall, else the rate rows decide nothing. Tells "the extra slots hold nothing new" (recall flat) from "they hold more but the decoder trained at 8 cannot use them" (recall up, answers flat) | 1 |
| **A20. rate 4 on 20 pages** (question review 2026-12-14) | same launcher, `RATE=4`, `longdoc_pages_1500_p20`, both seeds | 8 → 4 tokens per slot | as arm A | arm C's rate-8 read of the same set and seed | reported with A: three paired lengths (10 / 20 / 40) instead of two | 2 |
| **A4s. rate 4 with position step 4** (third question review) | same launcher, `RATE=4` plus `CFG="mem_position_stride=4"` (eval_mm_4b.sh's config-override switch; no file edited), p10 and p40, seed 42 | the decoder position step 8 → 4 (= the rate, the design rule in `pisco/model.py`) | as arm A | arm A's rate-4 read of the same set and seed (step 8) | reported: whether the step matters at rate 4; a model trained at rate 4 would use step 4 | 1 |
| **AT. rate 4 on long text** (third question review) | same launcher, `CFG="compr_rate=4"` (text slots are set by the config, not by IMAGE_RATE; check in the first 20-row trial that slots per question double), `longdoc_text_1500`, CML 1024, both seeds | text rate 8 → 4 | as arm C's text read | arm C's rate-8 text read of the same seed | reported with A: the rate effect on text vs pages | 2 |

Rules: every arm is a committed launcher + a committed cell spec, never raw overrides on the launch line. A
comparison with a difference not listed here is not a result. A relaunch repeats the original command exactly.
- Every intent note records the md5 of `eval_mm_4b.sh`, `scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`,
  `scripts/paired_judge.py`, `pisco/model.py`, `pisco/mm_collator.py`, the `DML` used and the git SHA. Post-merge md5s
  (since 9ac6bf7, 2026-12-11): eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge 02bc8748, paired_judge b1b5135d,
  model 2a1cc007, mm_collator 5a8bb256 (`campaign_longread/STATE.md:44-45`). Seed 43's twins are post-merge
  (`ctl_P_s43_m2`, job 196490); seed 42's are pre-merge, which is what arm S tests.
- GPU cells: `-p gpu-be --gres=gpu:1 --exclude=homer-[005-009],homer-[011-014],homer-017,homer-019` (image answers move
  on 005-009; 011-014 / 017 / 019 gave CUDA Error 802 after the 2026-12-09 reboot, `campaign_longread/STATE.md:64`),
  `--mem 16G` (MaxRSS 9.8 GB × 1.5), `--time` = measured wall × 3.

## Decision gates
Noise band 1.2 (in the metric's units) vs the
baseline: below it nothing is a result; a tie triggers a repeat with another seed/split; above it once still needs
the repeat to be "adopted". Decide arms as soon as their cells complete — do not wait for the whole grid.
- **G1 (the reading, per set, rate and seed; n 1,407 long / 1,500 house, paired per `query_id`).** Δ = rate R − rate 8
  by `scripts/paired_judge.py`. **GAIN = Δ ≥ +3 pt with the 95% CI above 0 at BOTH seeds** (owner's bar,
  QUESTION.md:37-38); LOSS = the CI wholly below 0; otherwise "no effect, CI inside ±3 pt". Reported beside every row:
  slots per question, share of answers at the cap, the uncompressed decoder on the same questions, the compression rate
  (tokens per slot, slots per page), McNemar counts.
- **G2 (the length pattern; a NEW metric, so it states its n and its control).** Δ_len_rate = (Δ at 40 pages) −
  (Δ at 10 pages), paired per question, n = 1,407, by `scripts/longdoc/length_effect.py --strip_bucket` (exists; run,
  never edit). **Known-positive it must recover first (CPU, 0 GPU-h):** campaign longdoc arm U's recorded D = +2.8 (s42)
  / +3.3 (s43) from `expQ/longdoc/length/U_D_pages_s4{2,3}_judge.json` within ±0.1 pt, and exactly 0 for a file paired
  with itself (the check campaign longread ran as job 195792). House documents (4 pages) are a different question set,
  so the 4 → 10 → 40 shape is read as three Δ with their CIs, never as a paired difference.
- **G1b (REPORTED, never a gate; added 2026-12-16 after the verifier flagged it as a comparison the Arms table
  did not list).** Rate R vs rate R' of the SAME model on the SAME set, paired per `query_id` by
  `scripts/paired_judge.py` — the only difference is the one knob this campaign varies, so it is admissible,
  but it decides no arm and no gate: it is reported next to G1 to say which low rate is better. n 1,407 (long
  sets) / 1,500 (house). Its control is the same one G1 uses: a file paired with itself gives exactly +0.000
  (run at both seeds), and the law's recorded re-read spread (0.0 pt at 40 pages and house, +0.9 pt at 10
  pages) bounds what counts. Never computed by subtracting two Δ-against-the-trained-rate numbers — that
  subtraction has no interval and no McNemar (known_issues row, 2026-12-16). Measured values are recorded as
  probes on the rate-2 cells (199325 / 199563 / 199776 / 199777) so the grid backs them.
- A NEW metric (one the wake designs itself) closes nothing until its row here states its n (cells or pairs) and
  a known-positive control it recovers (variety shipped a null built from one seed pair). Next to any threshold count, report the paired per-item test —
  navmem's count showed nothing where a paired sign test found the one real effect (98 closer / 59 farther, p=0.002; control p=0.22).
- Headline claims in STATE.md and the ledger are prefixed `provisional:` until the next critic pass, or until the
  next wake re-derives them from `expmon grid`.

**The feasibility gate (arm F; the 10-page trial is the cheapest cell and runs ALONE, before any arm spends a
GPU-hour; ≈ 0.2 GPU-h).** One job, seed 42, `eval_data/longdoc_pages_1500_p10`, `LIMIT=20`, rate 8 then 4 then 2, same
node, same 20 questions. Numbers and thresholds:
(a) **the rate knob took effect**: slots per question = 2.00 ± .02 × the rate-8 count at rate 4 and 3.99 ± .02 at rate 2
(`n_mems = len//rate + 1`, ≈ 123 / 246 / 491 slots per page at 1,003,520 px). A ratio of 1.0 is a bug, not a finding:
fix the launcher and re-run. (b) **it runs**: no OOM on one A100 80 GB, no `exceeds --decoder_max_length` error at the
`DML` above, every row judged. (c) **it is affordable**: marginal wall per question at rate 4 ≤ **3×** the rate-8 wall
of the same job (the owner's rule, QUESTION.md:28-29; measured as a difference of walls so the model-load fixed cost
cancels). **FAIL on (b) or (c) at rate 4 on 10 pages → the campaign STOPS**, finding: "today's rate-8 models cannot be
re-read at 4 tokens per slot on long documents inside the eval's budget", with the three walls and the memory peak;
BLOCKED.md, NEXT `waiting-owner`. The p40 and house trials follow and gate only their own cells: rate 2 at 40 pages
runs only if it clears (b) and (c) there, else that cell is dropped and the deliverable says why (QUESTION.md:29).
(d) **positions** (CPU, same job's log, 0 GPU-h): max decoder position id = max slots × stride 8; 118,232 has already
been run (mixed 40 pages, `docs/longdoc_diagnosis.md:296`), rate 2 at 40 pages needs ≈ 157,000 — check it against the
decoder's `max_position_embeddings` before that cell; over it, the cell is dropped with that as the finding.
**A health number per arm, reported next to every score** (a 0.0 that is a bug looks exactly like a negative result):
`mems_used` ÷ the rate-8 twin's = 2.00 / 3.99 as above; every row judged and `judge_unparseable` 0; 0 `exceeds` in the
eval LOG (never grep the result json); ≤ 5% of answers at the cap; one attempt; the md5 line and `DML` recorded.
Read by `scripts/longdoc/cell_health.py` (exists, run, never edit) through `scripts/lowrate/health.sbatch` (to write,
CPU, `--gres=gpu:0`). A cell failing health is `closed "health"` and relaunched once.
- **Diagnose on the whole set before choosing a fix (owner 12 Nov).** A fix target is a CAUSE shared by many items,
  not one failing item and not one check. Before a fix arm opens: (1) the set is sound: its size is stated against
  the effect it must show, every setting varies, each check both passes and fails, a fresh set is held back; (2) the
  failing items are grouped by shared condition across checks, and causes are ranked by items repaired, each lead
  confirmed on the fresh set; (3) the fix is judged on the large set, paired, with the compared count stated: nothing
  else worse, no item lost. A check that fails on (almost) every item, or on the accepted references, is a fault of
  the check: source its limit before any fix.
- **Promising, then ONE repeat (owner 12 Nov).** An arm whose paired gain clears the usual bar (sign test p < 0.05,
  positive in every seed, no guard subset losing beyond its floor) but not the noise floor is PROMISING, never closed
  as a fail. It gets exactly one repeat on NEW items (another split / episode set / query set, never more seeds of the
  same items), with its own baseline re-run on those items, size fixed before launch, judged once at the usual bar. It
  passes if the repeat clears that bar; otherwise it is closed with both reads. Never extend a read until it passes,
  never a second repeat. Here the repeat set, if one is ever earned, is `eval_data/longdoc_mixed_1500_{m10,m40}` (each
  page text or image, same PDFs) — ONE owner question first, outside the budget.
- **Owner checkpoint:** none before the cells inside the 25 GPU-h the owner released (QUESTION.md:42-43) — the owner
  already chose the question, the arms and the budget. One before **any spend past 25 GPU-h** (the bar itself is
  unchanged). **Which cell crosses it, recomputed 2026-12-15 from the measured trials:** no longer the rate-2 40-page
  cell at seed 43. F, S, A and all four B cells now cost **22.6 GPU-h** measured (arm R closed unused saved 1.2; rate 4
  came in at 1.0× and rate 2 at 1.2× instead of 1.15× / 1.4×), so the whole rate question fits inside the released 25
  with 2.4 h to spare and no checkpoint is due for it. The first cells past 25 GPU-h are therefore arms **E, T and C**
  (≈ 20 h together, added by the owner's "prepare all" the same day); the wake asks ONE question before the first of
  them, recommending the cheapest informative single cell sized under `CAMP_AUTO_ACCEPT_GPU_H` (5) so the standing rule
  can take it at once. No training is in scope, so there is no step that cannot be undone.
- **While waiting:** everything that does not depend on the answer keeps running — the remaining cells inside the 25,
  the CPU known-positive controls, `scripts/paired_judge.py` / `length_effect.py` reads of finished files, the health
  cells, `docs/lowrate_inference.md` and STATE.md. NEXT is `waiting-owner` only when nothing else in this law is left.
- **Gate check:** G1 at n 1,407 (long sets): measured paired CI half-width **±2.0 to ±2.1 pt**
  (`campaign_longread/STATE.md:13`: +4.0 [+1.9, +6.0] at p40, −0.2 [−2.3, +1.9] at p10); at n 1,500 (house documents)
  **±2.0 pt** (`docs/longread.md:66`: −2.0 [−3.9, −0.1]). The +3-pt bar sits just outside both, so a miss by less than
  1 pt is PROMISING, never a fail. **Re-read spread of the same model at the same rate** (the noise of pairing against a
  recorded twin): 0.0 pt on 40 pages and house documents (1,407 / 1,407 and 1,500 / 1,500 identical answers) and
  **+0.9 pt [−0.3, +2.2]** on 10 pages (1,060 / 1,407 identical), `campaign_longread/STATE.md:19` — so any 10-page Δ
  under 1 pt is inside the read-to-read noise and is reported as such. G2 at n 1,407: a difference of differences
  measured **±2.5 pt** half-wide (`campaign_longread/CAMPAIGN.md:47`, longdoc arm U +2.8 [+0.4, +5.3] / +3.3 [+0.8,
  +6.0]) — reported with its CI, no bar under 3 pt. Every set is ≥ 1,407 items, far past the 300 floor and the
  six-pair floor of a sign test. **Known-positive the gates must recover first (CPU, 0 GPU-h, recorded files):** the
  uncompressed decoder beats the rate-8 control by ≥ +10 pt on every set on the same questions (+16.7 at 10 pages,
  +24.0 at 40, +17.4 on house documents, `docs/longread.md:26-29`); if it does not, the pairing registers nothing and
  no gate here decides anything.
- **On acceptance:** nothing is switched on by the wake; this campaign only measures. Default-on is refused because
  two of the five parts are missing: (1) frozen for the wake — **yes** (`scripts/judge_*.py`, `scripts/paired_judge.py`,
  `scripts/eval_mm_docqa.py`, `eval_mm_4b.sh`, `scripts/longdoc/**`, `pisco/**` are "never" below and
  `CAMP_PATCH_LINES` confines patches to `scripts/lowrate/**`); (2) controls pass — **yes** (the uncompressed ≥ +10 pt
  recovery, length_effect's arm-U recovery and self-pair 0, the slots-ratio health); (3) a second program on planted
  cases — exists for the JUDGE (`scripts/rebuild/l_labels.sbatch`, 50 right / 50 swapped wrong, job 194777),
  **missing** for this readout; (4) paired on data nobody tuned on — the long-document sets were built by campaign
  longdoc from LongDocURL and no PISCO training used them, but they have been scored before, and house documents have
  been tuned against; (5) automatic revert on a worse yardstick — **missing** (there is nothing to revert). So:
  **opt-in** — the three readings reach the owner as ONE question ("is a chain TRAINED at rate 4 or 2 worth ≈ 60
  GPU-h?") with the tables beside them, and the pisco chats as a hand-off. Never switched off in silence.

**Not run, with the reason (fourth question review's advice):** a read at the trained rate 8 with twice the pixel
budget would not add page content: the eval pages are stored at 1,003,520 px, so a larger budget only upscales them.

**Matched slot budgets (third question review; no GPU, from files the arms write):** 10 pages at rate 2 vs 40 pages at
rate 8 (both ≈ 4,900 slots) and 10 pages at rate 4 vs 20 pages at rate 8 (both ≈ 2,460) are reported side by side, so
more slots per page is told apart from more slots in the prompt before any length reading is written.

**Fixed reading of arms E, M and T (owner 2026-12-14, before any cell):** E — the raw shrunk pages are read by the
plain base decoder, the compressed pages by the finetuned one, so E is first calibrated on its rate-8 row: if the raw
page at the rate-8 budget (125,952 px) already beats today's compressed read at rate 8, E says nothing about the rate
and vetoes nothing (reported only). Otherwise: if compressed at rate 4 (or 2) does not beat the raw page shrunk to the
same tokens per page on 10 AND 40 pages, a model trained at that rate is not worth proposing whatever arm A / B gains.
M — recall flat across rates = the extra slots hold nothing new (more slots is not the lever, trained or not);
recall up but answers flat = the slots hold more and the decoder trained at rate 8 cannot read them (a TRAINED
low-rate chain is then the open question, not closed). T — if top-4 (or top-8) slots beat all-pages slots by ≥ +3 pt with the CI above
0 at both seeds on 40 pages, retrieval-then-compressed-read is reported as the faster and better route for long
documents (≈ 10× fewer slots for the decoder); the owner decides whether it becomes the long-document setting.
Retrieval misses (recall@K) are reported beside it: they bound what T can reach.

**Arm M ANSWERED 2026-12-16 (job 199782, COMPLETED 0:0 first attempt, 4:16:38 = 4.28 GPU-h against the 4.6
projected; verdict `best`).** The branch that fired is **recall UP**, not recall flat: page word recall over
the same 360 gold pages reads **.697 at rate 8 → .739 at rate 4 (+4.1 pt [+1.8, +6.3], 205 up / 103 down,
sign p 6.4e−09) → .734 at rate 2 (+3.7 pt [+1.5, +5.9])**, paired per page by `scripts/longdoc/recall_pair.py`
(ea4a6bcd), n 360. Its known positive passed EXACTLY: the rate-8 pass reproduced the recorded
`expQ/rebuild/recall/p_docqa.json` on 360 / 360 pages (+0.000 [+0.000, +0.000] in every source, 39,140 slots
to the unit). Slot health ×1.9927 and ×3.9834 (bars 2.00 ± .02, 3.99 ± .02). **A third fact the two branches
did not name:** rate 2 − rate 4 = **−0.4 pt [−2.5, +1.6]** (128 up / 166 down), inside the 1.2-pt noise band —
the page content SATURATES at 4 tokens per slot, so a chain trained at a low rate should use 4 and not 2.
Scope, as the fifth question review required: measured on the STAGE-2 model and on single 4-page-corpus gold
pages, never on the finetunes and never on 40-page documents.

## Budget and caps
- cells for the whole campaign: **≤ 36** · GPU-hours: **52** (owner's go 2026-12-14 for 25, raised the same day by "prepare all" with arms E, T, C: E ≈ 6, T ≈ 6 incl. ranking, C ≈ 8). **Rewritten 2026-12-15 from the measured
  trials, as this line required.** Rate-8 full-set walls (jobs 194990 / 193607 / 193608: house documents 28:37 = 0.48 h,
  10 pages 1:10:33 = 1.18 h, 40 pages 3:13:09 = 3.22 h) × the rate factors the trials MEASURED on 40 pages, warm rows
  only (job 198725, steady-state wall per question 7.5 s at rate 8, 7.5 s at rate 4, 8.7 s at rate 2): **rate 4 = 1.0×,
  rate 2 = 1.2×** (the law's estimates were 1.15× and 1.4×, so both arms are cheaper than planned). Arm F **0.72 spent**
  (198703 0.21 + 198725 0.32 + 198726 0.19) · arm S **0.30 spent** (198727; the seed-43 cell is not needed) · arm A
  (rate 4, both seeds, 3 sets) 9.8 · arm B (rate 2, both seeds, house + 10 pages) 4.0 · arm B (rate 2, 40 pages,
  seed 42) 3.9 · arm B (rate 2, 40 pages, seed 43) 3.9 · arm R **0 — CLOSED UNUSED** (arm S reproduced the recorded
  reference 100/100 on both long sets, job 198727, so no re-read is owed; the law budgeted 1.2) = **22.6** for F, S, A
  and ALL FOUR B cells, plus ≈ 20 for E, T, C. Over 52 GPU-h or 36 cells: BLOCKED.md with the cheapest sound
  recommendation first.
- Order of spend, cheapest and most informative first: F → S → A seed 42 → A seed 43 → B house+p10 both seeds →
  B p40 seed 42 → (owner) B p40 seed 43. The rate-2 40-page seed-43 cell is the first thing dropped if the measured
  costs overrun; nothing else is dropped silently.
  **The "(owner)" marker on the last cell is STALE and is not a checkpoint (clarified 2026-12-16, no rule relaxed).**
  It was written when that cell was projected to cross the 25 GPU-h the owner released. The "Which cell crosses it"
  line above, recomputed 2026-12-15 from the measured trials, says in its own words "no longer the rate-2 40-page
  cell at seed 43" and puts F + S + A + ALL FOUR B cells at 22.6 GPU-h, inside the 25, with the first cells past
  the line being arms E, T and C. No PLANNED cost overran, so both 40-page rate-2 cells were launched on 2026-12-16
  as jobs 199742 (seed 42) and 199743 (seed 43) under that by-name authorisation. The owner checkpoint that IS due
  stays exactly where that line puts it: before the first cell of arms E, T or C.
- **The gpu-be preemption tax, measured 2026-12-16 — the 22.6 GPU-h projection is already overspent in wall time.**
  `eval_mm_4b.sh`'s done markers are per SET, not per question, so a preempted 40-page set restarts from zero and
  its attempt is paid again. Measured from `sacct --duplicates` over every attempt of every cell of this campaign:
  **15.5 GPU-h on finished cells** (F 0.72, S 0.67, B seed 42 3.50, B seed 43 1.99, A seed 43 8.56, rank trial 0.04,
  health ≈ 0) plus **9.95 already burned by the still-running 199323** (five attempts, four of them preempted
  mid-set) = **25.4 GPU-h consumed**, against a 22.6 projection for the same work. Nothing here breaches a rule:
  the 52 GPU-h ceiling is the binding cap and all four B cells were authorised by name. What it changes is the
  arithmetic for arms E, T and C (≈ 20 h): with 199742 / 199743 still to run, the campaign is on course for
  ≈ 38-42 GPU-h before any of them starts, so E + T + C no longer fit under 52. **The ONE owner question this law
  already schedules before the first E / T / C cell must therefore carry this number and a cheaper subset**, not
  the original ≈ 20 h plan. No cap is raised here and no rule is relaxed.
- **Arm M re-priced from a measured wall, 2026-12-16 (no cap raised, no rule relaxed).** `BLOCKED.md` offered arm M
  at ≈ 2.5 GPU-h; the measured basis is **5,098 s for ONE 360-page transcription pass of `expQ/rebuild/P/model` on
  `mm_docqa_1500_1m` at 120 per source** (job 198524's log, same model, same set, post-merge code), so the three
  passes (rates 8 / 4 / 2) of the single arm-M cell cost **≈ 4.6 GPU-h**, not 2.5. Still inside
  `CAMP_AUTO_ACCEPT_GPU_H=5` and inside the ≈ 16.3 GPU-h left of the 52 ceiling, so the owner's standing
  auto-accept of that recommendation holds; job 199782 was launched under it. **Any future option table in
  `BLOCKED.md` prices each option from a measured wall of the same shape × the number of passes, and prints that
  basis in the option row.** After arm M the campaign has ≈ 11.7 GPU-h left and arms E / T / C (≈ 20 h) still do
  not fit.
- at most CAMP_MAX_SUBMIT_PER_WAKE new submissions per wake (campaign.conf; raise it — 2-minute cells do not need a 1-per-wake cap)
- At most 3 of this campaign's GPU cells queued or running at once (owner 2026-12-14) — three sibling campaigns share `gpu-be`.
- every launch: `--time` = measured cell wall × 3 (from the first cell of that arm; never hours for a minutes-long
  cell: an oversized request loses backfill priority); `--mem` from the profile rung's MaxRSS × 1.5
- no launch below CAMP_DISK_FLOOR_GB free; nothing new after CAMP_UNTIL
- **Set by the owner in campaign.conf before arming (the wake may not edit it, hard rule 3):** `CAMP_PATCH_LINES=40`
  (at 0 the wake cannot write the two `scripts/lowrate/` files this law needs, and the campaign cannot run),
  `CAMP_COMMIT_PATHS='scripts/lowrate docs/lowrate_inference.md'`, `CAMP_MAX_SUBMIT_PER_WAKE=3`,
  `CAMP_MAX_CELLS=36`, `CAMP_RELATED='longread firstshot qmem'`, and `CAMP_PACE=0` (absent here; its absence held
  campaign firstshot 33 h, `campaign_firstshot/campaign.conf:76`). `CAMP_AUTO_ACCEPT_GPU_H=5`, `CAMP_NOISE_PT=1.2`,
  `CAMP_GPU_TYPE='a100'`, `CAMP_PARTITIONS='gpu gpu-be'` are right as they are. `CAMP_MAX_TRAIN` is irrelevant: this
  campaign trains nothing.
- **Live sibling `longread`** (`campaign_longread/CAMPAIGN.md` + `campaign.conf`): long-input finetune, closing (cell
  31 of 31, job 198495 on homer-010). Same engine tree `/beegfs/scratch/user/hdejean/pisco` on branch `arc`, no
  worktree; `CAMP_GPU_TYPE=a100`, partitions `gpu gpu-be`, `CAMP_MAX_TRAIN=2`, `CAMP_MAX_SUBMIT_PER_WAKE=3`,
  `CAMP_MAX_CELLS=31`, same Claude login and binary `/home/hdejean/.local/bin/claude`, wakes from the same shared
  account quota (no daily cap, heartbeat 24 h, tick 30 min). It writes `scripts/longread/**`, `expQ/longread/**`,
  `data/longread_*`, `docs/longread.md`, `campaign_longread/**`. **This campaign keeps off all of those**, never
  touches its jobs; it only READS `expQ/longread/ctl_P_s4{2,3}*/eval/*_mnt512_*.json` and
  `expQ/base_qwen35_4b/eval/*_mnt512_*.json`, and never launches a twin of a cell it owns.
- **Live sibling `firstshot`** (`campaign_firstshot/CAMPAIGN.md` + `campaign.conf`): the new stage 2 on new image
  sources, window to 2027-01-15, 140 GPU-h, trainings on `-p gpu` (1 A100 each, ≤ 2 in flight) and evals/recall on
  `gpu-be`; same tree, branch, GPU type, partitions, login, binary and wake quota; `CAMP_MAX_CELLS=35`,
  `CAMP_MAX_SUBMIT_PER_WAKE=3`, `CAMP_PATCH_LINES=40`. It writes `scripts/firstshot/**`, `expQ/firstshot/**`,
  `docs/firstshot_results.md`, `campaign_firstshot/**` and reads `data/firstshot_*`, `eval_data/heldout_*`.
  **This campaign keeps off all of those** and off its jobs.
- **Live sibling `qmem`** (`campaign_qmem/CAMPAIGN.md` + `campaign.conf`): the QUESTION as slots, arm Q2 at question
  rate 2 training now (`ft_qc.sbatch`, `-p gpu`), window to 2027-03-10; same tree, branch, GPU type, partitions,
  caps (`CAMP_MAX_CELLS=30`, submit 3), login, binary and wake quota. It writes `scripts/qmem/**`, `expQ/qmem/**`,
  `data/qmem_*`, `eval_data/qmem_*`, `docs/question_compression.md`, `campaign_qmem/**`. **This campaign keeps off all
  of those.** Note its arm Q2 changes the rate of the QUESTION's slots; this campaign changes the rate of the
  DOCUMENTS' slots at inference — different knobs, no shared cell, no shared file.
- Campaign `instr` is closing (a fixed instruction does not help, 2026-12-14, `campaign_longread/STATE.md:58`);
  `rebuild`, `slotcheck`, `freeze`, `qafreeze`, `probes`, `spread`, `longchunk`, `longdoc`, `qcomp` are stood down or
  closed. Read their files and RUN their frozen launchers; write nothing in their dirs (`campaign_instr/**`,
  `scripts/instr/**`, `expQ/instr/**` included).
- This campaign uses `-p gpu-be` only (1 A100 per cell, inference); it never submits to `-p gpu`, so the owner's
  8-GPU `gpu` cap stays with the siblings' trainings.

## Deliverable — how results reach the owner
`docs/lowrate_inference.md` (to write), rewritten (never appended) whenever a gate decides. Two tables, every column
naming its metric and direction: (1) **the rate reads** — rate (tokens per slot) | slots per page | slots per question
| model (seed) | set | pages | n pairs | judge accuracy ↑ | rate-8 judge accuracy ↑ (file, code md5) | Δ (95% CI,
McNemar, sign p) | uncompressed decoder ↑ on the same questions | answers at the cap ↓ | `mems_used` ratio (health) |
wall per question | verdict; (2) **the length pattern** — rate | Δ at 4 pages | Δ at 10 | Δ at 40 | Δ_len_rate (95% CI,
n 1,407) | reading. Under each table one line on what it means, and a closing line naming the owner's three readings
and which one the numbers support. Every decided gate also gets one `expmon note` with its headline number. The
default page is `expmon display --exp lowrate` (Settled / Open, the family's results table with live state, every clip
and image under the runs' result dirs); nothing beyond the above is required.

## Pre-authorised actions (the agent may do these without asking) and their loop guards
| situation | action | guard |
|---|---|---|
| a cell FAILED / NODE_FAIL / TIMEOUT for a transient cause (node failure, a wall-time misestimate) | relaunch the same cell, `--time` re-derived from measured cells | max 2 relaunches per cell, then BLOCKED.md |
| `expmon check` prints `node <n>: N fast deaths` (a poisoned node killing cells at model load) | relaunch the dead cells with `--exclude=<n>` before the launcher | 1 exclude-relaunch per cell |
| a cell's output is empty or unparsable while the job COMPLETED | verdict `closed "<why>"`, relaunch once with `--time` × 2 | never a third time |
| a cell fails with `prompt of N tokens exceeds --decoder_max_length` | relaunch once with `DML` = ceil(N × 1.2), record both numbers in STATE.md | 1 per cell, then BLOCKED.md |
| a grid cell of a listed arm is missing | `expmon launch --exp lowrate …` (or `sweep --dry-run`, then for real) | within CAMP_MAX_SUBMIT_PER_WAKE |
| a reference file this campaign READS is queued or running under a live sibling | do NOT launch a twin: `wake-when job:<its id>` and reuse the file | never touch that job |
| the campaign needs `eval_rate.sbatch` or `health.sbatch` | write it under `scripts/lowrate/` (freely patchable), smoke it with `LIMIT=20`, then the full cell | never a shared file; within CAMP_PATCH_LINES |
| a cell PENDING > 2 h for Resources with `--mem` above the profile rung's MaxRSS × 1.5 while cheaper twins run | `scontrol update JobId=… MinMemoryNode=…` (downward only) | never touch a job the campaign does not own |
| a cell PENDING > 6 h for Resources with an oversized `--time` | `scontrol update JobId=… TimeLimit=…` (downward only) | never touch a job the campaign does not own |
| the expmon daemon is gone | `expmon daemon` | — |
| a straggler FAILED in seconds with a benign signature (known_issues.md) | ignore, note once | — |
| a reproduced crash whose fix is ≤ CAMP_PATCH_LINES lines inside a "## Patchable" path | apply it, smoke on the cheapest cell, record `<file> — <traceback line>` in STATE.md; the tick commits it (its path must be in CAMP_COMMIT_PATHS) | 1 patch per symptom, then BLOCKED.md |
Anything else: BLOCKED.md and stop.

## Patchable
CAMP_PATCH_LINES in campaign.conf is what is enforced and it wins over this section (at 0 nothing here is writable).
- **freely patchable:** `scripts/lowrate/**` (the two files this campaign writes), `expQ/lowrate/**` (including the
  model symlinks), `campaign_lowrate/**` (never campaign.conf), `docs/lowrate_inference.md`.
- **patchable IF a named invariant passes** (its output pasted in STATE.md that wake): `scripts/lowrate/eval_rate.sbatch`
  — header, paths, env plumbing, logging. Invariant: `bash -n` passes AND a `LIMIT=20` smoke on house documents at
  rate 8 reproduces the recorded control answers on those rows and prints the md5 line. A launcher a running or
  finished cell used is frozen for THAT cell. Deleting or weakening a health bar, the slots-ratio check or the
  `--decoder_max_length` error to make a cell pass is the failure mode this names out loud: it is never a fix.
- **never:** `pisco/**`, `test_*.py`, `eval_mm_4b.sh`, `ft_mm_4b.sh`, `pt_mm_4b.sh`, `scripts/eval_mm_docqa.py`,
  `scripts/judge_*.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`, `scripts/longdoc/**`,
  `scripts/rebuild/**`, `scripts/longread/**`, `scripts/qmem/**`, `scripts/firstshot/**`, `scripts/instr/**` (RUN them,
  never edit), existing `eval_data/**`, `data/**`, recorded models and results (`expQ/**` other than `expQ/lowrate/**`),
  sibling campaign dirs, and `EXPERIMENTS.md` except through `expmon note`. A needed change in a "never" path is a
  hand-off to the pisco chats (`expmon handoff add --to pisco`), never an edit here (owner rule, `CLAUDE.md`: no edit
  to training or eval files while a campaign has cells running).
The WRITE BOUNDARY is not prose: `CAMP_WRITE_ROOTS` in campaign.conf (default: this repo) is enforced by the wake hook,
which also refuses `~/.claude`, campaign.conf, the tick's state dir and sibling campaign dirs whatever this section says.

## The wake owns the science
The arms table is a starting hypothesis, not a work order: read the evidence, launch the cells (the owner does not),
propose arms the table lacks (one knob off the control, gate written BEFORE the cell), close decided arms, and amend
this law when the evidence refutes it — a wrong prediction is kept and marked, never quietly deleted. A campaign seeded
deliberately unfinished names the properties the wake may not weaken while fixing (GUIDE.md).
**Prediction, written before any cell, kept and marked if wrong:** rate 4 gains on 40 pages and little or nothing on
4-page house documents, so Δ_len_rate is positive; rate 2 is flat or worse than rate 4 everywhere (the trained rate-2
chain bought nothing at 4× the slots, EXPERIMENTS.md:190, 194) and may not fit the position range at 40 pages.
**Marked WRONG on BOTH halves of its first clause, 2026-12-16** (kept, not deleted).
(a) It said rate 4 would gain little or nothing on 4-page house documents. It gains clearly: +3.7 pt seed 42 /
+3.6 pt seed 43, n 1,500, CI above 0 at both seeds (jobs 199323 / 199324); it gains on 10 pages too (+3.4 /
+2.2 pt, n 1,407).
(b) It said rate 4 would gain on 40 pages, so that Δ_len_rate would be POSITIVE. The first 40-page row measured
says the opposite: seed 43 (job 199324, COMPLETED 0:0) reads .3973 against the trained rate's .4442 =
**−4.7 pt [−6.8, −2.6]**, McNemar 79 / 145, p < .001, n 1,407 — a LOSS, not a gain — and the ONE within-set
length test the law defines (10 vs 40 pages, the same 1,407 questions, `length_effect.py --strip_bucket`) gives
**Δ_len_rate = −6.9 pt [−9.6, −4.2]**, sign p 4.7e−07, n 1,407. Its two known-positive controls passed the same
wake: campaign longdoc's arm-U dilution recovers at +3.34 pt (recorded +3.34, bar ±0.1) and a file paired with
itself gives exactly +0.0000. **Confirmed at the SECOND seed 2026-12-16** (job 199323, COMPLETED 0:0 at 08:09
on its sixth attempt): seed 42 reads .3696 against the trained rate's .4193 = **−5.0 pt [−7.1, −2.9]**,
McNemar 81 / 151, p < .001, n 1,407, and **Δ_len_rate = −8.4 pt [−11.1, −5.7]**, sign p 3.1e−09, with the same
two controls passing at that seed (arm-U +0.0284 against the recorded +0.02843; self-pair +0.0000). So the
prediction's second half is wrong at BOTH seeds, by the same sign and a similar size: the extra slots help at
4 and 10 pages and hurt at 40. Gate G1 at 40 pages and gate G2 are closed on rate 4; only rate 2 at 40 pages
(jobs 199776 / 199777) is still open.
**Correction kept from the verifier pass:** the wording "the gain shrinks with length" was withdrawn as a reading
ACROSS question sets (house documents are a DIFFERENT set from the 10-page set, CIs [+1.7,+5.5] vs [+1.5,+5.5] at
seed 42). What is written above replaces it with the within-set test the law allows, on the same 1,407 questions.
**Second clause, "rate 2 is flat or worse than rate 4 everywhere": HALF WRONG, 2026-12-16.** It holds on long
documents at both seeds — paired on the SAME model and set, rate 2 − rate 4 = **−4.1 pt [−6.0, −2.1]** p < .001
(seed 42, n 1,407) and **−2.1 pt [−3.9, −0.4]** p = .029 (seed 43, n 1,407) on 10 pages. It fails on house
documents, where the two seeds disagree in sign: −0.3 pt [−1.9, +1.4] p = .76 at seed 42 but **+2.1 pt
[+0.4, +3.8]** p = .016 at seed 43 (jobs 199325 / 199323 and 199563 / 199324, n 1,500 each) — so "everywhere" is
not supported, and the honest reading is "worse than rate 4 on long documents at both seeds, no consistent
difference on short ones". The position range did fit at every rate and length.
**What these numbers do and do NOT say about a dead end of hard rule 7 (corrected 2026-12-16; the dead end stays
closed and no cell is added for it):** campaign spread's hard rule 7 lists "a rate changed at inference only" among
its closed items, but the job quoted for it here until today, 172296 (.466 vs .488 judge, 500 questions), is the
chain TRAINED at rate 2 (EXPERIMENTS.md:190, 194), not a rate changed at inference. The only inference-time rate
change on record went the COARSER way — rate 16 read on a rate-8 model, −.070 judge, and the slot-dropping curve
(EXPERIMENTS.md:478-479) — i.e. FEWER slots, the opposite manoeuvre. So the finer direction at inference was never
measured on house documents, and this campaign's +3.3 to +3.7 pt there fills a gap in the record rather than
contradicting a measured loss. It is reported in the deliverable and handed to the pisco chats; the house set stays
the short-document guard and no house-document arm is opened.

## Hard rules
1. Submissions only via `expmon launch --exp lowrate` / `expmon sweep --exp lowrate`; never raw sbatch (enforced).
2. Cancel only campaign-owned jobs, only via `expmon kill`. Never `rm` an output dir — rename it `VOID_<name>` (enforced).
3. Never edit campaign.conf, crontab, hooks, `~/.claude`, the tick or the watchdog; never relax a rule here.
   Code edits only as "## Patchable" allows. A `REQUEST` file in this dir is the owner speaking (`expmon campaign
   resolve`): execute it before anything else, then delete it; nothing else may create one. Rules 1–3 are enforced by
   the wake hook: a refusal is a signal to write BLOCKED.md, never to find another spelling. The tick commits for you.
4. Hypothesis ≠ conclusion: write "on track to", "consistent with"; a conclusion needs its gate AND the repeat.
5. Report n (cells, pairs, queries) with every number; a count without its denominator is not a result.
6. End every wake with one line in NEXT (`done` | `wake-when job:<ids> [max <N>m]` | `wake-in <min>` | `waiting-owner`), or nothing while work is left;
   with minutes-long cells running, `wake-when job:<their ids> max 60m` wakes you as they end, not on a guess.
7. **Dead ends — do not retry (each with its source).**
   - **A rate changed at inference only, on 4-page house documents**, and a chain TRAINED at rate 2: closed
     (`campaign_spread/CAMPAIGN.md:300-301`). **Citation corrected 2026-12-16:** job 172296 (.466 vs .488 judge,
     500 questions, EXPERIMENTS.md:190, 194) backs the TRAINED rate-2 half only; the inference-time half rests on the
     coarser-direction reads (rate 16 on a rate-8 model, −.070 judge; the slot-dropping curve, EXPERIMENTS.md:478-479).
     The close itself is unchanged. The owner re-opened the knob for LONG documents only (QUESTION.md:5-7); the house set is here as the
     short-document guard, not to re-litigate that close, and a house-documents result that repeats it is the expected
     outcome, not a finding.
   - Chains TRAINED at rate 16 / 32: closed (documents −6.5 / −7.4 pt and −17.2 / −19.8 pt, EXPERIMENTS.md:508, 519).
     No coarser-rate arm here.
   - Route-then-expand, raw page / raw tile in the decoder prompt, picked-page tricks, route-then-densify at rate 4 —
     as an arm OR as a proposal (owner, 2026-11-18, `docs/review_2026-11-18.md`). Campaign probes' arm G (+6.3 / +4.9
     pt, jobs 188590 / 188591) is quoted as motivation only.
   - Untrained slot dropping / blind halving / the slot-pruning ladder, `--mem_keep_frac` arms: closed (campaign probes
     arm E; `campaign_spread/CAMPAIGN.md:293-295`). Campaign longdoc's attended-eighth read (+2.5 / +3.8 pt,
     `campaign_longdoc/REPORT.md:12`) is quoted, never re-run.
   - `mem_position_stride` and positions past the trained range as a cause: −0.6 / −0.1 pt
     (`campaign_longdoc/RETRO.md:116`, via `campaign_longread/CAMPAIGN.md:73`). The stride stays 8.
   - MMLongBench-Doc as an evaluation set: 282 usable questions < the 300 floor (campaign longdoc, job 194603).
   - Never judge with EM / F1 alone, and no deciding comparison at the 32-token answer cap
     (`docs/longdoc_diagnosis.md:26`).
8. **Inference only.** This campaign trains nothing and builds no dataset. A training idea the numbers suggest is a
   hand-off to the pisco chats and ONE question to the owner, never an arm here.
9. No shared file is edited (the "never" list): they are RUN; cells pair on their md5s. Two cells pair only on the
   same md5s, or after arm S shows the recorded twin reproduces on 100 / 100 rows.
10. Never run python, pixi, a dataset load or a model load on the login node: every script goes through
    `expmon launch` (CPU cells on `gpu-be --gres=gpu:0`). Stdlib `python3` on small JSON (`paired_judge.py`, the arm-S
    answer comparison) is fine.
11. Never touch the live siblings `longread`, `firstshot` and `qmem` (their jobs, dirs, scripts, outputs), and never
    the expmon daemon except through `expmon daemon`.

## Wake checklist (expmon grid tooling)
1. `expmon grid lowrate` — where every cell stands (state, verdict, factors, RESULT).
2. `expmon verdict <jid> closed|best "<why>"` for decided cells/arms.
3. Fill missing cells: `expmon launch --exp lowrate …` (or `expmon sweep --exp lowrate --dry-run …`, then for real).
4. `expmon probe <jid> <metric>=<val>` when a cell's number is not picked up by the results script.
5. Rewrite STATE.md and `docs/lowrate_inference.md`; write NEXT.

## Escalation
BLOCKED.md (what, why, options, recommendation) and stop. The watchdog mails  and writes ALERT for what
the loop cannot fix itself: stale ticks, wakes failing fast (login), no GPU-hour for CAMP_IDLE_H, a rejected
push, unpushed work, low disk, missing cron or daemon.

## Close-out (after CAMP_UNTIL)
`expmon campaign report` (one screen; its Settled / Open block is the successor's brief: `expmon campaign init <label> --from <this dir>`) → `expmon campaign retro` → fill its Lessons → `expmon gripe -c retro "RETRO lowrate: WENT OK: … WENT NOT OK: … NET: …"`
(one line; the cross-cluster feedback digest scores campaigns from it) → the OWNER pastes this dir's SYNC.md (written by retro) into ~/.claude/SYNC.md — never the wake (hard rule 3) → `expmon campaign disarm`.
