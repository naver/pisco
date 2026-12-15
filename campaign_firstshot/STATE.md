# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 — 2026-12-16 06:45 (the declared wait `job:199247,199248` was met: both finetunes ended
COMPLETED 0:0). **Arm A is trained and healthy at both seeds; its six gate-2 answer reads are queued
(2 of the 3 allowed submissions). No gate-2 answer is scored yet, so gate 2 decides nothing today.**
Everything below is re-derivable from `expmon grid firstshot`, the job logs named and the saved files named.

## What this wake did
1. **Answered the verifier (ALERT of 2026-12-15 19:31).** All four claims it marked `provisional` are
   corrected or downgraded below and in `docs/firstshot_results.md` — the pooled new-page-type read, the
   HotpotQA "gate 3's known positive" mislabel, the reach of the no-compression identity probe, and the
   "rows with no deciding set" count. The three `supported` gate-1 claims are kept as they were.
2. **Read arm A's health** (jobs 199247 / 199248): PASS on every bar of the law, numbers below.
3. **Launched gate 2**: jobs **199747** (seed 42) and **199748** (seed 43) — each reads its model on all
   six sets in ONE job, pairing file-for-file with the controls already read.
4. Rewrote the deliverable `docs/firstshot_results.md` whole (arm A health table, the two corrections, the
   status line). No code was written or changed this wake; no file outside `campaign_firstshot/` and
   `docs/firstshot_results.md` was touched.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Both first-shot finetunes are trained and healthy** (jobs 199247 seed 42, 199248 seed 43, both verdict
  `best`). 437 / 437 steps = **28,000 rows = 1 epoch** each, COMPLETED exit 0:0 in 10 h 56 m (homer-008)
  and 10 h 53 m (homer-012), **0 NaN** in 63 logged loss points each, last-10 training loss **.3848** and
  **.3892** against the control finetunes' recorded .392 / .400. The launcher's config check printed
  `3 difference(s), 0 unexpected -> OK` on both, and each saved `config.json` differs from its control's in
  exactly ONE key (`image_processor_source`, the path of its own start model) — the campaign's single
  variable holds. Models: `expQ/firstshot/ft_D_s42/model`, `expQ/firstshot/ft_D_s43/model`.
- **Gate 1's deciding bar is PASSED (job 198524, verdict `best`).** On the pages the document evaluation
  actually uses (`mm_docqa_1500_1m` gold pages, 120 per source, **n 360**), the new stage 2 rebuilds
  **.749** of a page's words against the control's **.697** — **+5.2 pt, 95% CI [+2.8, +7.6]**, 202 pages
  up / 121 down, sign p 7.7e-06. Bar was ≥ +3 pt with the CI above 0. Per source: infographics +7.6
  [+3.5, +12.0], slides +6.8 [+2.9, +10.7], scanned documents +1.1 [−3.2, +6.0] (flat). The share of
  pages whose rebuilt text contains the gold answer goes 198/360 → 208/360. COMPLETED 0:0 1:26:01,
  homer-013, both models in ONE job, stride 8, 360/360 pages.
- **Gate 1's guard is BROKEN (job 198525, verdict `closed`).** On held-out dense PDF pages (**n 100**),
  the new stage 2 rebuilds **.699** against the control's **.777** — **−7.8 pt [−11.9, −3.6]**, 30 up /
  69 down, sign p 1.1e-04. The law's guard breaks at ≤ −2 pt with the CI wholly below 0; both are true.
  COMPLETED 0:0 1:27:27, homer-012, one job, stride 8, 100/100 pages.
- **On the new page types, only app screens moved clearly (job 198526, reported, never gating, n 267).**
  App screens **+19.8 pt** [+10.8, +30.3] p 1.3e-05 (n 60) and, inside the gating set above, infographics
  +7.6 and slides +6.8. Everything else is unresolved or negative: pooled **+3.7 pt [−0.4, +7.7] p .28 —
  not above 0**; scans +6.2 [−0.4, +13.7]; rendered tables +6.0 [−1.7, +13.5]; web pages −0.2 [−9.1, +8.6]
  (n 27); charts **−15.7** [−22.8, −8.7] p 7.8e-03.
- **Corrected (verifier, 2026-12-15): gate 1 is a trade, and the supported half of that trade is narrow.**
  What the gating cells support: the eval gold pages gain 5.2 pt, held-out dense PDF pages lose 7.8 pt.
  What a single reported cell supports: app screens +19.8, charts −15.7. The earlier sentence "pages that
  look like the new sources are rebuilt far more completely" over-read the pooled new-type number and is
  withdrawn — pooled, the new page types are not above 0. Whether the trade is worth taking is a question
  about answers; only gate 2 answers it.
- **The law's gate-1 prediction was wrong and is kept marked** (CAMPAIGN.md:137-138). It said "≥ +5 pt on
  the new page types, ≈ 0 on held-out dense PDF pages, the eval-gold-page bar is the one at risk". The bar
  called at risk passed at +5.2; the new types gave +3.7; dense PDF pages lost 7.8.
- **HotpotQA has its control floor and its ceiling at the owner's regime** (TOPK=10, CML 4096, MNT 512,
  PX 1003520; n 1,500, every row judged, `judge_unparseable` 0, 0 `exceeds`). Control `ft_P_s42` **.6027**
  (job 198529), `ft_P_s43` **.6087** (198530), uncompressed decoder **.8120** (198531, verdict `best`).
  Paired: uncompressed − control s42 = **+20.9 pt [+18.3, +23.7]**, McNemar p 0.000, 396 base-only vs 82
  control-only (`expQ/firstshot/gate1_tools/hotpot_k10_ctl42_vs_base.txt`).
  **Corrected (verifier, 2026-12-15): this is NOT gate 3's known positive.** The law's gate-3 known
  positive is *uncompressed − T-full ≥ +5 pt on MRQA*, and T-full does not exist yet. What +20.9 pt shows
  is that HotpotQA at 10 paragraphs is a set on which a real difference registers — a precondition for
  using it, not a gate recovered. The old TOPK=4 files (.3833 / .4460 / .4513) stay *invalid regime, not
  a finding*.
- **Arm D, the new stage 2, is finished and healthy (job 196755, verdict `best`).** 2,489 / 2,489 steps =
  **159,296 rows = 1 epoch**, COMPLETED 0:0 in 31 h 57 m on homer-013, **0 NaN** in 278 logged loss
  points, last-10 loss **.856** against the control's **.840**. Realised task mix over 143,398 draws:
  text .517 / image-AE .208 / image-continuation .046 / describe .137 / find .092 against the plan
  .50 / .20 / .05 / .15 / .10 — every task inside 1.7 pt of plan (bar 5 pt). Model at
  `expQ/firstshot/D/model`, `config.json` byte-identical to the control's. Derivation:
  `expQ/firstshot/gate1_tools/armD_health.txt`.
- **The no-compression DOCUMENT ceiling stands under today's code; nothing was regenerated** (job 196772,
  closed). 100 document questions re-read in base mode: judge **.7900** = the recorded file's own
  first-100 .7900, 100/100 query ids aligned, **100/100 judge verdicts identical**, 95/100 answer strings
  identical (greedy jitter, no verdict changed). **Downgraded (verifier, 2026-12-15):** that probe covers
  **100 of 1,500 document rows**, and the photos and text no-compression files were never re-read. So
  documents **.824** is used as measured; `provisional:` photos **.7073** and text **.8067** (job 195855)
  are carried over untested.
- **The two sets nobody had scored have a floor and a ceiling** (jobs 196756 / 196757 / 196773, all
  COMPLETED 0:0, every row judged, `judge_unparseable` 0). Held-out documents (365 Q): controls **.6301**
  (s42) / **.6055** (s43), uncompressed **.7918**. Held-out charts (500 Q): controls **.3340** / **.3460**,
  uncompressed **.5420**.
- **Charts are the weakest set scored here, and the new data gives charts little weight.** .334 / .346 is
  the lowest score of any set this campaign has scored, and its distance to the uncompressed ceiling,
  **20.8 pt**, is the largest (held-out documents sit 16.2 pt below theirs). *This is an across-set
  comparison of recorded numbers on different questions, not a paired test.* Charts with captions are
  **9,674 / 159,353 = 6.1 %** of the new stage 2; every chart-like page type together (charts + rendered
  tables 3,500 + diagrams 2,246 + infographics 2,118) is **17,538 = 11.0 %**.
  **Corrected (verifier, 2026-12-15):** the 31.0 % figure (24,700 new page types + 9,674 charts + 5,000
  frames + 10,000 short texts = 49,374 rows from sources the control never saw) was wrongly called "the
  rows with no deciding set". **12,118 of them do have one** — the 10,000 DocVQA scans and the 2,118
  infographics are the very sources of the gate-1 bar set and of the document question set. The rows with
  no deciding set are the other ≈ 37,000 (charts, app screens, rendered tables, diagrams, web pages,
  navigation frames, short texts). Gate 1 adds that chart *recall* fell 15.7 pt, so no chart gain should
  be expected from this round.
- **Against the owner's "good enough" bar (within 2 pt of the uncompressed decoder):** today's control is
  17.4 pt short on house documents, 16.2 / 18.6 on held-out documents, 20.9 / 20.3 on HotpotQA, 20.8 /
  19.6 on charts, 8.9 on text — and **2.1 / 2.8 pt on photos**, the only set near the bar (the photos and
  text gaps use the provisional ceilings above). The +3-pt gate this campaign is chasing would close about
  one sixth of the document gap.

**Open, and running**
- **Gate 2 — the six answer reads of arm A.** Job **199747** (seed 42, model `expQ/firstshot/ft_D_s42`)
  and **199748** (seed 43), both PENDING on `gpu-be` for Priority at 06:45, `--time 6:45:00` = measured
  wall 2 h 13 m × 3. Each reads, in ONE job and in this order: house documents (1,500 Q), photos (1,500),
  held-out documents (365), held-out charts (500), then text at CML 4096 (1,500), then HotpotQA at
  **TOPK=10** (1,500). Same wrapper, env (`MNT=512 PX=1003520`), export order, node pool and the same
  eight code checksums as the control reads 196714 / 196756 / 198529 (and 196715 / 196757 / 198530), so
  every set pairs file-for-file.
- **The gate-2 prediction stays on record, unread** (CAMPAIGN.md:138, `docs/firstshot_results.md`): house
  documents gain; **held-out documents, which are dense PDF pages, gain less or lose**, because that is
  where gate 1's guard broke; charts do not gain. The deciding read is house documents at BOTH seeds —
  ≥ +3 pt with the CI above 0, i.e. **.680** (control .6500) and **.676** (control .6460).

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 199747 | **gate 2 — arm A seed 42, six sets** | PENDING gpu-be | vs control `ft_P_s42`; documents bar .680 |
| 199748 | **gate 2 — arm A seed 43, six sets** | PENDING gpu-be | vs control `ft_P_s43`; documents bar .676 |
| 199247 | A — first-shot finetune, seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3848 vs .392 |
| 199248 | A — first-shot finetune, seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3892 vs .400 |
| 198524 | gate 1, bar set, n 360 | COMPLETED 0:0 `best` | **+5.2 pt [+2.8, +7.6]** — PASS |
| 198525 | gate 1, guard, n 100 | COMPLETED 0:0 `closed` | **−7.8 pt [−11.9, −3.6]** — guard BROKEN |
| 198526 | gate 1, new page types, n 267 | COMPLETED 0:0 `closed` | pooled +3.7 pt [−0.4, +7.7], not above 0; app screens +19.8, charts −15.7 |
| 198529 | ctl `ft_P_s42` HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6027**, n 1,500, 0 unparseable |
| 198530 | ctl `ft_P_s43` HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6087** |
| 198531 | uncompressed decoder HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120**; +20.9 pt over the control |
| 196755 | **D — the new stage 2** | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | document ceiling stands |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts (+ the invalid TOPK=4 HotpotQA files) | closed | held-out numbers valid |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 19 of CAMP_MAX_CELLS 35.** (The brief's "59 runs under `--exp firstshot`"
counts the pisco chat's 42 adopted data-build cells, all closed "not a campaign cell".)

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583). None running.
- Live sibling jobs, never touched: `qmem` 199517 (homer-019), `lowrate` 199323 / 199742 / 199743,
  another chat's 198427, daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none; it is gate 1's and arm A's start model |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none; the law sets no stop on a broken gate-1 guard and the owner pre-decided arm A, so arm A ran. Both numbers go to the owner in `docs/firstshot_results.md` |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none on the training side |
| gate 2 — the decision for part 1 | **reads queued** (199747 / 199748) | when both end: health (all rows judged, `judge_unparseable` 0, 0 `exceeds` in the LOG, ≤ 5 % of answers at the 512 cap), then `scripts/paired_judge.py` per set against the matching control file; read the bar on house documents at BOTH seeds; report held-out documents, held-out charts, HotpotQA and the two promised extra cuts (MP-DocVQA questions set aside; the control's realised task counts) |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); `provisional:` photos .7073 / text .8067 | nothing blocking; a re-read would cost ≈ 1 GPU-h and is not needed for gate 2's bar |
| T-full / T-frozen | behind the owner checkpoint, after gate 2 | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write; the checkpoint needs gate 1's table (ready), gate 2's table (after 199747 / 199748) and the T smoke numbers |

## Health evidence this wake (numbers, not adjectives)
- **Arm A finetunes:** exit 0:0, 437/437 steps at both seeds, 0 NaN in 63 logged loss points each,
  last-10 loss .3848 / .3892 beside the control's .392 / .400, config check `3 difference(s), 0
  unexpected -> OK`, models written whole (`decoder_state.pt` 1.58 GB + `connector.pt` + `compressor/`).
  `config.json` diff against `expQ/rebuild/ft_P_s42/model` and `ft_P_s43/model`: **one line**,
  `image_processor_source`.
- **Code md5s of the two gate-2 reads, identical to every control read:** `eval_mm_4b.sh` b46cb720,
  `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py`
  b1b5135d, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/eval_seq.sbatch`
  a0a2a212, `scripts/longdoc/eval_mnt.sbatch` 900ddc3e. Git `f15c672`; **no code changed this wake**, so
  neither read needed `--after-commit`.
- **Submissions this wake: 2 of CAMP_MAX_SUBMIT_PER_WAKE 3.** Trainings in flight 0 of CAMP_MAX_TRAIN 2.
  No kill, no patch, no guard refusal. Disk 5.0 T free (floor 200 G). 20 GPUs free at launch.
- **Spend, measured:** arm D 32.0 GPU-h + gate-0 smoke 0.4 + control / ceiling reads 6.2 + gate-1 recall
  4.6 + arm A finetunes **21.8** (10:55:48 + 10:52:31) = **65.0 of round 1's 85**. The two gate-2 reads
  add ≈ 4.4 at their measured 2 h 13 m each, so round 1 projects to **≈ 69 of 85**. Inside budget.
  Arm T's 55 is outside round 1 and behind the owner checkpoint.
- **Deliverable:** `docs/firstshot_results.md` rewritten whole — arm A's health table, the gate-2 reading
  plan, and the two corrections the verifier asked for (the 31 % line, the no-compression probe's reach).

## Why one line of the brief's efficiency section was not acted on here
The brief measures that the shared login's usage limit held this loop **12.0 h of the last 23 (51 %)** and
suggests moving the loop or its co-tenant chats to a login with room (`cc-team usage`, `cc-team <slot>
<folder>`). **The wake may not do it:** hard rule 3 forbids it touching `~/.claude` or any login
configuration. It is already filed as hand-off **fec1e9** to the pisco chats, with the measurement and the
two commands, and is still open. It delays this campaign but does not block it.

## Blockers / needs the owner
- **None.** BLOCKED.md, REQUEST and GATE are absent. The next owner checkpoint is the law's own:
  **before arm T**, with gate 1's table (ready), gate 2's table (after 199747 / 199748) and the T
  launchers' smoke numbers. The ALERT of 2026-12-15 19:31 is answered by this file and deleted.
- **Gripes this wake:** no new defect met. The open ones stand: `2608fddf` (`expmon campaign point`
  mangles a point id), `ce8db7f9` (no way to list a campaign's points), `be8057a1` (`expmon display`
  prints "0 table rows … from 0 runs" over a full HTML file), and the `expmon loops` hang.
