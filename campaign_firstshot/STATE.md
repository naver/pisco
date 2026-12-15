# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 — 2026-12-15 19:10 (the declared wait `job:198524,198525,198526` was met: all three ended
COMPLETED 0:0, and so did the three HotpotQA re-reads). **Gate 1 is read. Arm A, the two finetunes that
answer the owner's real question, was launched this wake (2 of the 3 allowed submissions).** Everything
below is re-derivable from `expmon grid firstshot`, the job logs named, and the saved outputs named.

## What this wake did
1. **Fixed the verifier's one unsupported claim.** It marked wake 5's "HotpotQA … 198529 RUNNING …
   no results yet" unsupported, because those jobs had already ended. They had. Their numbers are below.
2. **Read gate 1** — the three recall cells, with `recall_pair.py`, saved to
   `expQ/firstshot/gate1_tools/gate1_{docqa,heldout,newtypes}_d_minus_p.txt`. Bar **PASSED**, guard
   **BROKEN** (both below).
3. **Launched arm A**: jobs **199247** (seed 42) and **199248** (seed 43), both RUNNING since 19:14.
4. Marked the law's gate-1 prediction **WRONG** in CAMPAIGN.md:137-138 (kept, not deleted) and wrote a
   new, dated prediction for gate 2 before the finetunes can report.
5. Rewrote the deliverable `docs/firstshot_results.md` whole, with the owner's "gap to uncompressed"
   column on every answer row.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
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
- **The new page types moved in opposite directions (job 198526, reported, never gating, n 267).** Pooled
  **+3.7 pt [−0.4, +7.7]** p .28 — not clearly above 0. Underneath: app screens **+19.8** [+10.8, +30.3]
  p 1.3e-05, scans +6.2 [−0.4, +13.7], rendered tables +6.0 [−1.7, +13.5], web pages −0.2 [−9.1, +8.6],
  charts **−15.7** [−22.8, −8.7] p 7.8e-03 (n 60 each; web pages n 27).
- **So gate 1 is a trade, not a win.** The new data moves *what* the slots keep: pages that look like the
  new sources are rebuilt far more completely, dense PDF text pages and charts far less, scanned documents
  not at all. Whether the trade is worth taking is a question about answers, and only gate 2 answers it.
- **The law's gate-1 prediction was wrong and is kept marked** (CAMPAIGN.md:137-138). It said "≥ +5 pt on
  the new page types, ≈ 0 on held-out dense PDF pages, the eval-gold-page bar is the one at risk". The bar
  called at risk passed at +5.2; the new types gave +3.7; dense PDF pages lost 7.8.
- **HotpotQA now has its control floor and its ceiling at the owner's regime** (TOPK=10, CML 4096,
  MNT 512, PX 1003520; n 1,500, every row judged, `judge_unparseable` 0, 0 `exceeds`, 0 Error 802).
  Control `ft_P_s42` **.6027** (job 198529), `ft_P_s43` **.6087** (198530), uncompressed decoder
  **.8120** (198531, verdict `best`). Paired: uncompressed − control s42 = **+20.9 pt [+18.3, +23.7]**,
  McNemar p 0.000, 396 base-only vs 82 control-only
  (`expQ/firstshot/gate1_tools/hotpot_k10_ctl42_vs_base.txt`). **Gate 3's known positive (≥ +5 pt) is
  recovered four times over.** The old TOPK=4 files (.3833 / .4460 / .4513) stay *invalid regime, not a
  finding*.
- **Arm D, the new stage 2, is finished and healthy (job 196755, verdict `best`).** 2,489 / 2,489 steps =
  **159,296 rows = 1 epoch**, COMPLETED 0:0 in 31 h 57 m on homer-013, **0 NaN** in 278 logged loss
  points, last-10 loss **.856** against the control's **.840**. Realised task mix over 143,398 draws:
  text .517 / image-AE .208 / image-continuation .046 / describe .137 / find .092 against the plan
  .50 / .20 / .05 / .15 / .10 — every task inside 1.7 pt of plan (bar 5 pt). Model at
  `expQ/firstshot/D/model`, `config.json` byte-identical to the control's. Derivation:
  `expQ/firstshot/gate1_tools/armD_health.txt`.
- **The recorded no-compression ceiling stands under today's code; nothing was regenerated** (job 196772,
  closed). 100 document questions re-read in base mode: judge **.7900** = the recorded file's own
  first-100 .7900, 100/100 query ids aligned, **100/100 judge verdicts identical**, 95/100 answer strings
  identical (greedy jitter, no verdict changed). So gate 2 keeps **.824** documents / **.7073** photos /
  **.8067** text (job 195855) as the ceiling.
- **The two sets nobody had scored have a floor and a ceiling** (jobs 196756 / 196757 / 196773, all
  COMPLETED 0:0, every row judged, `judge_unparseable` 0). Held-out documents (365 Q): controls **.6301**
  (s42) / **.6055** (s43), uncompressed **.7918**. Held-out charts (500 Q): controls **.3340** / **.3460**,
  uncompressed **.5420**.
- **Charts are the weakest set scored here, and the new data gives charts little weight.** .334 / .346 is
  the lowest score of any set this campaign has scored, and its distance to the uncompressed ceiling,
  **20.8 pt**, is the largest (held-out documents sit 16.2 pt below theirs). *This is an across-set
  comparison of recorded numbers on different questions, not a paired test.* Charts with captions are
  **9,674 / 159,353 = 6.1 %** of the new stage 2; every chart-like page type together (charts + rendered
  tables 3,500 + diagrams 2,246 + infographics 2,118) is **17,538 = 11.0 %**. CAMPAIGN.md:50's "a third"
  means something else: **31.0 %** of rows come from sources the control never saw (24,700 + 9,674 +
  5,000 + 10,000 = 49,374), and those are the rows with no deciding set. Gate 1 now adds that chart
  *recall* fell 15.7 pt, so no chart gain should be expected from this round.
- **Against the owner's "good enough" bar (within 2 pt of the uncompressed decoder):** today's control is
  17.4 pt short on house documents, 16.2 / 18.6 on held-out documents, 20.9 / 20.3 on HotpotQA, 20.8 /
  19.6 on charts, 8.9 on text — and **2.1 / 2.8 pt on photos**, the only set near the bar. The +3-pt gate
  this campaign is chasing would close about one sixth of the document gap.

**Open, and running**
- **Arm A — the two first-shot finetunes.** Job **199247** seed 42 (homer-008) and **199248** seed 43
  (homer-012), both RUNNING since 19:14, `--time 13:45:00` = the control's measured 10:47:58 (job 194989)
  × 1.25. 28,000 rows = 437 steps = 1 epoch each. They differ from the recorded control finetunes
  `expQ/rebuild/ft_P_s42` / `ft_P_s43` in **one** setting: `model_name_or_path` = `expQ/firstshot/D/model`
  (plus the same two bf16 dtype overrides `ft_P` itself took; the launcher's `config_check.py` kills the
  run on anything else). Expected to end around 2026-12-16 06:00.
- **Prediction for gate 2, on record before they report** (also in `docs/firstshot_results.md`): house
  documents gain; **held-out documents, which are dense PDF pages, gain less or lose**, because that is
  exactly where gate 1's guard broke; charts do not gain. The one that decides is house documents at both
  seeds (bar +3 pt with the CI above 0 at BOTH, i.e. .680 / .676).

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 199247 | **A — first-shot finetune, seed 42** | RUNNING homer-008 | 28,000 rows = 1 epoch; vs control `ft_P_s42` .6500 on documents |
| 199248 | **A — first-shot finetune, seed 43** | RUNNING homer-012 | idem; vs control `ft_P_s43` .6460 |
| 198524 | gate 1, bar set, n 360 | COMPLETED 0:0 `best` | **+5.2 pt [+2.8, +7.6]** — PASS |
| 198525 | gate 1, guard, n 100 | COMPLETED 0:0 `closed` | **−7.8 pt [−11.9, −3.6]** — guard BROKEN |
| 198526 | gate 1, new page types, n 267 | COMPLETED 0:0 `closed` | +3.7 pt [−0.4, +7.7]; app screens +19.8, charts −15.7 |
| 198529 | ctl `ft_P_s42` HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6027**, n 1,500, 0 unparseable |
| 198530 | ctl `ft_P_s43` HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6087** |
| 198531 | uncompressed decoder HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120**; gate 3's known positive +20.9 pt |
| 196755 | **D — the new stage 2** | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | recorded ceiling stands |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts (+ the invalid TOPK=4 HotpotQA files) | closed | held-out numbers valid |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, now `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 17 of CAMP_MAX_CELLS 35.** (The brief's "57 runs under `--exp firstshot`"
counts the pisco chat's 42 adopted data-build cells, all closed "not a campaign cell".)

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583). None running.
- Live sibling jobs, never touched: `qmem` 199242 (homer-018), 198427 (another chat), daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none; it is gate 1's and arm A's start model |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none; the law sets no stop on a broken gate-1 guard and the owner pre-decided arm A ("No checkpoint before arm D or arm A"), so arm A ran. Both numbers go to the owner in `docs/firstshot_results.md` |
| A — two finetunes from D | **running** (199247 / 199248) | when both end: health (437/437 steps, no NaN, last-10 loss beside the control's .392 / .400, config check 0 unexpected), then the gate-2 eval cells against `ft_P_s42` / `ft_P_s43` on documents, photos, text, held-out documents, held-out charts and HotpotQA at TOPK=10 |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | **settled** (.824 / .7073 / .8067; HotpotQA .8120) | none |
| T-full / T-frozen | behind the owner checkpoint, after gate 2 | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write; the checkpoint needs gate 1's table (now ready) + gate 2's table + the T smoke numbers |

## Health evidence this wake (numbers, not adjectives)
- **Gate-1 cells, all three:** COMPLETED exit 0:0 (1:26:01 / 1:27:27 / 1:42:22), 100 % of pages rebuilt
  (360/360, 100/100, 267/267), `[probe] mem_position_stride=8` printed in every pass, both models loaded
  in the same job from `expQ/firstshot/D/model` and `expQ/rebuild/P/model`.
- **The pairing tool's two known-positive controls** (run 2026-12-12, still the ones that license the
  reads above): `knownpos_p_minus_k_heldout.txt` recovers a known **−8.6 pt** on n 100 (CI [−12.7, −4.9],
  31 up / 68 down, sign p 0.00026) and `selfpair_p_heldout.txt` gives **exactly +0.000** [0, 0] when a
  file is paired with itself.
- **HotpotQA cells:** COMPLETED 0:0, n 1,500 each, 1,500/1,500 judged, `unparseable` 0, `exceeds` 0,
  `Error 802` 0, no answer anywhere near the 512-token cap.
- **Submissions this wake: 2 of CAMP_MAX_SUBMIT_PER_WAKE 3.** Trainings in flight 2 of CAMP_MAX_TRAIN 2.
  `gpucap land a100 1` said yes (8 free nodes, gpu QOS 8 free of 8) before both. No kill, no patch, no
  guard refusal. **Both finetunes passed their config check at start-up: `3 difference(s), 0 unexpected
  -> OK`** against the recorded control configs `expQ/ft_mm_4b_184778` (s42) and `184780` (s43), so the
  only varying setting is the start model.
- **Code md5s, all paths clean in git at `b9b35bf`:** `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py`
  ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py` b1b5135d, `pisco/model.py`
  2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/mem_recall.py` 9f241620,
  `scripts/longdoc/recall_pair.py` ea4a6bcd, `ft_mm_4b.sh` 2b2a9f00, `scripts/firstshot/ft_fs.sbatch`
  9945cf85, `scripts/rebuild/config_check.py` 29ad1852. No file outside `campaign_firstshot/` and
  `docs/firstshot_results.md` was edited this wake.
- **Spend, measured:** arm D 32.0 GPU-h + gate-0 smoke 0.4 + control / ceiling reads 6.2 (4.9 + 1.3 for
  the three HotpotQA re-reads) + gate-1 recall 4.6 (1.43 + 1.46 + 1.71) = **43.2 of round 1's 85**. Arm A
  adds ≈ 22 and its gate-2 evals ≈ 6, so round 1 projects to **≈ 71 of 85**. Inside budget. Arm T's 55 is
  outside round 1 and behind the owner checkpoint.
- **Deliverable:** `docs/firstshot_results.md` rewritten whole with gate 1 filled in, the wrong prediction
  marked, the chart-share correction, and a "gap to uncompressed (pt)" column on every answer row (the
  owner's 2026-12-14 bar). `expmon display --exp firstshot` refreshed: `display_firstshot.html`, 27 KB,
  60 table rows — its summary line still *says* "0 table rows from 0 runs" while the file is full; that
  is the known expmon counter bug, +1'd below, not a blank page.

## Why one line of the brief's efficiency section was not acted on here
The brief measures that the shared login's usage limit held this loop **18.0 h of the last 24 (77 %)** and
suggests moving the loop or its co-tenant chats to a login with room (`cc-team usage`, `cc-team <slot>
<folder>`). **The wake may not do it:** hard rule 3 forbids it touching `~/.claude` or any login
configuration. It is filed as hand-off **fec1e9** to the pisco chats, with the measurement and the two
commands. It delays this campaign but does not block it — arm A is running.

## Blockers / needs the owner
- **None.** BLOCKED.md, REQUEST and GATE are absent, and nothing in the law needs the owner before gate 2
  is read. The next owner checkpoint is the law's own: **before arm T**, with gate 1's table (ready),
  gate 2's table (after 199247 / 199248) and the T launchers' smoke numbers.
- **Gripes this wake** (all +1s of open reports, plus one new): `2608fddf` (`expmon campaign point` dropped
  the digit and the capital from the id `gate2-documents-arm-A-minus-contro` → stored
  `gate-documents-arm-minus-contro`), `ce8db7f9` (no way to list a campaign's points),
  `be8057a1` (`expmon display` prints "0 table rows … from 0 runs" over a 60-row HTML file it just wrote —
  wake 5 read the file and called it fixed, wake 6 read the counter and called it regressed), and a NEW
  defect: `expmon loops` produced no byte in 120 s on this frontend and had to be killed, so the hand-off
  target name had to be guessed.
