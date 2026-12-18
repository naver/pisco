# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 15 — 2026-12-18 13:09, woken because **jobs 201138, 201139 and 201140 left the queue** (the condition
this campaign asked for). **The wake that read GATE 3 and got its answer: a frozen compressor costs text
accuracy.** Both parts of the owner's question are now answered, and both answers are "no". Three cells
launched (3 of 3 submissions, ≈ 0.9 GPU-h committed); two of them already finished. Nothing needs the owner.

## What this wake did
1. **Read gate 3 at seed 42 — FAIL on both sets.** T-frozen s42 minus T-full s42, paired per question,
   Qwen3-8B rubric judge, 512-token answer cap, n 1,500 each: **MRQA .7113 vs .7347 = −2.3 pt
   [−3.9, −0.8], McNemar p .004** (54 won / 89 lost) and **HotpotQA at 10 paragraphs .6287 vs .6753 =
   −4.6 pt [−6.3, −2.8], p .000** (61 / 130). The bar was ≥ −2 pt on BOTH sets with no interval wholly
   below 0: missed on both, both intervals wholly below 0. Inside HotpotQA the loss is the multi-hop
   half: bridge questions (n 1,197) −5.7 pt, comparison questions (n 303) −0.3 pt. Job 201139 `closed`.
2. **Read gate 3's precondition at seed 43 — PASSES, on HotpotQA.** T-full s43 minus arm A s43, n 1,500:
   **HotpotQA .6760 vs .5853 = +9.1 pt [+6.9, +11.2] p .000** (202 / 65) and MRQA .7247 vs .7153 =
   **+1.0 pt [−0.7, +2.7] p .284**. The law needs the precondition above 0 with its interval above 0 on
   MRQA **or** HotpotQA — met at this seed by HotpotQA alone. Job 201140 `best`.
3. **Recovered gate 3's blocking known positive at seed 43**: the uncompressed decoder is **+8.2 pt
   [+6.1, +10.3]** above T-full s43 on the same 1,500 MRQA questions (bar ≥ +5 pt; seed 42 was +7.2 pt).
4. **Health-checked T-frozen seed 43 (job 201138), the campaign's last finetune — PASS.** COMPLETED exit
   0, 9:27:29 = **9.5 GPU-h** on homer-020, **499/499 steps = 31,936 rows = 1 epoch**, 0 NaN in 69 logged
   loss points, 0 OOM, 0 traceback, config check `7 difference(s), 0 unexpected`, last-10 training loss
   .3682 beside the control finetune's .400 (health only), final held-out eval loss .5538 / Rouge-L .7321.
   Verdict `best`.
5. **Proved the freeze at seed 43 as well, bit-for-bit**: the log prints `freeze_compressor=True: froze
   506 compressor + connector tensors`, the run reports **compressor trainable parameters 0** of
   155,978,240, and `compressor/compressor_state.pt` (md5 `1843e73a…`) + `connector.pt` (`f3bc774d…`) are
   identical to `expQ/firstshot/init_T_s43`. T-full s43's connector differs (`279d2fa7…`), so the check
   discriminates.
6. **Ran the per-module movement check the law names (CAMPAIGN.md:55), both seeds, 0 GPU-h** (jobs 201185 /
   201186, both COMPLETED 0:0, both `best`): in all five frozen groups — compressor LoRA-A, LoRA-B, token
   adapter; connector linears, connector norm gain — **0.0 % of entries changed and 0.0000 of the norm
   moved**; the decoder's LoRA-A changed **83.3 %** of its entries (0.0078 of its norm) and LoRA-B
   **83.2 %** (0.0738). The letter of the law is now closed, not only its md5 half.
7. **Launched the last cell**: job 201184, the read of T-frozen s43 = gate 3 at seed 43 (job 201139's
   launch line with the model path changed; ≈ 55 min, 0.9 GPU-h).
8. Rewrote the gate-3 half of `docs/firstshot_results.md` and its status paragraph, refreshed
   `expmon display --exp firstshot`, posted the gate-3 headline to the project's other campaigns
   (`expmon handoff tell` news `n6fc707`), added a +1 to gripe `a95163a1`.

## TL;DR — where the campaign stands (readable as an email)

**Settled this wake**
- **GATE 3 FAILS — freezing the compressor costs text accuracy, even a compressor that had already been
  finetuned on question answering.** Seed 42, n 1,500 paired per set: MRQA **−2.3 pt [−3.9, −0.8]**
  p .004; HotpotQA at 10 paragraphs **−4.6 pt [−6.3, −2.8]** p .000. Bar ≥ −2 pt on both with no interval
  wholly below 0 (job 201139). By the gate's own wording a pass needs **both** seeds, so seed 42 settles
  it; the seed-43 read (201184) completes the record and cannot change the verdict.
- **The loss is where the task is hardest**: HotpotQA bridge questions (two paragraphs must be joined,
  n 1,197) −5.7 pt against comparison questions (n 303) −0.3 pt.
- **Freezing is 21 % cheaper to train and that is all it buys**: 9 h 23 m (s42) and 9 h 27 m (s43) against
  11 h 54 m for the identical 31,936 rows (jobs 200696 / 201138 vs 200476 / 200697).
- **The freeze itself is proven three ways at both seeds**: the `froze 506 … tensors` log line, 0 trainable
  compressor parameters of 155,978,240, md5-identical compressor and connector files, and the per-module
  report at 0.0 % moved with the decoder at 83 % (jobs 201185 / 201186).
- **Gate 3's precondition holds at both seeds** — the extra text rows did move text answers: T-full minus
  arm A, +2.3 pt MRQA / +9.7 pt HotpotQA at seed 42 (200477) and +1.0 pt MRQA / **+9.1 pt HotpotQA** at
  seed 43 (201140), n 1,500 each. Two declared changes sit inside that gain (4,000 text-question rows AND
  the training text-chunk limit 256 → 1,024 tokens); both arms of gate 3 carry both, so gate 3 is
  unaffected and nothing separates them.
- **T-frozen seed 43 is a healthy 1-epoch run** (point 4 above): 499/499 steps, 0 NaN, 0 OOM, config check
  0 unexpected.

**Settled earlier, unchanged (every figure re-derivable from `expmon grid firstshot`)**
- **Part 1 of the owner's question is answered "no" — GATE 2 FAILED at both seeds** (199747, 199748, both
  `closed`). Arm A minus its control on house documents (`mm_docqa_1500_1m`, n 1,500 per seed): **−0.9 pt
  [−2.9, +1.0] p .391** at seed 42 (.6407 vs .6500) and **0.0 pt [−1.9, +2.0] p 1.000** at seed 43
  (.6460 vs .6460, 115 won / 115 lost). Bar: ≥ +3 pt with the interval above 0 at BOTH seeds. The law's
  fallback PARTIAL is unavailable (held-out charts clear +3 pt only at seed 42: +3.2 [+0.6, +5.8] vs
  +1.4 [−1.4, +4.2]).
- **The two named gate-2 guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). **One set loses:** HotpotQA at
  10 paragraphs, **−2.5 [−4.3, −0.7] p .013** and **−2.4 [−4.2, −0.6] p .011** — recorded beside the gate,
  since the law names MRQA as the text guard.
- **Reported beside gate 2:** held-out documents (n 365) **−3.0 [−7.4, +1.6]** / **−0.3 [−4.7, +3.8]**;
  held-out charts (n 500) **+3.2** / **+1.4**. Gate 2's blocking known positive is recovered: uncompressed
  minus control on the same 1,500 document questions **+17.4 pt [+15.1, +19.7]** p .000 (bar ≥ +10 pt).
- **Health PASS on every gate-2 file**, and the law's dedup second cut changes nothing (every difference
  moves ≤ 0.3 pt once the 5 house-document and 4 held-out-document questions with a pixel-matched training
  page are set aside, `expQ/firstshot/gate2_tools/cut_overlap.txt`).
- **THE HEADLINE — better page rebuilding did not become better answers.** Gate 1 measured the new slots
  rebuilding **+5.2 pt** more of the very 360 gold pages these questions ask about; gate 2 measures no
  answer gain on them. Split by the sign of the per-page recall change
  (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`): on the **202 pages rebuilt BETTER** the answer
  difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and **+3.0 pt [−2.0, +7.9] p .345** (s43) —
  straddling 0 at both seeds. Known positives on exactly these 360 questions: (1) the uncompressed decoder
  scores **+15.6 pt [+10.8, +20.3]** higher; (2) inside the control model alone the 180 best-rebuilt pages
  are answered **+11.7 pt [+2.2, +21.7]** better than the 180 worst-rebuilt, permutation p .027; (3) the
  same control without any hand-chosen split: **r = +0.145, permutation p .0025** (n 360). At n 202 the
  interval is ≈ ±5 pt, so a 2–3 pt gain could hide; what is excluded is a gain of the size the recall gain
  would suggest. (Wake-designed metric: stays `provisional:`.)
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed only**
  (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt [+2.8, +7.6]**,
  202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out dense PDF pages
  **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported only, n 267: pooled
  **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Arm D and arm A are healthy runs.** D (196755, `best`): 2,489/2,489 steps = 159,296 rows = 1 epoch,
  0 NaN in 278 loss points, last-10 loss .856 vs the control's .840, task mix within 1.7 pt of plan.
  Arm A (199247 / 199248, both `best`): 437/437 steps = 28,000 rows = 1 epoch each, 0 NaN, last-10 loss
  .3848 / .3892 vs the controls' .392 / .400, config check `3 difference(s), 0 unexpected`.
  `provisional:` the gate-2 failure is therefore the data's and not the run's — the runs are verified
  healthy; "the data is the cause" is the remaining reading, not a measured alternative that was ruled out.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder on the same
  questions), arm A seed 42/43 gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**,
  HotpotQA **23.4 / 22.7**, charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is
  the only set at or near the bar. Arm T narrows two: T-full MRQA **7.2** (s42) / **8.2** (s43) and
  HotpotQA **13.7 / 13.6**; the frozen twin widens them again, MRQA **9.5** and HotpotQA **18.3** at s42.
  `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and were never re-read
  under this campaign's code; **they cannot be upgraded by this campaign** — CAMPAIGN.md:32 forbids
  launching an uncompressed twin on the three house sets. The document ceiling (.8240) was checked
  verdict-for-verdict on 100 of 1,500 rows (196772).

**Open and running now — one cell, the last of the campaign**
- **201184 — the read of T-frozen seed 43 = gate 3 at seed 43.** RUNNING on homer-010 since 13:28. MRQA +
  HotpotQA (TOPK 10), pisco mode, MNT 512 / PX 1003520 / CML 4096, launcher `scripts/longdoc/eval_seq.sbatch`,
  `--exclude=homer-[005-009] --time 2:15:00` — job 201139's launch line with only the model path changed.
  Expect ≈ 55 min, so ≈ 14:25. It pairs against T-full s43 (MRQA .7247 / HotpotQA .6760, job 201140).
- **Nothing else is left to launch.** When 201184 is read, the campaign's stop rule is met
  (CAMPAIGN.md:96: gate 2 read at both seeds, gate 3 read).

## What the next wake must do, in order (woken when 201184 leaves the queue, ≈ 14:25)
1. **Health of the read first**: COMPLETED 0:0, 1,500/1,500 judged on both sets, `judge_unparseable` 0,
   0 `exceeds` in the LOG, ≤ 5 % of answers at the cap. Then `expmon verdict`.
2. **Read gate 3 at seed 43** — `python3 scripts/paired_judge.py` on T-frozen s43
   (`expQ/firstshot/ft_Tfrozen_s43/eval/`) against T-full s43 (`expQ/firstshot/ft_Tfull_s43/eval/`,
   MRQA .7247 / HotpotQA .6760). Report it; it completes the record and cannot change the FAIL.
3. **Finish `docs/firstshot_results.md`**: fill the seed-43 row of the gate-3 table, refresh
   `expmon display --exp firstshot`, and post the completed gate-3 line with
   `expmon handoff tell` (the seed-42 line is already posted as news `n6fc707`).
4. **Close the campaign** (the stop rule is met): `expmon campaign report` → `expmon campaign retro` →
   fill `RETRO.md` "Lessons" → `expmon gripe -c retro "RETRO firstshot: WENT OK: … WENT NOT OK: … NET: …"`
   → **last act** `expmon campaign standby "<why>"`. Without the stand-down every later tick keeps waking
   on an alert only the owner can clear.
5. The RETRO's lessons worth writing: (a) page word recall and judge accuracy came apart — the campaign's
   own law now forbids treating a recall gain as evidence of an answer gain; (b) both of the wake's
   written predictions were wrong and are kept marked in CAMPAIGN.md; (c) the frozen arm was 21 % cheaper
   and 2–5 pt worse; (d) the three-way freeze proof (log line, 0 trainable parameters, md5 identity, module
   movement) is cheap and should be the template for any future frozen arm.

## Budget — inside the envelope, nothing more to spend
Arm T is authorised **55 GPU-h**.

| spent or committed | GPU-h |
|---|---|
| T-full s42 chain, finished (smoke 200475 0.57 + finetune 200476 11.9 + reads 200477 0.90) | 13.4 |
| frozen smoke 200695 (0.47) + T-frozen s42 200696 (9.4) + T-full s43 200697 (11.9) | 21.8 |
| T-frozen s43 201138 (9.5) + reads 201139 (0.92) + 201140 (0.96) | 11.4 |
| module-move checks 201185 / 201186 (CPU) | 0.0 |
| running: the read of T-frozen s43, 201184 | ≈ 0.9 |
| **total** | **≈ 47.4 of 55** |

**Measured as spent: 46.5 GPU-h.** Round 1 stands at ≈ 69 of its own 85. No cell is left to launch, so no
spend past the budget and no owner checkpoint is due.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| **201184** | **read of T-frozen s43 = gate 3 at seed 43**, MRQA + HotpotQA | **RUNNING** homer-010 since 13:28 | 201139's launch line, model path changed; the campaign's last cell |
| 201186 | module-move check, seed 43 | COMPLETED 0:0 `best` | compressor + connector 0.0 % moved, decoder LoRA 83 % |
| 201185 | module-move check, seed 42 | COMPLETED 0:0 `best` | same, 0 GPU-h |
| 201140 | read of T-full s43, gate 3's seed-43 baseline | COMPLETED 0:0 `best` | precondition **+9.1 pt** HotpotQA / +1.0 MRQA vs arm A s43 |
| 201139 | **gate 3 at seed 42** | COMPLETED 0:0 `closed` | **−2.3 pt** MRQA, **−4.6 pt** HotpotQA — gate 3 FAILS |
| 201138 | T-frozen seed 43, the last finetune | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 9:27:29 = 9.5 GPU-h; freeze proven |
| 200697 | T-full seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:34 = 11.9 GPU-h, last-10 loss .3676 |
| 200696 | T-frozen seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 9:23:26 = 9.4 GPU-h; freeze proven bit-for-bit |
| 200695 | T_smoke — 20 steps of the frozen path | COMPLETED 0:0 `closed` | PASS, 0.47 GPU-h, froze 506 tensors |
| 200477 | T — MRQA + HotpotQA read of T-full s42 | COMPLETED 0:0 `best` | **+2.3 pt** MRQA, **+9.7 pt** HotpotQA vs arm A s42 |
| 200476 | T — T-full seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:38 = 11.9 GPU-h |
| 200475 | T_smoke — 20 steps of T-full s42 | COMPLETED 0:0 `closed` | PASS, 0.57 GPU-h |
| 199747 | gate 2 — arm A seed 42, six sets | COMPLETED 0:0 `closed` | documents **−0.9 pt** [−2.9, +1.0] — MISS |
| 199748 | gate 2 — arm A seed 43, six sets | COMPLETED 0:0 `closed` | documents **0.0 pt** [−1.9, +2.0] — **gate 2 FAILS** |
| 199247 / 199248 | A — first-shot finetunes, seeds 42 / 43 | COMPLETED 0:0 `best` | 1 epoch each, 0 NaN, loss .3848 / .3892 |
| 198524 / 198525 / 198526 | gate 1 — bar, guard, new page types | COMPLETED 0:0 `best` / `closed` / `closed` | **+5.2** / **−7.8** / +3.7 pt |
| 198529 / 198530 / 198531 | ctl + uncompressed, HotpotQA TOPK=10 | COMPLETED 0:0 `closed` / `closed` / `best` | .6027 / .6087 / **.8120** |
| 196755 | D — the new stage 2 | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | 100/100 verdicts identical |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts | closed | ctl .6301/.6055, .3340/.3460; ceilings .7918 / .5420 |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 31 of CAMP_MAX_CELLS 35** (28 before this wake, +3 launched). The brief's
"runs under `--exp firstshot`" count also includes the pisco chat's 42 adopted data-build cells.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running, plus the
  four arm-T config cells **200368-200371**, the two hybrid-init builds **200373 / 200382** and the prompt
  audit **200381** (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: `qv` 201166 / 201167, another chat's 198427, daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none |
| **gate 2 — the decision for part 1** | **READ at both seeds: FAIL** | none. Part 1 is answered "no"; the new stage 2 is **not** a candidate recipe for the pisco chats |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); photos .7073 / text .8067 stay `provisional:` by law | none — not upgradable here |
| gate 3 — precondition (T-full vs arm A) | **READ at both seeds: PASSES** (+9.7 / +9.1 pt HotpotQA) | none |
| **gate 3 — frozen vs trained compressor** | **READ at seed 42: FAILS** (−2.3 MRQA, −4.6 HotpotQA) | the seed-43 read (201184) completes the record; it cannot change the verdict |
| gate 3 — the module-move check named by the law | **DONE at both seeds, 0 GPU-h** (201185 / 201186) | none |
| the campaign itself | **stop rule met once 201184 is read** | next wake: report → retro → `expmon campaign standby` |

## Health evidence this wake (numbers, not adjectives)
- **3 of 3 submissions used; 0 jobs killed; 0 GPU-h spent by the wake itself**, ≈ 0.9 committed. Trainings
  in flight **0** of CAMP_MAX_TRAIN 2 (the campaign has no training left). 38 GPUs free cluster-wide at
  the wake, so `gpucap land` was not needed for the two CPU cells and the one `gpu-be` read.
- Disk **2.1 T** free (floor 200 G). Date 2026-12-18, window open to 2027-01-15.
- **No guard refusal this wake.** Nothing outside "## Patchable" / CAMP_COMMIT_PATHS was written:
  `campaign_firstshot/STATE.md`, `campaign_firstshot/NEXT`, `docs/firstshot_results.md`,
  `display_firstshot.html`. No code under `pisco/` or `scripts/` was edited (only run), so no launch
  needed `--after-commit`.
- Three md5 reads on the login node (42 MB and 1.6 GB weight files, 30 s total) — file hashing only, no
  python, no model load, within hard rule 9. `paired_judge.py` runs are stdlib python3 on result JSON,
  which hard rule 9 permits by name.
- **No CODEREVIEW.md** (no code changed this wake or the previous one).
- **No new symptom for known_issues.md**: nothing failed this wake.
- One correction recorded in the ledger: T-full s43's MRQA judge accuracy is **.7247**, not the .7253 read
  off the rounded paired table when job 201140's verdict was first written; the paired differences are
  unchanged.

## Verifier (VERIFY.md 2026-12-18_1309: 6 items marked provisional) — what changed
1. **The freeze proof** — the verifier confirmed both log facts directly and asked only that the claim stay
   tied to its evidence. **Strengthened this wake**: the per-module movement report (201185 / 201186) now
   backs the 0.0 % at both seeds independently of the md5s. No longer provisional.
2. **Gate 3's precondition at seed 42** — the verifier found the pass in the record and downgraded it only
   for the two-factor caveat. **The caveat is stated everywhere the number appears**, and the precondition
   now holds at seed 43 too (201140). Unchanged otherwise.
3. **The recall-versus-answer headline** — stays `provisional:` by the law's own rule (a wake-designed
   metric). Unchanged.
4. **The one-seed −10.7 pt** — stays `provisional:`; seed 43 contradicts it. Unchanged.
5. **"the failure is the data's, not the run's"** — the attribution clause stays `provisional:`; the health
   half is fact. Unchanged.
6. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` permanently for this
   campaign (re-reading them is forbidden by CAMPAIGN.md:32). Unchanged; the arm-T gaps added this wake
   use the same MRQA / HotpotQA ceilings, which WERE re-read under this campaign's code (198531).

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`, 2026-12-16 20:14). The next checkpoint
  in the law is a re-run of a finished cell or a spend past the budget — neither is due, and nothing is
  left to launch.
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's
  usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`), and
  gripes `a95163a1` (+1 this wake: the display page renders "0 results + 73 runs" on the campaign's last
  wake), `551e2846`, `dfeb99ba`, `2608fddf`, `ce8db7f9`, `4043073a`, `2a79f514`, `9a16487b`.
