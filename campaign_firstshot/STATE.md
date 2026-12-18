# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 16 — 2026-12-18 14:09, woken because **job 201184 left the queue** (the condition this campaign asked
for). **The last wake of the campaign.** The final cell was read, gate 3 is now settled at both seeds, the
deliverable is finished, and the campaign is closed with `expmon campaign standby`. **0 submissions, 0
GPU-h spent by this wake.** Nothing needs the owner.

## What this wake did
1. **Read gate 3 at seed 43 (job 201184) — HotpotQA MISSES again, MRQA lands inside the bar.** T-frozen
   s43 minus T-full s43, paired per question, Qwen3-8B rubric judge, 512-token answer cap, n 1,500 each:
   **MRQA .7127 vs .7247 = −1.2 pt [−2.7, +0.3]** McNemar p .148 (60 won / 78 lost) — inside the ≥ −2 pt
   bar, interval straddling 0; **HotpotQA at 10 paragraphs .6313 vs .6760 = −4.5 pt [−6.3, −2.6]** p .000
   (66 / 133) — outside the bar, interval wholly below 0. The gate needs **both sets at both seeds**:
   HotpotQA misses at both (−4.6 / −4.5). **GATE 3 FAILS, now read at both seeds.** Verdict `closed`.
2. **The bridge/comparison split replicates exactly** — and this fixes the verifier's open item. HotpotQA
   bridge questions (two paragraphs must be joined, n 1,197) **−5.7 pt** at seed 42 [−7.8, −3.5] p .000
   and **−5.7 pt** at seed 43 [−7.9, −3.5] p .000; comparison questions (n 303) **−0.3 pt** (s42, p 1.000)
   and **+0.3 pt** [−2.3, +3.0] (s43, p 1.000). VERIFY.md 2026-12-18_1309 marked this split `provisional`
   because no CI, no McNemar and no saved paired file existed for it. All three now exist and are saved:
   **`expQ/firstshot/gate3_tools/gate3_frozen_minus_full.txt`** (both seeds, both sets, regenerated from
   the result files by `scripts/paired_judge.py`).
3. **Health of the read — PASS.** COMPLETED exit 0, 51 m 50 s on homer-010 = **0.86 GPU-h**; 1,500 / 1,500
   rows judged on both sets; `judge_unparseable` **0**; **0** `exceeds` lines in the LOG; 1 answer of 3,000
   over 1,200 characters (cap share ≪ the 5 % bar).
4. **Finished the deliverable** `docs/firstshot_results.md`: the gate-3 table now carries both seed-43 rows,
   the heading reads "READ AT BOTH SEEDS", the status paragraph says the campaign is complete and closed,
   the gaps to the uncompressed decoder are filled at seed 43 (MRQA 9.4 pt, HotpotQA 18.1 pt), and the
   budget line is final (47.4 of 55 GPU-h for arm T, ≈ 116 of 140 for the campaign).
5. **Posted the completed gate-3 line to the project's other campaigns**: `expmon handoff tell` news
   **`n717bdd`** (the seed-42 half was news `n6fc707`). Refreshed `expmon display --exp firstshot`.
6. **Closed the campaign** (stop rule met, CAMPAIGN.md:96 — gate 2 read at both seeds, gate 3 read):
   `expmon campaign report` → `expmon campaign retro` → RETRO.md "Lessons" filled → `expmon gripe -c retro`
   → `expmon campaign standby`. NEXT is `done`.

## TL;DR — the campaign's final answer (readable as an email)

**Both halves of the owner's question are answered, and both answers are no.**

**Settled this wake**
- **GATE 3 FAILS at both seeds — freezing the compressor costs text accuracy, even a compressor that had
  already been finetuned on question answering** (the untested case campaign `freeze` could not reach).
  n 1,500 paired per set per seed: HotpotQA at 10 paragraphs **−4.6 pt [−6.3, −2.8]** p .000 (s42, job
  201139) and **−4.5 pt [−6.3, −2.6]** p .000 (s43, job 201184); MRQA **−2.3 pt [−3.9, −0.8]** p .004 (s42)
  and **−1.2 pt [−2.7, +0.3]** p .148 (s43). Bar: ≥ −2 pt on both sets at both seeds with no interval
  wholly below 0.
- **Where the cost sits, replicated at both seeds**: HotpotQA bridge questions **−5.7 pt** at both seeds
  (n 1,197, p .000); comparison questions −0.3 / +0.3 pt (n 303, p 1.000). Single-passage MRQA is the mild
  case. In one sentence: a frozen compressor still writes slots a decoder can answer single-passage
  questions from; what it stops supplying is whatever lets the decoder **join two passages**.
- **Freezing is 21 % cheaper to train and that is all it buys**: 9 h 23 m (s42) / 9 h 27 m (s43) against
  11 h 54 m for the identical 31,936 rows (jobs 200696 / 201138 vs 200476 / 200697).
- **Gap to the uncompressed decoder** (owner's "good enough" bar = within 2 pt): T-frozen 9.5 / 9.4 pt below
  on MRQA and 18.3 / 18.1 pt below on HotpotQA, against T-full's 7.2 / 8.2 and 13.7 / 13.6 — freezing
  widens the gap on both sets at both seeds.

**Settled earlier, unchanged (every figure re-derivable from `expmon grid firstshot`)**
- **Part 1 answered "no" — GATE 2 FAILED at both seeds** (199747, 199748, both `closed`). Arm A minus its
  control on house documents (`mm_docqa_1500_1m`, n 1,500 per seed): **−0.9 pt [−2.9, +1.0] p .391** at
  seed 42 (.6407 vs .6500) and **0.0 pt [−1.9, +2.0] p 1.000** at seed 43 (.6460 vs .6460, 115 won / 115
  lost). Bar: ≥ +3 pt with the interval above 0 at BOTH seeds. The law's PARTIAL fallback is unavailable
  (held-out charts clear +3 pt at seed 42 only: +3.2 [+0.6, +5.8] vs +1.4 [−1.4, +4.2]).
- **The two named gate-2 guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). **One set loses**: HotpotQA at 10
  paragraphs **−2.5 [−4.3, −0.7]** p .013 and **−2.4 [−4.2, −0.6]** p .011 — reported beside the gate,
  since the law names MRQA as the text guard.
- **Reported beside gate 2:** held-out documents (n 365) **−3.0 [−7.4, +1.6]** / **−0.3 [−4.7, +3.8]**;
  held-out charts (n 500) **+3.2** / **+1.4**. The blocking known positive is recovered: uncompressed minus
  control on the same 1,500 document questions **+17.4 pt [+15.1, +19.7]** p .000 (bar ≥ +10 pt).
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
  same control with no hand-chosen split: **r = +0.145, permutation p .0025** (n 360). At n 202 the
  interval is ≈ ±5 pt, so a 2–3 pt gain could hide; what is excluded is a gain of the size the recall gain
  would suggest. (Wake-designed metric: stays `provisional:` by the law's own rule.)
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed only**
  (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt [+2.8, +7.6]**,
  202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out dense PDF pages
  **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported only, n 267: pooled
  **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Gate 3's precondition holds at both seeds** — the extra text rows did move text answers: T-full minus
  arm A, **+2.3 pt MRQA [+0.6, +3.9] p .014 / +9.7 pt HotpotQA [+7.6, +11.7] p .000** at seed 42 (200477)
  and **+1.0 pt MRQA [−0.7, +2.7] p .284 / +9.1 pt HotpotQA [+6.9, +11.2] p .000** at seed 43 (201140),
  n 1,500 each; the law needs MRQA **or** HotpotQA above 0 with its interval above 0. Two declared changes
  sit inside that gain (4,000 text-question rows AND the training text-chunk limit 256 → 1,024 tokens);
  both arms of gate 3 carry both, so gate 3 is unaffected and nothing here separates them.
- **Every run of the campaign is a healthy 1-epoch run.** D (196755, `best`): 2,489/2,489 steps = 159,296
  rows, 0 NaN in 278 loss points, last-10 loss .856 vs the control's .840, task mix within 1.7 pt of plan.
  Arm A (199247 / 199248, `best`): 437/437 steps = 28,000 rows each, 0 NaN, loss .3848 / .3892 vs the
  controls' .392 / .400. Arm T (200476 / 200696 / 200697 / 201138, all `best`): 499/499 steps = 31,936 rows
  each, 0 NaN, config check 0 unexpected.
  `provisional:` the gate-2 failure is therefore the data's and not the run's — the runs are verified
  healthy; "the data is the cause" is the remaining reading, not a measured alternative that was ruled out.
- **The freeze is proven four ways at both seeds**: the log line `freeze_compressor=True: froze 506
  compressor + connector tensors`; **0** trainable compressor parameters of 155,978,240; `compressor_state.pt`
  + `connector.pt` md5-identical to the start model (and the unfrozen twins' connectors differ, so the check
  discriminates); and the per-module movement report (201185 / 201186, 0 GPU-h) at **0.0 % of entries and
  0.0000 of the norm** in all five frozen groups, with the decoder's LoRA at 83 %.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder on the same questions),
  arm A seed 42/43 gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA
  **23.4 / 22.7**, charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set
  at or near the bar. `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and
  were never re-read under this campaign's code; **they cannot be upgraded by this campaign** —
  CAMPAIGN.md:32 forbids launching an uncompressed twin on the three house sets. The document ceiling
  (.8240) was checked verdict-for-verdict on 100 of 1,500 rows (196772), and the MRQA / HotpotQA ceilings
  used for arm T were re-read under this campaign's code (198531).

**Open and running now**
- **Nothing.** No cell of this campaign is queued or running; every arm has a verdict; the stop rule is met.

## What the next wake must do
**Nothing — the campaign is closed.** `expmon campaign standby` ran at the close of this wake
(STAND-DOWN written 2026-12-18 14:21; the crontab is untouched, as hard rule 3 requires), so every later
tick is a no-op. NEXT says `done`. Only the owner reopens it (`expmon campaign disarm` when
convenient, or a REQUEST). Nothing is waiting on a job, a file or a hand-off.

## Budget — final
| arm / phase | GPU-h |
|---|---|
| round 1: gate 0 + arm D (31 h 57 m) + gate-1 recall + arm A ×2 + every gate-2 read + control / uncompressed re-reads | ≈ 69 of 85 |
| arm T: 2 smokes 1.0 · 4 finetunes 42.7 (11.9 + 9.4 + 11.9 + 9.5) · 4 reads 3.6 (0.90 + 0.92 + 0.96 + 0.86) · 2 module-move CPU cells 0.0 | **47.4 of 55** |
| **campaign total** | **≈ 116 of the owner's 140** |

Cells: **31 of CAMP_MAX_CELLS 35** (unchanged this wake — it launched nothing) ; the brief's "73 runs under `--exp firstshot`" also counts the pisco
chat's 42 adopted data-build cells. No spend past the budget, so no owner checkpoint was due.

## Owned jobs (jobid | arm | state | note) — final
| job | arm / cell | state | note |
|---|---|---|---|
| 201184 | **gate 3 at seed 43**, MRQA + HotpotQA | COMPLETED 0:0 `closed` | **−1.2 pt** MRQA (inside bar), **−4.5 pt** HotpotQA — gate 3 fails at both seeds |
| 201186 / 201185 | module-move checks, seeds 43 / 42 | COMPLETED 0:0 `best` | compressor + connector 0.0 % moved, decoder LoRA 83 %; 0 GPU-h |
| 201140 | read of T-full s43, gate 3's seed-43 baseline | COMPLETED 0:0 `best` | precondition **+9.1 pt** HotpotQA / +1.0 MRQA vs arm A s43 |
| 201139 | **gate 3 at seed 42** | COMPLETED 0:0 `closed` | **−2.3 pt** MRQA, **−4.6 pt** HotpotQA |
| 201138 | T-frozen seed 43, the last finetune | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 9:27:29 = 9.5 GPU-h; freeze proven |
| 200697 | T-full seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:34 = 11.9 GPU-h, last-10 loss .3676 |
| 200696 | T-frozen seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 9:23:26 = 9.4 GPU-h; freeze proven bit-for-bit |
| 200695 / 200475 | T smokes, 20 steps (frozen / full) | COMPLETED 0:0 `closed` | PASS, 0.47 + 0.57 GPU-h |
| 200477 | MRQA + HotpotQA read of T-full s42 | COMPLETED 0:0 `best` | **+2.3 pt** MRQA, **+9.7 pt** HotpotQA vs arm A s42 |
| 200476 | T-full seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:38 = 11.9 GPU-h |
| 199747 / 199748 | gate 2 — arm A seeds 42 / 43, six sets each | COMPLETED 0:0 `closed` | documents **−0.9** / **0.0 pt** — **gate 2 FAILS** |
| 199247 / 199248 | A — first-shot finetunes, seeds 42 / 43 | COMPLETED 0:0 `best` | 1 epoch each, 0 NaN, loss .3848 / .3892 |
| 198524 / 198525 / 198526 | gate 1 — bar, guard, new page types | COMPLETED 0:0 `best` / `closed` / `closed` | **+5.2** / **−7.8** / +3.7 pt |
| 198529 / 198530 / 198531 | ctl + uncompressed, HotpotQA TOPK=10 | COMPLETED 0:0 `closed` / `closed` / `best` | .6027 / .6087 / **.8120** |
| 196755 | D — the new stage 2 | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 / 196767 | no-compression identity probe (resubmitted / cancelled unstarted) | `closed` | 100/100 verdicts identical |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts | `closed` | ctl .6301/.6055, .3340/.3460; ceilings .7918 / .5420 |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | `closed` | identity PASS, 9,000 / 9,000 answers |
| 196713 | D_smoke — gate 0(d) | `closed` | PASS |

## Adopted jobs (found in this project, never launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running; plus the
  four arm-T config cells **200368-200371**, the two hybrid-init builds **200373 / 200382** and the prompt
  audit **200381** (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: campaign `qv` 201166 / 201167, another chat's 198427, daemon 195708.

## Open arms and the next decision for each — all closed
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none |
| **gate 2 — the decision for part 1** | **READ at both seeds: FAIL** | none. The new stage 2 is **not** a candidate recipe for the pisco chats |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); photos .7073 / text .8067 stay `provisional:` by law | none — not upgradable here |
| gate 3 — precondition (T-full vs arm A) | **READ at both seeds: PASSES** (+9.7 / +9.1 pt HotpotQA) | none |
| **gate 3 — frozen vs trained compressor** | **READ at both seeds: FAILS** (HotpotQA −4.6 / −4.5) | none. Freezing is a speed option, not a free one |
| gate 3 — module-move check | **DONE at both seeds, 0 GPU-h** (201185 / 201186) | none |
| the campaign itself | **CLOSED** — report, retro, retro gripe and `campaign standby` done this wake | none |

## Health evidence this wake (numbers, not adjectives)
- **0 of 3 submissions used; 0 jobs killed; 0 GPU-h spent by the wake itself and nothing committed.**
  Trainings in flight **0** of CAMP_MAX_TRAIN 2. Disk **2.1 T** free (floor 200 G). 37 GPUs free at the wake.
- **No guard refusal this wake.** Written: `campaign_firstshot/STATE.md`, `campaign_firstshot/RETRO.md`,
  `campaign_firstshot/NEXT`, `docs/firstshot_results.md`, `expQ/firstshot/gate3_tools/`,
  `display_firstshot.html` — all inside "## Patchable". **No code under `pisco/` or `scripts/` was edited**
  (only run), so nothing needed `--after-commit` and there is no CODEREVIEW.md to answer.
- `paired_judge.py` runs are stdlib `python3` on result JSON, which hard rule 9 permits by name. No python,
  pixi, dataset load or model load on the login node.
- **No new symptom for known_issues.md**: nothing failed this wake, and nothing failed in the last five.

## Verifier (VERIFY.md 2026-12-18_1309: 6 items marked provisional) — what changed
1. **The bridge/comparison split** — the verifier's one actionable finding ("no CI, no McNemar and no saved
   paired output exist for this split"). **FIXED this wake**: both seeds, both sets, with intervals and
   McNemar p, saved at `expQ/firstshot/gate3_tools/gate3_frozen_minus_full.txt`; the split replicates
   (bridge −5.7 pt at both seeds, comparison −0.3 / +0.3). No longer provisional.
2. **Gate 3's precondition at both seeds** — confirmed in the record by the verifier; downgraded only for
   the two-factor caveat (4,000 text rows AND the 256 → 1,024 chunk limit), which is stated everywhere the
   number appears. Unchanged.
3. **The recall-versus-answer headline** — stays `provisional:` by the law's own rule (a wake-designed
   metric), with all three known positives recovered. Unchanged.
4. **The one-seed −10.7 pt** — stays `provisional:`; seed 43 contradicts it; never claimed. Unchanged.
5. **"the failure is the data's, not the run's"** — the attribution clause stays `provisional:`; the health
   half is fact. Unchanged.
6. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` permanently for this
   campaign (re-reading them is forbidden by CAMPAIGN.md:32). The MRQA / HotpotQA ceilings used by arm T
   WERE re-read under this campaign's code (198531). Unchanged.

## Blockers / needs the owner
- **Nothing blocks and nothing is pending.** The campaign is closed with `expmon campaign standby`; the
  owner runs `expmon campaign disarm` whenever convenient (the wake may never touch the crontab).
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's usage
  limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`), and gripes
  `a95163a1`, `551e2846`, `dfeb99ba`, `2608fddf`, `ce8db7f9`, `4043073a`, `2a79f514`, `9a16487b`.
