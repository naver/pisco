# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-02 03:00 (condition: stage-2 control K ended). Stage-2 runs K, S, W all COMPLETED 0:0 at 2,499 /
2,499 steps (160,000 rows, 1 epoch); health read and `expmon verdict closed` on each (numbers below). Launched 4 of 4,
all chained: arm-L photos s43 194879, arm-L text s42 / s43 194880 / 194881, K-ft documents 194882. HEAD 9a03093;
`pisco/`, `scripts/rebuild/` and the shared eval scripts clean, md5s unchanged since the 12-01 launches. No code edited.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A). Known positive
  `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded, 100 / 100 texts
  identical — job 193566; reference self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01, today − recorded +1.3 pt
  [−2.4, +5.2], 52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise).
- Pre-arm proof: stage-2 half job 193564 (`preflight_cpu_ok=1`, 40 / 40 unit tests, K / S / W / P configs differ from the
  recorded one only in the law's keys); finetune half job 194766 (40 / 40 tests, config check 0 unexpected for K 42,
  K 43, L 42, L 43, P 42).
- R re-run check PASSED (arm L's baseline): R s42 on `mm_docqa_1500_1m`, PX 1,003,520, today's md5s — job 194768:
  1,500 / 1,500 answers identical (bar ≥ 1,493), judge accuracy .610 = recorded, 0 unparseable. R's recorded files are
  arm L's gate-2 baseline: documents and photos `expQ/ft_mm_4b_18478{8,0}/eval/`, text (CML 4096) `expQ/freeze/ref_s4{2,3}/eval/`.
- Stage-2 runs, health OK (1 epoch = 2,499 steps = 160,000 rows, seed 43, no NaN; loss = mean of the last 10 logged
  losses, R2's same mean .880, its single last value .903; task shares at the collator's last print, 140,008 rows summed
  over 4 workers, document rows n 96,271, photo rows n 43,737):
  - K (control) — job 194577, 1-08:52:46: loss .892 (+1.3 % vs R2); document rows image AE .275 / text .501 / cont .050
    / desc .076 / find .098 (K's fallback shift +7.5 / −7.4 pt); photo rows within 0.3 pt of the mix.
  - S (transcription share) — job 194578, 1-04:59:17: loss .795 (−9.7 % vs R2's last-10 mean, inside the 10 % band;
    −11.7 % against the single value .90 the law quotes — lower loss consistent with 2.25× the image-AE share);
    document rows image AE .525 − K's shift .075 = .450 vs .45, text .250, cont .050, desc .076 (+ shift = .150), find
    .100; photo rows .201 / .503 / .049 / .148 / .100 — every share within 1 pt.
  - W (window targets) — job 194579, 1-06:05:15: loss .881 (+0.0 %); document rows image AE + window .276 vs K .275,
    window .032 > 0, others within 0.3 pt of K; photo rows within 0.1 pt of K.
  - Share of document image-AE targets cut at 768 tokens (gate 1 reports it): K .227, S .226, W .227 of over-cap rows
    (6,008 / 11,444 / 6,027 rows); in W about half of those become windows (.032 of document rows).
- Plumbing (decides nothing): stage-2 smokes 194562-194565 (20 steps each; s/step K 45.0, S 42.2, W 46.3, P 50.4); arm-L
  label smoke 194767 (planted ≥ 49 / 50); arm-L finetune smoke 194794 (0 unexpected, loss .540 → .469, 85.9 s/step); W
  readout plumbing on R2 194780 (n 5, known positive +.108 [+.005, +.229]); W long-page set smoke 194778.
- Arm-L cleaned finetune data — job 194777: judged 20,000 / 20,000 document + 8,000 / 8,000 photo rows, 0 unparseable,
  planted 50 / 50 × 4. Kept 14,468 / 20,000 document rows (docmatix 6,390 / 10,000, docvqa 6,017 / 7,000,
  infographic_vqa 1,553 / 2,000, chartqa 508 / 1,000) + 6,314 / 8,000 photo rows (vqav2 2,254 / 3,000, textvqa 2,042 /
  2,500, aokvqa 2,018 / 2,500) = 20,782 rows = 324 optimizer steps (R: 28,000 rows, 437 steps).
- Gate-1 references — job 194769: `ref_heldout.json` 100 / 100, `ref_docqa.json` 360 / 360 gold pages (120 per source),
  0 empty; with `ref_dense100.json` (193567) every gate-1 set has its reference. W long-page set — job 194779: 100
  untrained pdfa pages, 1,538 / 1,744 / 4,442 tokens (min / median / max) → `eval_data/rebuild_long100`.
- Owner decisions: budget 225 GPU-h and arm L's refusal rule (`L_KEEP_GOLD_REFUSAL=1`) — REQUEST 2026-12-01 19:30, in
  CAMPAIGN.md "Budget" and the arm-L row; usage-limit question closed, nothing to move — REQUEST 2026-12-01 22:01, ledger
  note of the 22:30 wake.

**Open, and running**
- P (fp32 trainable weights) stage 2 — job 194580, homer-020: step 2,088 / 2,499 (133,632 rows, .84 epoch) at 03:05;
  48 s/step → end ≈ 08:35 (12-02), inside its `--time 43:45:00` (≈ 38.5 h used at the end).
- provisional: P's training loss is below K's on the same rows: P − K −.033 over 200 shared logs (0 to 128,000 rows),
  lower on 200 / 200, −.036 on the last 50. Training loss only; gate 1 decides.
- Arm-L full finetunes (from R2, 20,782 rows = 324 steps): s42 194795 homer-009, s43 194796 homer-018 — step 238 / 324
  (15,232 rows) at 03:05, 87-88 s/step → end ≈ 05:10.
- K-ft (finetune floor) smoke 194797 RUNNING homer-007 since 02:57 → K-ft full 194800 (afterok; 28,000 rows = 437 steps,
  ≈ 11 h → end ≈ 15:00).
- W's own gate-1 read 194801 RUNNING homer-018 since 02:57 (100 long pages × 8 passes, ≈ 6 h → ≈ 09:00).
- Chained, pending: arm-L evals documents s42 / s43 194802 / 194803, photos s42 / s43 194829 / 194879, text s42 / s43
  194880 / 194881 (afterok the L finetunes, ≈ 05:10-06:40); K-ft documents eval 194882 (afterok 194800); gate-1 recall
  194826 / 194827 / 194828 (afterok all four stage-2 runs, so they start when P ends ≈ 08:35).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 / 194578 / 194579 | K / S / W full stage 2 | COMPLETED 0:0, closed (health OK) | 32:53 / 28:59 / 30:05 | 160,000 rows | — | `expQ/rebuild/{K,S,W}/model`
- 194580 | P full stage 2 | RUNNING homer-020, `--time 43:45:00` | 33:00 | 133,632 / 160,000 | ≈ 08:35 | `expQ/rebuild/P`, log `expQ/rebuild/pt_stage2_194580.out`
- 194767 / 194777 | L label smoke / full judge | COMPLETED 0:0, closed | 3:14 / 24:26 | 800 / 28,200 rows | — | `expQ/rebuild/labels/`, `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED 0:0, closed | 1:57:02 | 100 + 360 pages | — | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 / 194780 | W long-page smoke / set / readout plumbing | COMPLETED 0:0, closed | 0:56 / 2:29 / 19:32 | 5 / 100 / 5 pages | — | `eval_data/rebuild_long100`, `expQ/rebuild/recall/cued_lim5/`
- 194794 | L finetune smoke | COMPLETED 0:0, closed | 35:04 | 1,280 rows | — | `expQ/rebuild/ft_L_s42_smoke20`
- 194795 / 194796 | L s42 / s43 full finetune | RUNNING homer-009 / homer-018, `--time 13:00:00 --mem 36G` | 5:56 | 15,232 / 20,782 rows | ≈ 05:10 | `expQ/rebuild/ft_L_s4{2,3}`, logs `expQ/rebuild/ft_19479{5,6}.out`
- 194797 | K-ft smoke (`ft.sbatch K 42 20`) | RUNNING homer-007, `--time 1:10:00` | 0:08 | 20 steps | ≈ 03:35 | `expQ/rebuild/ft_K_s42_smoke20`
- 194800 | K-ft full (`ft.sbatch K 42`) | PENDING afterok 194797, `-p gpu -C gpu_a100 --time 13:40:00 --mem 36G` | — | 28,000 rows = 437 steps | ≈ 15:00 | `expQ/rebuild/ft_K_s42`
- 194801 | W gate-1 read (`cued_recall.sbatch rebuild_long100`, 8 passes on W and K) | RUNNING homer-018, `--time 18:20:00 --mem 16G` | 0:08 | 100 pages × 8 passes | ≈ 09:00 | `expQ/rebuild/recall/cued/`, log `expQ/rebuild/cued_194801.out`
- 194802 / 194803 | L s42 / s43 documents eval | PENDING afterok 194795 / 194796, `--time 1:26:00 --mem 8G` | — | 1,500 Q | ≈ 05:40 | `expQ/rebuild/ft_L_s4X/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json`
- 194829 / 194879 | L s42 / s43 photos eval (`mm_naturalqa_1500`) | PENDING afterok 194795 / 194796, `--time 0:57:00 --mem 8G` | — | 1,500 Q | ≈ 05:30 | `…/eval/mm_docqa_pisco_px1003520_mm_naturalqa_1500.json`
- 194880 / 194881 | L s42 / s43 text eval (`text_mrqa_ood_1500`, `CML=4096`) | PENDING afterok 194795 / 194796, `--time 0:51:00 --mem 8G` | — | 1,500 Q | ≈ 05:30 | `…/eval/mm_docqa_pisco_px1003520_cml4096_text_mrqa_ood_1500.json`
- 194882 | K-ft s42 documents eval | PENDING afterok 194800, `--time 1:26:00 --mem 8G` | — | 1,500 Q | ≈ 15:30 | `expQ/rebuild/ft_K_s42/eval/`
- 194826 / 194827 / 194828 | gate-1 recall: dense100_heldout / dense100 (+ fresh R2) / docqa gold pages (120 per source), passes k / s / w / p / r2 | PENDING afterok 194577-194580, `--time 12:30:00 / 12:30:00 / 44:50:00 --mem 11G` | — | 5 × 100 / 5 × 100 / 5 × 360 pages | ≈ 13:00 / 13:00 / 00:00 (12-03) | `expQ/rebuild/recall/<arm>_<set>.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (stage 2) | running, ≈ 08:35 | at its end: 2,499 steps, loss within 10 % of R2's last-10 mean .880 (K .892 is its comparator), `expmon verdict` |
| gate-1 reads (S, P; W's guard) | chained (194826-194828), start after P | at their end: `python3 -I scripts/longdoc/recall_pair.py --ref <ref> --a <arm> --b k_<set>` for S, W, P vs K and K vs R2 (seed floor) per set; R2 read-to-read = `r2fresh_dense100` − `r2_dense100` (193565); recall by fifth of the page; gate-1 table in `docs/stage2_rebuild.md` |
| L (cleaned labels) | finetunes at step 238 / 324; all 6 evals chained | NEXT wake (L evals done ≈ 06:40): health of each file (1,500 rows, judge on every row, 0 unparseable), `paired_judge.py` L s4X − R s4X per set; gate 2 needs the K-ft floor too (K-ft − R s42), so L is decided after the K-ft evals |
| K-ft (finetune floor) | smoke running, full chained, documents eval chained | NEXT wake: K-ft photos (`--time 0:57:00`) + text (`CML=4096`, `--time 0:51:00`) evals, `--mem 8G`, afterok 194800 |
| W's own gate-1 read | running (194801), ≈ 09:00 | at its end: `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued`; known positive (K, continuation, top window) own − other ≥ +10 pt with the CI above 0, else the readout decides nothing |
| S-ft (gate 2) | only if S passes gate 1 | inside the 225 |

## Health evidence this wake (numbers, not adjectives)
- Stage-2 loss and steps read from `expQ/rebuild/{K,S,W}/checkpoint-2499/trainer_state.json` (249 logged losses each)
  and R2's `expQ/archq3/pt_mm_5M_spread/checkpoint-2499/trainer_state.json`. Task shares parsed from
  `expQ/rebuild/pt_stage2_1945{77,78,79}.out`, each worker's highest-`rows` print (35,002 per worker; 160,000 / 4 =
  40,000 rows per worker never reaches the next 5,000-row print, so 140,008 rows is the last print).
- md5 at launch (unchanged since 12-01): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py
  02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, ft.sbatch
  8f9eb8d6; git 9a03093.
- `--time` of this wake's cells: photos 191531 18:59 × 3 → 0:57:00; text 191661 16:55 × 3 → 0:51:00 (env `CML=4096
  PX=1003520`, as 191661 / the R text files); documents 194768 27:14 × 3 → 1:26:00. `--mem 8G` = largest MaxRSS
  4.1 GiB (191531) × 1.5 rounded up. Argv read back from `.expmon/runs.jsonl`: 4 args each, the right set and env.
- Verifier (VERIFY.md): the 22:01 owner decision is now cited to the 22:30 wake's ledger note; wiring and over-cap shares
  re-read at the final print and recorded as probes on 194577-194579 (@160000); P − K re-read at 200 logs (probe on 194580).
- Code review (CODEREVIEW.md 2026-12-01 19:00): both suggestions were applied in the 19:30 wake (`cued_recall.sbatch`
  `--mem 16G`, `cued_pair.py` empty guard); 194801 runs with them.
- Brief "SPEED" line (usage limit held the loop 15.5 h): does not apply now — the owner closed that question on
  2026-12-01 22:01 (login 51 set as fallback); wakes stay rare (`wake-when`).
- Budget: sacct over every attempt of the 37 campaign jobs: **144.8 GPU-h of 225** at 03:10. Projected: P ≈ 5.5, L
  finetunes ≈ 4.2, K-ft smoke + full ≈ 11.5, gate-1 recall ≈ 19, W read ≈ 6, L evals ≈ 2.4, K-ft 3 evals ≈ 1.2, S-ft +
  3 evals ≈ 12.5 if S passes → ≈ 207. 37 of 60 cells.

## Blockers / needs the owner
None.
