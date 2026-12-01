# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-01 22:30 (gate, request). Executed the owner's REQUEST (two blocks, 22:01): BLOCKED.md question 3
(the login's usage limit) is CLOSED — owner: "51 is fine now. close"; login 28 reset, login 51 signed in on NCP and set
as the fallback, so nothing to move. REQUEST and BLOCKED.md deleted (no question left open). Launched 4 of 4, all
chained: the three gate-1 recall jobs 194826 / 194827 / 194828 (afterok all four stage-2 runs) and arm-L s42 photos
eval 194829 (afterok 194795). HEAD 789440d; `pisco/` and `scripts/rebuild/` clean. No code edited.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A). Known positive
  `expQ/slotcheck/o_bf16/model` page word recall .921 on `slotcheck_dense100` (n 100 pages) = recorded, 100 / 100 texts
  identical — job 193566; reference self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01, today − recorded +1.3 pt
  [−2.4, +5.2], 52 / 45 pages, sign p .54, n 100 — job 193565 (readout noise).
- Pre-arm proof, stage-2 half: job 193564, `RESULT preflight_cpu_ok=1`, 40 / 40 unit tests, K / S / W / P configs differ
  from the recorded one only in the law's keys.
- Pre-arm proof, finetune half: job 194766 COMPLETED 0:0 9:16 on git 6a59c04 (`ft.sbatch` 8f9eb8d6), 40 / 40 unit
  tests, config check 0 unexpected for stage-2 K / S / W / P and finetunes K 42, K 43, L 42, L 43, P 42.
- R re-run check PASSED (arm L's baseline): R s42 on `mm_docqa_1500_1m`, PX 1,003,520, today's md5s — job 194768:
  1,500 / 1,500 answers identical (bar ≥ 1,493), judge accuracy .610 = recorded, 0 unparseable. R's recorded eval files
  are the gate-2 baseline of arm L: documents and photos in `expQ/ft_mm_4b_18478{8,0}/eval/`, text (CML 4096) in
  `expQ/freeze/ref_s4{2,3}/eval/`.
- Stage-2 smokes (20 steps = 1,280 of 160,000 rows each, seed 43; plumbing) — jobs 194562-194565: config check 0
  unexpected in all four; loss falls step 10 → 20 (K 2.104 → 1.709, S 2.387 → 2.011, W 2.064 → 1.681, P 2.249 →
  1.850); s/step K 45.0, S 42.2, W 46.3, P 50.4.
- Arm-L label smoke (first 300 rows per set; plumbing) — job 194767: 0 unparseable, planted 50 / 50, 50 / 50, 50 / 50,
  49 / 50 (bar 48).
- Arm-L cleaned finetune data — job 194777 COMPLETED 0:0 24:26: judged 20,000 / 20,000 document rows + 8,000 / 8,000
  photo rows, 0 unparseable; planted right 50 / 50 + 50 / 50, swapped wrong 50 / 50 + 50 / 50. Kept 14,468 / 20,000
  document rows (docmatix 6,390 / 10,000, docvqa 6,017 / 7,000, infographic_vqa 1,553 / 2,000, chartqa 508 / 1,000) and
  6,314 / 8,000 photo rows (vqav2 2,254 / 3,000, textvqa 2,042 / 2,500, aokvqa 2,018 / 2,500). L trains on 20,782 rows
  = 324 optimizer steps vs R's 28,000 rows / 437 steps.
- Arm-L finetune smoke (20 steps = 1,280 of 20,782 rows; plumbing) — job 194794: config check 0 unexpected; loss .540 →
  .469 (step 10 → 20); 85.9 s/step; 324 steps per epoch.
- Gate-1 references (uncompressed Qwen3.5-4B transcription) — job 194769: `ref_heldout.json` 100 / 100 pages,
  `ref_docqa.json` 360 / 360 gold pages (120 each infovqa / mpdocvqa / slidevqa), 0 empty. With `ref_dense100.json`
  (193567) every gate-1 set has its reference.
- Arm-W long-page set — job 194779: 100 untrained pdfa pages, one per docid, 1,538 / 1,744 / 4,442 tokens (min /
  median / max) → `eval_data/rebuild_long100`. Smoke (5 pages) — job 194778.
- Arm-W readout plumbing on R2 (5 pages × 8 passes; decides nothing) — job 194780: stride 8 in all 8 files; W-prompt
  and K-prompt passes on one model give identical texts (built-in null); n 5: known-positive control (continuation, top
  window) +.108 [+.005, +.229]. 26.8 s per rebuild.
- Owner decisions: budget 225 GPU-h; arm L drops a refusal label only when the gold is NOT itself a refusal
  (`L_KEEP_GOLD_REFUSAL=1`) — REQUEST 2026-12-01 19:30. Usage-limit question closed, nothing to move — REQUEST
  2026-12-01 22:01.

**Open, and running**
- Four full stage-2 runs (160,000 rows = 2,499 steps = 1 epoch, seed 43, one A100 each, started 2026-11-30 18:04).
  At 22:35 (tqdm): K 136,320 rows (.85 epoch), S 157,184 (.98), W 151,360 (.95), P 112,128 (.70). Mean of the last 10
  logged losses: K .923, S .807, W .896, P .824 (R2's final .90; arms train different task mixes, so only K vs P
  compare). tqdm ends ≈ S 23:05, W 00:10, K 02:45, P 09:50 (12-02); P's `--time` ends 12-02 13:49.
- provisional: wiring check (CAMPAIGN.md "Health per arm") still holds at the latest prints (summed over 4 workers;
  `image_ae_over_cap` excluded, it is a side counter): K at 120,008 rows, n 82,449 document rows: image AE .275 / text
  .501 / continuation .049 / desc .076 / find .099; S at 140,008 rows (n 96,271): image AE .525 (− K's shift .075 =
  .450 vs .45) / text .250 / cont .050 / desc .076 / find .100; W at 140,008 rows (n 96,271): image AE + window .276 vs
  K .275, window .032. The 1-pt bar is read on the last print (≈ 160,000 rows).
- provisional: share of document image-AE targets cut at 768 tokens (gate 1 reports it): K .227, S .226, W .227 (same
  prints; in W, half of these become windows: .032 / .276 = .116 of AE rows).
- provisional: P (fp32 trainable weights) has a lower training loss than K on the same rows: P − K −.032 over 153
  shared logs (0 to 97,920 rows). Training loss only; gate 1 decides.
- Arm-L full finetunes (20,782 rows = 324 steps, 1 epoch, from R2): s42 194795 homer-009 and s43 194796 homer-018,
  step 55 of 324 (3,520 rows) at 22:31, 86.3 / 85.0 s/step → end ≈ 04:58 / 04:52 (12-02).
- Chained, pending: K-ft smoke 194797 → K-ft full 194800 (afterok K); W gate-1 read 194801 (afterok K + W); L
  documents evals 194802 / 194803 and L s42 photos eval 194829 (afterok L finetunes); gate-1 recall 194826 / 194827 /
  194828 (afterok all four stage-2 runs).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 | K full | RUNNING homer-007, `--time 39:05:00 --mem 54G` | 28:31 | 136,320 / 160,000 | ≈ 02:45 | `expQ/rebuild/K`, log `expQ/rebuild/pt_stage2_194577.out`
- 194578 | S full | RUNNING homer-019, `--time 36:40:00` | 28:31 | 157,184 / 160,000 | ≈ 23:05 | `expQ/rebuild/S`
- 194579 | W full | RUNNING homer-019, `--time 40:15:00` | 28:31 | 151,360 / 160,000 | ≈ 00:10 | `expQ/rebuild/W`
- 194580 | P full | RUNNING homer-020, `--time 43:45:00` | 28:31 | 112,128 / 160,000 | ≈ 09:50 | `expQ/rebuild/P`
- 194767 / 194777 | L label smoke / full judge | COMPLETED 0:0, closed | 3:14 / 24:26 | 800 / 28,200 rows | — | `expQ/rebuild/labels/`, `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED 0:0, closed | 1:57:02 | 100 + 360 pages | — | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 | W long-page set smoke / full | COMPLETED 0:0, closed | 0:56 / 2:29 | 5 / 100 pages | — | `eval_data/rebuild_long100{_smoke,}`
- 194780 | W readout plumbing on R2 | COMPLETED 0:0, closed | 19:32 | 5 pages × 8 passes | — | `expQ/rebuild/recall/cued_lim5/`
- 194794 | L finetune smoke | COMPLETED 0:0, closed | 35:04 | 1,280 rows | — | `expQ/rebuild/ft_L_s42_smoke20`
- 194795 / 194796 | L s42 / L s43 full | RUNNING homer-009 / homer-018, `--time 13:00:00 --mem 36G` | 1:26 | step 55 of 324 | ≈ 04:58 / 04:52 | `expQ/rebuild/ft_L_s4{2,3}`, logs `expQ/rebuild/ft_19479{5,6}.out`
- 194797 | K-ft smoke (`ft.sbatch K 42 20`) | PENDING afterok 194577, `--time 1:10:00 --mem 36G` | — | 20 steps | ≈ 03:30 | `expQ/rebuild/ft_K_s42_smoke20`
- 194800 | K-ft full (`ft.sbatch K 42`) | PENDING afterok 194797, `-p gpu -C gpu_a100 --time 13:40:00 --mem 36G` | — | 28,000 rows = 437 steps | ≈ 14:00 (12-02) | `expQ/rebuild/ft_K_s42`
- 194801 | W gate-1 read (`cued_recall.sbatch rebuild_long100`, 8 passes on W and K) | PENDING afterok 194577 + 194579, `--time 18:20:00 --mem 16G` | — | 100 pages × 8 passes | ≈ 09:00 (12-02) | `expQ/rebuild/recall/cued/`
- 194802 / 194803 | L s42 / s43 documents eval (PX 1003520) | PENDING afterok 194795 / 194796, `--time 1:26:00 --mem 8G` | — | 1,500 questions | ≈ 05:30 | `expQ/rebuild/ft_L_s4{2,3}/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json`
- 194829 | L s42 photos eval (`mm_naturalqa_1500`, PX 1003520) | PENDING afterok 194795, `--time 0:57:00 --mem 8G` | — | 1,500 questions | ≈ 05:30 | `expQ/rebuild/ft_L_s42/eval/mm_docqa_pisco_px1003520_mm_naturalqa_1500.json`
- 194826 | gate-1 recall, `slotcheck_dense100_heldout` (passes k / s / w / p / r2 `_heldout`) | PENDING afterok 194577-194580, gpu-be excl. homer-[005-009], `--time 12:30:00 --mem 11G` | — | 5 × 100 pages | ≈ 13:30 (12-02) | `expQ/rebuild/recall/<arm>_heldout.json`, log `expQ/rebuild/recall_194826.out`
- 194827 | gate-1 recall, `slotcheck_dense100` (k / s / w / p `_dense100`, `r2fresh_dense100`) | same | — | 5 × 100 pages | ≈ 13:30 | `expQ/rebuild/recall/<arm>_dense100.json`
- 194828 | gate-1 recall, `mm_docqa_1500_1m` gold pages, 120 per source (k / s / w / p / r2 `_docqa`) | same, `--time 44:50:00` | — | 5 × 360 pages | ≈ 00:00 (12-03) | `expQ/rebuild/recall/<arm>_docqa.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| K / S / W / P (stage 2) | running, wiring OK | at each end: 2,499 steps, final loss within 10 % of R2's .90 (K, P comparable; S, W against their own mixes), the 1-pt task-share bar on the last print beside K's; then `expmon verdict` each |
| gate-1 reads (S, P; W's guard) | chained (194826-194828) | at their end: `python3 -I scripts/longdoc/recall_pair.py --ref <ref> --a <arm> --b k_<set>` for S, W, P vs K and K vs R2 (seed floor) per set; R2 read-to-read = `r2fresh_dense100` − `r2_dense100` (193565); recall by fifth of the page; write gate-1 table in `docs/stage2_rebuild.md` |
| L (cleaned labels) | finetunes running; documents s42 / s43 and photos s42 evals chained | NEXT wake: photos s43 (`--time 0:57:00`), text s42 / s43 (`text_mrqa_ood_1500`, `--env CML=4096 PX=1003520`, `--time 0:51:00` = 191661 16:55 × 3), `--mem 8G`, afterok 194795 / 194796. Then `paired_judge.py` L s4X − R s4X per set; gate 2 also needs the K-ft floor |
| K-ft (finetune floor) | smoke + full chained | the 4th submission of the NEXT wake: K-ft documents eval afterok 194800; photos + text the wake after |
| W's own gate-1 read | chained (194801) | at its end: `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued`; known positive (K, continuation, top window) own − other must be ≥ +10 pt with the CI above 0, else the readout decides nothing |
| S-ft (gate 2) | only if S passes gate 1 | inside the 225 |

## Health evidence this wake (numbers, not adjectives)
- md5 at launch: eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py 9f241620, recall.sbatch 7a5109fc,
  recall_pair.py ea4a6bcd; git 789440d.
- `--time` of this wake's cells: dense recall jobs = 49:35 per 100-page pass (193565, both attempts; its clean attempt
  was 39:34) × 5 passes + 5-page plumbing ≈ 4.2 h × 3 → 12:30:00; docqa = 49:35 × 3.6 × 5 + plumbing ≈ 14.9 h × 3 →
  44:50:00 (upper bound: docqa pages average 205 words); photos eval = 191531 18:59 × 3 → 0:57:00. `--mem`: recall 11G
  (194769 MaxRSS 7.1 GiB × 1.5; PISCO passes 4.9-5.6 GiB in 193565 / 193566), photos eval 8G (191531 4.1 GiB × 1.5).
  gpu-be and gpu both allow 15 days.
- Argv read back from `.expmon/runs.jsonl`: 194826 / 194827 / 194828 each 5 passes, R2's pass ends with its set
  (`…/pt_mm_5M_spread/model:slotcheck_dense100_heldout`, `…:slotcheck_dense100`, `…:mm_docqa_1500_1m:120`); the
  first dry-run had lost the R2 suffix to a zsh modifier (`$R2:s…`), fixed with braces (known_issues.md row added).
- Code review (CODEREVIEW.md, 2026-12-01 19:00): both suggestions were applied in the 19:30 wake (`cued_recall.sbatch`
  `--mem 16G`, `cued_pair.py` empty-pairing guard); 194780 and 194801 run with them.
- Verifier (VERIFY.md): both provisional lines (wiring shares, P − K loss) were consistent with the logs; the wiring
  shares are now re-read at 120,008 / 140,008 rows and recorded as probes on 194577-194579.
- Budget: sacct over every attempt of the 33 campaign jobs: **124.6 GPU-h of 225** at 22:40. Projected: stage 2 ≈ 17.5
  more, L finetunes ≈ 15.5 more, gate-1 recall ≈ 19 (5 models × 560 pages × ≈ 24 s), W read ≈ 6, K-ft smoke + full +
  3 evals ≈ 12.7, L 6 evals ≈ 2.4, S-ft + 3 evals ≈ 12.5 if S passes → ≈ 210. 33 of 60 cells.

## Blockers / needs the owner
None. BLOCKED.md deleted: its only open question (usage limit) was closed by the owner on 2026-12-01 22:01.
