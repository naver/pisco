# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-02 06:00 (condition: the six arm-L evals ended). Arm-L finetunes s42 / s43 COMPLETED 0:0 (324 / 324
steps, 20,782 rows); all six arm-L evals COMPLETED 0:0, healthy, paired against R; health verdicts recorded; the arm-L
gate-2 verdict waits for the finetune floor (K-ft). K-ft smoke verdicted. Launched 2 of 4: K-ft photos eval 194927 and
K-ft text eval 194928, both afterok the K-ft full run 194800. HEAD 573de02; `pisco/` and `scripts/` clean (read after
the last write); md5s unchanged since the 12-01 launches. No code edited. Deliverable `docs/stage2_rebuild.md` rewritten.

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
  arm L's gate-2 baseline: documents and photos `expQ/ft_mm_4b_1847{78,80}/eval/`, text (CML 4096)
  `expQ/freeze/ref_s4{2,3}/eval/`.
- Stage-2 runs K and W, health OK (1 epoch = 2,499 steps = 160,000 rows, seed 43, no NaN; loss = mean of the last 10
  logged losses, R2's same mean .880, its single last value .903; task shares at the collator's last print, 140,008 rows
  summed over 4 workers, document rows n 96,271, photo rows n 43,737):
  - K (control) — job 194577, 1-08:52:46: loss .892 (+1.3 % vs R2); document rows image AE .275 / text .501 / cont .050
    / desc .076 / find .098 (K's fallback shift +7.5 / −7.4 pt); photo rows within 0.3 pt of the mix.
  - W (window targets) — job 194579, 1-06:05:15: loss .881 (+0.0 %); document rows image AE + window .276 vs K .275,
    window .032 > 0, others within 0.3 pt of K; photo rows within 0.5 pt of K (text .502 vs .497, desc .149 vs .152,
    image AE .200 vs .202) and within 0.2 pt of the mix.
  - Share of document image-AE targets cut at 768 tokens (gate 1 reports it): K .227, S .226, W .227 of over-cap rows
    (6,008 / 11,444 / 6,027 rows); in W about half of those become windows (.032 of document rows).
- Arm-L finetunes, health OK — jobs 194795 (s42, homer-009) / 194796 (s43, homer-018), 8:00:36 / 8:00:35: 324 / 324
  steps = 20,782 rows = 1 epoch, 32 logged losses, no NaN; last-10 loss .344 / .347 (R .435 / .436 over 437 steps;
  lower loss consistent with the judged-wrong rows removed, not a quality read).
- Arm-L evals, health OK (1,500 rows each, a judge on every row, 0 unparseable, no "exceeds" error, documents 646,042
  slots = 107.7 per page) — jobs 194802 / 194803 (documents), 194829 / 194879 (photos), 194880 / 194881 (text, CML 4096).
  Judge accuracy, L − R per seed, n 1,500 paired questions, `paired_judge.py`, bootstrap 10,000:
  - documents: s42 .619 vs .610, +0.9 pt [−1.2, +2.9], McNemar 134 / 121, p .45; s43 .639 vs .615, +2.4 pt [+0.3,
    +4.5], 146 / 110, p .029.
  - photos: s42 +0.9 pt [−0.8, +2.6], p .36; s43 +0.6 pt [−1.1, +2.4], p .55 (guard held at both seeds).
  - text: s42 +0.7 pt [−1.1, +2.3], p .50; s43 +1.2 pt [−0.5, +3.0], p .20 (guard held at both seeds).
  - Arm L cannot PASS gate 2: the bar is +3 pt with the CI above 0 at BOTH seeds; s42 is +0.9.
- Plumbing (decides nothing): stage-2 smokes 194562-194565 (20 steps each; s/step K 45.0, S 42.2, W 46.3, P 50.4); arm-L
  label smoke 194767 (planted ≥ 49 / 50); arm-L finetune smoke 194794 (0 unexpected, loss .540 → .469, 85.9 s/step); K-ft
  smoke 194797 (0 unexpected, loss .605 → .560, ≈ 89 s/step, MaxRSS 21.0 GiB); W readout plumbing on R2 194780 (n 5,
  known positive +.108 [+.005, +.229]); W long-page set smoke 194778.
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
- provisional: S (transcription share) stage 2 — job 194578, 1-04:59:17, COMPLETED 0:0, 2,499 steps, no NaN, task
  shares within 1 pt (document image AE .525 − K's shift .075 = .450 vs .45; photo rows .201 / .503 / .049 / .148 /
  .100). Its loss is .795 = −9.7 % of R2's last-10 mean .880 but −11.7 % of the .90 the law quotes (outside the 10 %
  band, on the LOW side; known_issues.md last row). Lower loss is consistent with 2.25× the image-AE share; a relaunch of
  the same seeded recipe would reproduce it, so none. Gate 1 (recall on untrained pages) is the read of S's slots.
- provisional: arm L, both seeds pooled (n 3,000 paired documents questions): +1.6 pt [+0.2, +3.1], McNemar 280 / 231,
  p .034; photos +0.7 pt [−0.5, +2.0], p .26; text +0.9 pt [−0.3, +2.2], p .15 (stdlib pooling of the two
  `paired_judge.py` inputs, this wake). The prediction "L ties R within ±2 pt at both seeds" holds at s42, misses at s43
  (+2.4). Verdict after the finetune floor.
- P (fp32 trainable weights) stage 2 — job 194580, homer-020: step 2,311 / 2,499 (147,904 rows, .92 epoch) at 06:05,
  48 s/step → end ≈ 08:35 (12-02), ≈ 38.5 h of its `--time 43:45:00`. Last-10 loss .830 at checkpoint 2,250 (144,000
  rows).
- provisional: P's training loss is below K's on the same rows: P − K −.033 over 200 shared logs (0 to 128,000 rows),
  lower on 200 / 200, −.036 on the last 50. Training loss only; gate 1 decides.
- K-ft (the finetune floor, from K, s42) — job 194800, homer-007: step 99 / 437 (6,336 of 28,000 rows) at 06:05,
  89 s/step → end ≈ 14:30; config check 1 difference (start model), 0 unexpected. Its 3 evals chained: documents 194882,
  photos 194927, text 194928 (afterok 194800, ≈ 15:00-15:30).
- W's own gate-1 read — job 194801, homer-018: 4 of 8 passes written (W own / other, K own / other, W prompt, last
  window) + the last-window reference; ≈ 42 min per pass → ≈ 08:45-09:00.
- Gate-1 recall 194826 / 194827 / 194828 (dense100_heldout / dense100 + fresh R2 / docqa gold pages), PENDING afterok all
  four stage-2 runs → start when P ends (≈ 08:35); ≈ 13:00 / 13:00 / 00:00-02:00 (12-03).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | eta | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED 0:0, closed | 10:09 / 9:16 | — | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility: R2 / o_bf16 / reference recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | — | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED 0:0, closed | 24-26 min | 1,280 rows | — | `expQ/rebuild/<ARM>_smoke20`
- 194577 / 194578 / 194579 | K / S / W full stage 2 | COMPLETED 0:0, closed (health; S's loss band provisional) | 32:53 / 28:59 / 30:05 | 160,000 rows | — | `expQ/rebuild/{K,S,W}/model`
- 194580 | P full stage 2 | RUNNING homer-020, `--time 43:45:00` | 36:02 | 147,904 / 160,000 | ≈ 08:35 | `expQ/rebuild/P`, log `expQ/rebuild/pt_stage2_194580.out`
- 194767 / 194777 | L label smoke / full judge | COMPLETED 0:0, closed | 3:14 / 24:26 | 800 / 28,200 rows | — | `expQ/rebuild/labels/`, `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED 0:0, closed | 27:14 | 1,500 questions | — | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED 0:0, closed | 1:57:02 | 100 + 360 pages | — | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 / 194780 | W long-page smoke / set / readout plumbing | COMPLETED 0:0, closed | 0:56 / 2:29 / 19:32 | 5 / 100 / 5 pages | — | `eval_data/rebuild_long100`, `expQ/rebuild/recall/cued_lim5/`
- 194794 | L finetune smoke | COMPLETED 0:0, closed | 35:04 | 1,280 rows | — | `expQ/rebuild/ft_L_s42_smoke20`
- 194795 / 194796 | L s42 / s43 full finetune | COMPLETED 0:0, closed (health OK) | 8:00:36 / 8:00:35 | 20,782 rows | — | `expQ/rebuild/ft_L_s4{2,3}/model`
- 194802 / 194803 | L s42 / s43 documents eval | COMPLETED 0:0, closed (health OK) | 27:30 / 27:15 | 1,500 Q | — | `expQ/rebuild/ft_L_s4X/eval/mm_docqa_pisco_px1003520_mm_docqa_1500_1m.json`
- 194829 / 194879 | L s42 / s43 photos eval | COMPLETED 0:0, closed (health OK) | 18:11 / 18:00 | 1,500 Q | — | `…/eval/mm_docqa_pisco_px1003520_mm_naturalqa_1500.json`
- 194880 / 194881 | L s42 / s43 text eval (CML 4096) | COMPLETED 0:0, closed (health OK) | 17:07 / 16:30 | 1,500 Q | — | `…/eval/mm_docqa_pisco_px1003520_cml4096_text_mrqa_ood_1500.json`
- 194797 | K-ft smoke (`ft.sbatch K 42 20`) | COMPLETED 0:0, closed (plumbing) | 35:42 | 1,280 rows | — | `expQ/rebuild/ft_K_s42_smoke20`
- 194800 | K-ft full (`ft.sbatch K 42`) | RUNNING homer-007, `-p gpu -C gpu_a100 --time 13:40:00 --mem 36G` | 2:34 | 6,336 / 28,000 rows | ≈ 14:30 | `expQ/rebuild/ft_K_s42`, log `expQ/rebuild/ft_194800.out`
- 194882 / 194927 / 194928 | K-ft s42 documents / photos / text (CML 4096) eval | PENDING afterok 194800, `--time 1:26:00 / 0:55:00 / 0:52:00 --mem 8G / 8G / 15G` | — | 1,500 Q each | ≈ 15:00-15:30 | `expQ/rebuild/ft_K_s42/eval/`
- 194801 | W gate-1 read (`cued_recall.sbatch rebuild_long100`, 8 passes on W and K) | RUNNING homer-018, `--time 18:20:00 --mem 16G` | 3:10 | 100 pages × 8 passes (4 done) | ≈ 09:00 | `expQ/rebuild/recall/cued/`, log `expQ/rebuild/cued_194801.out`
- 194826 / 194827 / 194828 | gate-1 recall: dense100_heldout / dense100 (+ fresh R2) / docqa gold pages (120 per source), passes k / s / w / p / r2 | PENDING afterok 194577-194580, `--time 12:30:00 / 12:30:00 / 44:50:00 --mem 11G` | — | 5 × 100 / 5 × 100 / 5 × 360 pages | ≈ 13:00 / 13:00 / 00:00-02:00 (12-03) | `expQ/rebuild/recall/<arm>_<set>.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194720 / 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| L (cleaned labels) | all 6 cells read; cannot PASS (s42 +0.9 pt) | after the K-ft documents eval 194882: floor = \|K-ft − R s42\| per set (`paired_judge.py` R s42 vs K-ft); then `expmon note` the gate-2 verdict: not a pass at the +3-pt bar; whether it is PROMISING (p < .05, positive everywhere, guards held, under the bar) is read per seed: s42 p .45 → not promising per seed; pooled p .034 is reported, not a gate. Rewrite the arm-L table in `docs/stage2_rebuild.md` with the floor column |
| K-ft (finetune floor) | full run step 99 / 437; 3 evals chained | at its evals' end: health of each file, K-ft − R s42 per set = the floor for every gate-2 read |
| P (stage 2) | running, ≈ 08:35 | at its end: 2,499 steps, no NaN, loss within 10 % of R2 (.90; K .892 is its comparator), `expmon verdict` |
| W's own gate-1 read | running (194801), ≈ 09:00 | at its end: `python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued`; known positive (K, continuation, top window) own − other ≥ +10 pt with the CI above 0, else the readout decides nothing; W content gain − max(K wae, K cont) ≥ +3 pt, CI above 0 |
| gate-1 reads (S, P; W's guard) | chained (194826-194828), start after P | dense sets ≈ 13:00, docqa ≈ 01:00 (12-03): `python3 -I scripts/longdoc/recall_pair.py --ref <ref> --a <arm> --b k_<set>` for S, W, P vs K and K vs R2 (seed floor) per set; R2 read-to-read = `r2fresh_dense100` − `r2_dense100` (193565); recall by fifth of the page; gate-1 table in `docs/stage2_rebuild.md`. S and P need the docqa set too, so they decide only after 194828 |
| S-ft (gate 2) | only if S passes gate 1 | inside the 225 |

## Health evidence this wake (numbers, not adjectives)
- L finetunes: `expQ/rebuild/ft_L_s4{2,3}/checkpoint-324/trainer_state.json` (global_step 324 = max_steps, epoch 1.0, 32
  losses, no NaN); R's from `expQ/ft_mm_4b_1847{78,80}/checkpoint-437/trainer_state.json`.
- L evals: record count, `judge` on every row and `judge_unparseable` 0 read from each JSON; the 3 "exceed" string hits
  in the documents files are question text (ysmc0228_p5.jpg-1/2/3, "exceeding best weight"), not the eval's error.
- Pairing: `python3 -I scripts/paired_judge.py <R file> <L file> --names R L --boot 10000` per seed and set (its `diff`
  column is R − L; signs flipped above to L − R). Uncompressed decoder, same questions: documents .809
  (`expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520_mm_docqa_1500_1m.json`), photos .717 (451,584 px, the only base
  photos file), text .807 (`…base_px1003520_text_mrqa_ood_1500.json`).
- md5 at this wake's launches (unchanged since 12-01): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py
  9f241620, ft.sbatch 8f9eb8d6; git 573de02.
- `--time` / `--mem` of this wake's cells: photos L 194829 18:11 × 3 → 0:55:00, `--mem 8G` (largest photo MaxRSS
  2.7 GiB × 1.5); text L 194880 17:07 × 3 → 0:52:00, `--mem 15G` = L text 194881 MaxRSS 9.5 GiB × 1.5 (194881 ran under
  8G and completed; raised so the K-ft text cell is not cut). Argv read back from `.expmon/runs.jsonl`: 4 args each, the
  right set and env (`PX=1003520`; text also `CML=4096`).
- Verifier (VERIFY.md 03:00): baseline path typo fixed (`1847{78,80}`); W's photo rows corrected to "within 0.5 pt of
  K"; S's loss band kept provisional (−11.7 % of the law's .90); P − K kept provisional.
- P probe: a first probe this wake was labelled `--step 147904` but carried checkpoint 2,250's loss; re-recorded at
  `--step 144000` (`ckpt_step=2250`).
- Budget: `expmon campaign report`: **158.5 GPU-h of 225** over 39 runs at 06:07 (SLURM only). Projected: P ≈ 2.5,
  K-ft ≈ 8.4, W read ≈ 3, gate-1 recall ≈ 19, K-ft 3 evals ≈ 1.2, S-ft + 3 evals ≈ 12.5 if S passes → ≈ 205. 39 of 60
  cells.

## Blockers / needs the owner
None now. Expected owner questions (one each, when their gate reads): arm L's verdict at the end (a random-drop control
finetune, ≈ 14 GPU-h, is the only way to separate cleaner labels from fewer rows, and the law asks it only if L passes);
W or P passing gate 1 (their gate-2 finetunes are outside the 225).
