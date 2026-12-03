# STATE — campaign rebuild   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-04 06:00 (full). Read arm P's seed-43 repeat once at the gate-2 bar: **no pass** (documents +2.1 pt,
bar +3). All six evals and both finetunes healthy; verdicts, probes, ledger note, `docs/stage2_rebuild.md` and the
display page updated. Every arm is now read. BLOCKED.md holds the end-of-campaign question (checkpoint 4: P's
verdict). NEXT `waiting-owner`.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate PASSED by owner decision (REQUEST 2026-11-30 17:10, option A), not by the law's bar: overfit model
  page word recall .921 on `slotcheck_dense100` (n 100 pages, 100 / 100 texts identical) — job 193566; reference
  self-pair 1.000 — job 193567; R2 .715 vs bar .702 ± .01 — job 193565, missed by .003. A fresh R2 read on another
  node matched 193565 on 100 / 100 pages (job 194827, read-to-read 0.0).
- Pre-arm proof: jobs 193564 / 194766 (40 / 40 unit tests, 0 unexpected config differences for every arm).
- R re-run check PASSED: R s42 documents, 1,500 / 1,500 answers identical, judge .610 — job 194768.
- Gate 1, page word recall, change − K, paired per page (8 tokens per slot; all models of a set in one job):
  - held-out dense pages, n 100 — job 194826: K .691, S .714 (+2.3 pt [−2.5, +6.9]), W .708 (+1.7 [−2.3, +5.6]),
    P .777 (+8.6 [+4.9, +12.7], sign p .0003), R2 .689; seed floor |K − R2| 0.1 pt.
  - dense100, n 100 — job 194827: K .732, S .712 (−1.9 [−6.0, +2.2]), W .691 (−4.0 [−7.4, −0.5]), P .791 (+5.9
    [+2.9, +8.8]), fresh R2 .715; floor 1.7 pt.
  - eval gold pages, n 360 — job 194828: K .683, S .698 (+1.6 [−0.6, +3.7] p .12), W .676 (−0.6 [−2.7, +1.3]), P .697
    (+1.5 [−1.0, +3.9] p .038).
- provisional: eval-page seed floor |K − R2| = 1.9 pt [−0.3, +4.0], sign p .14, R2 .664, n 360 — job 194828. S's and
  P's eval-page gains are inside it. One seed pair, CI crosses 0.
- Arm W closed — verdict on job 194579: bottom-window content gain W − K −0.6 pt [−3.5, +2.2], sign p .62, n 100 long
  pages (job 194801; known positive +14.8 pt [+11.2, +18.4] OK); guard broken on dense100 (−4.0 pt, floor 1.7).
- Arm S closed at gate 1 (owner ruling 2026-12-03 17:56) — verdict on job 194578: held-out dense +2.3 pt (n 100, job
  194826), eval pages +1.6 (n 360, inside the 1.9 floor, job 194828); no S finetune. Stage-2 last-10 loss .795, below
  the band, accepted by the owner as S's task mix.
- Arm L closed, no pass, no repeat (owner ruling 2026-12-03 17:56) — verdicts on jobs 194795 / 194796: documents
  L − R s42 +0.9 pt [−1.2, +2.9] p .45 (job 194802), s43 +2.4 [+0.3, +4.5] p .029 (194803), n 1,500 each; guards held.
- Stage-2 runs, 2,499 / 2,499 steps = 160,000 rows = 1 epoch, seed 43, no NaN; last-10 loss K .892 (194577), W .881
  (194579), P .840 (194580), S .795 (194578).
- Finetune floor = |K-ft − R| per set, judge accuracy, n 1,500 paired questions per set:
  - seed 42 (K-ft 194800, 28,000 rows, last-10 loss .420): documents +0.6 pt [−1.5, +2.7] p .63 — job 194882;
    photos −1.5 [−3.3, +0.3] p .12 — job 194927; text +0.4 [−1.2, +2.1] p .69 — job 194928.
  - seed 43 (K-ft 195193, 437 / 437 steps = 28,000 rows, no NaN, config check 1 difference 0 unexpected, last-10 loss
    .423): documents .624 vs R s43 .615, +0.9 pt [−1.2, +3.0] p .41 — job 195195; photos .652 vs .685, **−3.3 pt
    [−5.1, −1.4] p .001** — job 195298; text .714 vs .724 (R s43 file `expQ/freeze/ref_s43/eval/`), −1.0 [−2.7, +0.7]
    p .27 — job 195299.
- **Arm P (fp32 trainable weights), gate 2 — pass at finetune seed 42, NO PASS at the seed-43 repeat** (read once,
  2026-12-04 06:00). P-ft − K-ft judge accuracy, n 1,500 paired questions per set, same md5s at both seeds:
  - seed 42: documents .649 vs .616, +3.3 pt [+1.2, +5.3], McNemar 156 / 107, p .003 — job 194990; photos +2.2 [+0.5,
    +3.9] p .017 — job 194991; text −0.5 [−2.2, +1.1] p .59 — job 195047.
  - seed 43: documents .645 vs .624, **+2.1 pt [+0.1, +4.2]**, McNemar 140 / 108, p .049 — job 195194 (under the +3
    bar; CI low end under the 0.6 / 0.9 floor); photos .679 vs .652, +2.7 [+0.9, +4.4] p .003 — job 195296; text .719
    vs .714, +0.5 [−1.3, +2.2] p .65 — job 195297. Per source documents: infovqa +1.8, mpdocvqa 0.0, slidevqa +4.6
    [+1.4, +7.6] p .004.
  - Uncompressed decoder on the same questions: documents .809, photos .717, text .807.
  - Verdict `best` on 194580 / 194989 (best arm of the campaign, adoption = the owner's checkpoint 4); `closed` on the
    s43 finetune 195192 with the read.
- P-ft health: s42 job 194989 — 437 / 437 steps = 28,000 rows, no NaN, last-10 loss .392 (K-ft s42 .420); s43 job
  195192 — 437 / 437 steps = 28,000 rows, no NaN, config check 3 differences 0 unexpected, 10:59 h, last-10 loss .400
  (K-ft s43 .423), final eval loss .338 (K-ft s43 .361).
- provisional: P-ft smoke, plumbing only — job 194988: 20 steps = 1,280 rows, config check 4 differences 0 unexpected,
  loss flat (.515 → .519); the lr-decay explanation is untested; both full runs fell (.575 → .392, .592 → .400).
- provisional (context, a metric this wake designed, no known positive, decides nothing): per-question mean of the two
  seeds' P-ft − K-ft, n 1,500: documents +2.7 pt [+1.2, +4.3], photos +2.4 [+1.1, +3.8], text 0.0 [−1.3, +1.3]
  (jobs 194990 / 195194, 194991 / 195296, 195047 / 195297).
- Predictions marked in CAMPAIGN.md: S wrong, W wrong on both halves, P wrong at gate 1 and at gate 2 (both seeds),
  L held at s42 / missed at s43.

**Open, and running**
- Nothing runs. One owner decision left: checkpoint (4), P's verdict (BLOCKED.md: A close as "consistent with a gain"
  + candidate hand-off to the pisco chats, recommended; B adopt; C close with no hand-off; all 0 GPU-h).

## Owned jobs (jobid | arm | state | elapsed | rows / pages | note)
- 193554 | unit tests | FAILED rc 1, closed | 3:10 | — | superseded by 193564
- 193564 / 194766 | preflight (CPU) | COMPLETED, closed | 10:09 / 9:16 | — | stage-2 half / finetune half
- 193565 / 193566 / 193567 | feasibility recall, dense100 | COMPLETED, closed | 49:35 / 55:54 / 37:08 | 100 pages | `expQ/rebuild/recall/`
- 194562-194565 | K / S / W / P smoke | COMPLETED, closed | 24-26 min | 1,280 rows | `expQ/rebuild/<ARM>_smoke20`
- 194577 / 194578 / 194579 | K / S / W stage 2 | COMPLETED 0:0, closed | 32:53 / 28:59 / 30:05 h | 160,000 rows | `expQ/rebuild/{K,S,W}/model`
- 194580 | P stage 2 | COMPLETED 0:0, **best** | 38:30 h | 160,000 rows | `expQ/rebuild/P/model`
- 194767 / 194777 | L label smoke / judge | COMPLETED, closed | 3:14 / 24:26 | 800 / 28,200 rows | `data/rebuild_ft_clean_*`
- 194768 | R re-run check | COMPLETED, closed | 27:14 | 1,500 Q | `expQ/rebuild/R_s42_rerun/eval/`
- 194769 | gate-1 references | COMPLETED, closed | 1:57:02 | 100 + 360 pages | `expQ/rebuild/recall/ref_{heldout,docqa}.json`
- 194778 / 194779 / 194780 | W long-page smoke / set / readout plumbing | COMPLETED, closed | 0:56 / 2:29 / 19:32 | 5 / 100 / 5 pages | `eval_data/rebuild_long100`
- 194794 / 194797 / 194988 | L / K / P finetune smokes | COMPLETED, closed | 35:04 / 35:42 / 35:33 | 1,280 rows | plumbing
- 194795 / 194796 | L s42 / s43 finetune | COMPLETED, closed | 8:00 h each | 20,782 rows | `expQ/rebuild/ft_L_s4{2,3}/model`
- 194802 / 194803, 194829 / 194879, 194880 / 194881 | L documents / photos / text evals | COMPLETED, closed | 16-28 min | 1,500 Q each | `expQ/rebuild/ft_L_s4X/eval/`
- 194800 / 195193 | K-ft s42 / s43 finetune | COMPLETED 0:0, closed | 10:57 / 10:58 h | 28,000 rows | `expQ/rebuild/ft_K_s4{2,3}/model`
- 194882 / 194927 / 194928 | K-ft s42 documents / photos / text evals | COMPLETED 0:0, closed | 28:17 / 18:49 / 16:37 | 1,500 Q each | `expQ/rebuild/ft_K_s42/eval/`
- 195195 / 195298 / 195299 | K-ft s43 documents / photos / text evals | COMPLETED 0:0, closed | 28:16 / 19:09 / 17:24 | 1,500 Q each | `expQ/rebuild/ft_K_s43/eval/`
- 194989 | P-ft s42 finetune | COMPLETED 0:0, **best** | 10:47:58 | 28,000 rows | `expQ/rebuild/ft_P_s42/model`
- 195192 | P-ft s43 finetune | COMPLETED 0:0, closed (repeat read) | 10:59:19 | 28,000 rows | `expQ/rebuild/ft_P_s43/model`
- 194990 / 194991 / 195047 | P-ft s42 documents / photos / text evals | COMPLETED 0:0, closed | 28:37 / 19:14 / 17:18 | 1,500 Q each | `expQ/rebuild/ft_P_s42/eval/`
- 195194 / 195296 / 195297 | P-ft s43 documents / photos / text evals | COMPLETED 0:0, closed | 28:03 / 18:48 / 16:35 | 1,500 Q each | `expQ/rebuild/ft_P_s43/eval/` (logs `eval_mm_4b_<jid>.out` in the project root)
- 194801 | W gate-1 cued read | COMPLETED 0:0, closed | 5:34:13 | 100 pages × 8 passes | `expQ/rebuild/recall/cued/gate_w.json`
- 194826 / 194827 / 194828 | gate-1 recall held-out dense / dense100 / eval gold pages | COMPLETED 0:0, closed | 3:25 / 3:26 / 7:17 h | 5 × 100 / 5 × 100 / 5 × 360 pages | `expQ/rebuild/recall/<arm>_<set>.json`

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
(none; 193847 is the expmon daemon; 194744-194749 / 162472 belong to other chats)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| P (fp32 weights) | gate 2: pass at s42, no pass at the s43 repeat; nothing runs | owner checkpoint (4) in BLOCKED.md. On A: `expmon handoff add --to pisco` "candidate for the next stage-2 recipe: fp32 trainable weights, consistent with +2-3 pt documents, under the bar at the repeat" + numbers; on B: the same hand-off worded "adopt"; on C: none. Then `expmon campaign report`, `expmon campaign retro`, RETRO.md Lessons, `expmon gripe -c retro`, `expmon campaign standby` |
| S, W, L | closed | nothing |

## Health evidence this wake (numbers, not adjectives)
- `sacct`: 195192 / 195193 COMPLETED 0:0 (10:59:19 homer-009, 10:58:32 homer-006); 195194 / 195195 / 195296 /
  195297 / 195298 / 195299 COMPLETED 0:0, 16:35-28:16, homer-010 / homer-012 (outside the excluded homer-[005-009]).
- Each eval file: 1,500 rows, `judge` on 1,500, log "unparseable: 0", 0 `exceeds` in the eval log.
- Finetune logs: 63 loss logs each (every 10 steps), no NaN; config check lines "3 difference(s), 0 unexpected" (P) /
  "1 difference(s), 0 unexpected" (K).
- md5 at this wake = at launch = the s42 cells' (pairs valid): eval_mm_4b.sh b3d1cda1, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, mem_recall.py
  9f241620; files last modified 2026-11-25 or earlier; HEAD e63936f, `pisco/` `scripts/` `eval_mm_4b.sh` clean.
- Pairing: `scripts/paired_judge.py` per `query_id`, 1,500 / 1,500 matched in every pair.
- Budget: `expmon campaign report`: 223.5 GPU-h over 52 runs in all; P's s42 finetune + evals (≈ 12.5) were released
  outside the 225, so ≈ 211 count against it. Cells 52 of 60. No submission this wake.
- Law clarified (allowed tightening): R's text evals live in `expQ/freeze/ref_s4{2,3}/eval/`; P's prediction marked at
  seed 43.

## Blockers / needs the owner
BLOCKED.md — checkpoint (4): P's verdict, options A (recommended) / B / C, all 0 GPU-h.
