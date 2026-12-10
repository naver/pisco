# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- provisional: Feasibility gate G0 PASS: documents slots per page without / with the question 120.0 / 122.3 = +1.7%
  median (80 pages, bar 5%); eval set 108.5 / 110.7 = +1.9% (80); counter check question ×20 = +25.6% (bar 20%); all
  19,532 image slots inside their grid; 4.0% of text slots (47 / 1,177) on the prefix. Photos +5.3% median, text +4.6%
  (20 rows each, reported only). Job 195754, verdict closed (PASS).
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100: documents 426 / 429 ms (4 pages), photos 100 / 100, text 74 / 74. With a stored index the
  query-time cost is 0; with the question it is the full time and the index is not reusable. Job 195756, closed.
- provisional: Gate 1 PASS (plumbing): 20-step smoke (1,280 rows) config check 0 unexpected, collator line once, no
  NaN, loss .518 / .487 vs control smoke .515 / .519 (job 195755); read smoke 6 / 6 sets (job 195765). Both closed.
- provisional: arm Q finetunes healthy: 437 / 437 steps = 28,000 rows (1 epoch) each, COMPLETED 0:0 (10:54 / 10:55 h,
  homer-018), no NaN, config check 0 unexpected; last-10 training loss .310 (s42) / .353 (s43) vs the control's .392 /
  .400; final held-out loss .252 / .348 vs .369 / .338. Jobs 195782 / 195783, verdicts closed.
- provisional: arm Q reads healthy (jobs 195793 / 195794, COMPLETED 0:0 ≈ 2:00 h, homer-010): 6 sets each, n 1,500
  (mixed 500), judge on every row, 0 unparseable, 0 `exceeds`, 0 `Error 802`, answers at the 512 cap 0 (s42) and ≤ 2 /
  1,500 (s43 photos), `query_dependent` as launched (health 195797 / 195798). Verdicts closed.
- provisional: the SAME arm-Q model with vs without the question (cap 512, paired, n 1,500): documents .770 vs .619 =
  +15.1 pt [+12.9, +17.3] (272 / 46) at s42, .702 vs .623 = +7.9 pt [+5.9, +9.8] (173 / 55) at s43; text +6.3 pt
  [+4.4, +8.3] / +3.4 [+1.4, +5.3]. Slots +2.5% documents, +3.9% text. The gain needs the question at compression time
  (the no-question read keeps the index and is not better than the control). Jobs 195793 / 195794.
- provisional: mixed guard (image + transcription set, both sides cap 512, n 500 paired): arm Q vs control +8.0 pt
  [+4.4, +11.6] p < .001 (.744 vs .664, s42), +4.0 pt [−0.2, +8.0] p .07 (.686 vs .646, s43); slots +3.3% (< 5%):
  guard held at both seeds. Jobs 195793 / 195794 vs 195763 / 195784.
- provisional: seed dependence: arm Q with the question s42 − s43 = +6.8 pt [+5.0, +8.6] (150 / 48) on documents;
  without the question −0.4 pt; the control's seed gap +0.3 pt. The direction replicates, the size does not.

**Open, and running**
- Nothing runs. Gate 2 (the decision) waits only on the control's cap-512 reads (campaign longread's arm C; hand-off
  183140, noted this wake). Longread waits on the owner's yes to the first question in `campaign_longread/BLOCKED.md`.
  New owner question in `campaign_qcomp/BLOCKED.md` (recommendation: yes to longread's first question).
- provisional, decides nothing (the law pairs at cap 512): arm Q (cap 512) vs the control's recorded cap-32 files:
  documents +12.1 pt [+9.9, +14.3] (s42), +5.7 [+3.6, +7.7] (s43); worst case of the cap change (job 195809: only
  20 / 17 control answers of 1,500 reached 30 tokens at cap 32; all assumed to turn correct where arm Q is right):
  +10.8 [+8.7, +12.9] / +4.5 [+2.5, +6.5]. Text +5.1 / +2.7 (worst case +2.2 / +0.1). Photos +3.4 / +2.8 but worst case
  −3.9 / −4.4 (109 / 108 control photo answers cut at 32): the photo guard needs the real read.
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 16:43-17:05)
- Woken because the health cells 195797 / 195798 ended (wait over). VERIFY.md: every claim provisional and matching
  its source; nothing unsupported. CODEREVIEW (suggestion, not critical): `health_q.sbatch` could take a non-result
  JSON → fixed this wake (skips `health_*` files).
- Finetune health from logs (437/437, `grep -ci nan` 0, losses from the logged dicts vs `expQ/rebuild/ft_194989.out`,
  `ft_195192.out`); read health from the eval_q logs (6 × rc 0, HEALTH count 0: the only `exceeds` match is the header
  line), the result summaries (`query_dependent`, n, PX 1,003,520) and the health JSONs.
- Paired reads (`scripts/paired_judge.py --boot 10000`): within-model documents and text, mixed guard, seed gaps,
  per-source; cross-cap vs the control's cap-32 files, plus a stdlib worst-case bootstrap from 195809's counts.
- `scripts/qcomp/health_q.sbatch` patched (7 lines, freely patchable): env `CAP` (default 512) and the file filter;
  `bash -n` OK; md5 364c9747 → e12e9adf, uncommitted at launch (the tick commits it).
- Launched 1 (cap 3): 195809 = `health_q.sbatch` CAP=32 on the control's cap-32 dirs + arm Q's dirs (CPU, 3 s).
- Probes 195782 / 195783 (@28,000 rows), 195793 / 195794 (@1,500), 195809; verdicts closed on 195782, 195783, 195793,
  195794, 195797, 195798, 195809. Hand-off 183140 noted; news posted to longread (n7040b0).
- `docs/query_compression.md` rewritten (status, gate-2 tables: cross-cap with worst case, within-model, mixed guard,
  training). `expmon display --exp qcomp` refreshed (17 `<tr>`; the "0 rows" message is the known display bug).
- `BLOCKED.md`: one owner question (options A / B / C, recommendation A). known_issues: 1 row (cap-32 bound).

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, closed |
| 195755 | Q gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows | — | PASS, closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | — | .664, closed |
| 195764 | mixed guard, control s43 | CANCELLED (killed) | 56:35 | 0 | — | node fault homer-012, closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | — | PASS, closed |
| 195782 | Q finetune s42 | COMPLETED 0:0 | 10:54:32 | 28,000 rows (1 epoch) | — | health OK, closed |
| 195783 | Q finetune s43 | COMPLETED 0:0 | 10:55:10 | 28,000 rows (1 epoch) | — | health OK, closed |
| 195784 | mixed guard, control s43 (relaunch 1 of 2) | COMPLETED 0:0 | 16:14 | 500 questions | — | .646, closed |
| 195793 | Q reads s42 (6 sets) | COMPLETED 0:0 | 1:59:24 | 1,500 × 5 + 500 | — | health OK, closed |
| 195794 | Q reads s43 (6 sets) | COMPLETED 0:0 | 1:58:55 | 1,500 × 5 + 500 | — | health OK, closed |
| 195795 | Q step-100 preview s42 | COMPLETED 0:0 | 45:22 | 300 per set | — | closed |
| 195796 | health wrapper smoke | COMPLETED 0:0 | 0:02 | 8 files | — | PASS, closed |
| 195797 | health of reads s42 | COMPLETED 0:0 | 0:02 | 6 files | — | PASS, closed |
| 195798 | health of reads s43 | COMPLETED 0:0 | 0:02 | 6 files | — | PASS, closed |
| 195809 | cap-32 count (control cap-32 + arm Q files) | COMPLETED 0:0 | 0:03 | 18 files | — | closed |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0, X, gate 1 | done | — |
| C control | trained; cap-512 house reads = longread's arm C, NOT queued (owner's yes pending in campaign_longread/BLOCKED.md) | when `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_{mm_docqa_1500_1m,mm_naturalqa_1500}.json` + `…_cml4096_mnt512_text_mrqa_ood_1500.json` and the uncompressed twins exist: health, then gate 2 |
| Q gate 2 | arm Q side complete (12 files, healthy) | read vs control at cap 512 per seed: documents (bar +3 pt, CI > 0, above the seed floor at both seeds), photos / text guards (photo gain never counts: slots +5.8%), known-positive uncompressed ≥ +10 pt; then deliverable + one note; if PASS: hand-off to the pisco chats + ONE owner question (opt-in, cost line), then the owner checkpoint before arm Z |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- 195782 / 195783: `expQ/qcomp/ft_qd_195782.out` / `_195783.out`: `437/437`, `train_loss` .3523 / .3837, `[config_check]
  4 / 5 difference(s), 0 unexpected -> OK` (s42 = the default seed, so one diff fewer), collator line once, `grep -ci nan`
  0; sacct COMPLETED 0:0.
- 195793 / 195794: `expQ/qcomp/eval_q_<jid>.out`: 6 × `rc=0`, HEALTH count 0, `Error 802` 0, `Traceback` 0; md5 in the
  log = eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2,
  model.py 2a1cc007, mm_collator.py 12d80001, eval_q.sbatch 6f581582 = the mixed controls' md5s (195763 / 195784).
- 195797 / 195798 / 195809: `expQ/qcomp/health_<jid>.out` and `.json`.
- Cross-cap caveat: the control's cap-32 files were written by an earlier eval-code version; their slot totals equal
  arm Q's no-question read (646,042 documents, 80,003 text), so the inputs match.
- md5 now: same as above, health_q.sbatch e12e9adf; git a3c2f1d. `git status` after the last write: ` M
  scripts/qcomp/health_q.sbatch`, ` M docs/query_compression.md`, ` M campaign_qcomp/known_issues.md`, `??
  campaign_qcomp/BLOCKED.md`.

## Blockers / needs the owner
- `BLOCKED.md`: gate 2 needs the control at cap 512 — yes to longread's first question (recommended) / qcomp reads the
  control itself (≈ 2.2 GPU-h) / take the worst-case bound now.
