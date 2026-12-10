# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Closed 2026-12-10 ~18:55 (owner REQUEST 17:24: question-aware compression is not the direction; read gate 2 once,
then report, retro, standby).** Gate 2 was read once, no GPU, from campaign longread's cap-512 reference files.
Question-aware slots beat question-free slots on documents by +12.0 / +5.6 pt (seeds 42 / 43) at +2.5% slots: gate-2
PASS on documents. Reported as "the gap question-free slots leave" (`docs/query_compression.md`), not adopted. Nothing
left to launch or decide.

**Settled**
- provisional: GATE 2 PASS on documents at both seeds (cap 512, n 1,500 paired, same md5s on both sides): arm Q with
  the question .770 vs control .650 = +12.0 pt [+9.8, +14.2], 240 / 60, p 1e-26 (s42, job 195793 vs longread 195853
  set 1); .702 vs .646 = +5.6 pt [+3.5, +7.7], 168 / 84, p 1e-7 (s43, job 195794 vs longread 195854 set 1). Seed floor
  0.4 pt. Slots per question 441.5 / 430.7 (+2.5%). Readout `scripts/qcomp/gate2_read.py` 3c625811 →
  `expQ/qcomp/gate2.json`; grid probes `g2_*` on 195793 / 195794; verdicts closed.
- provisional: known positive holds: uncompressed decoder .824 on the same documents questions = +17.4 pt [+15.1,
  +19.7] (s42) / +17.8 [+15.5, +20.1] (s43) over the control (bar ≥ +10; longread 195855 set 1). Share of that gap
  filled by question-aware slots: 69% (s42) / 31% (s43).
- provisional: the gain needs the question: the same arm-Q model read without the question vs the control at cap 512:
  .619 vs .650 = −3.1 pt [−5.2, −0.9], 111 / 157, p .006 (s42); .623 vs .646 = −2.3 pt [−4.3, −0.3], 99 / 133, p .030
  (s43) (`scripts/paired_judge.py`, boot 2000; grid probes `g2_noq_*`). With vs without the question: +15.1 pt [+12.9,
  +17.3] / +7.9 pt [+5.9, +9.8] (jobs 195793 / 195794).
- provisional: size does not replicate across seeds: +12.0 vs +5.6 pt, CIs do not overlap; the control's own seed gap
  at cap 512 is +0.4 pt (.650 vs .646). The direction replicates.
- provisional: photos and text guards, NOT PAIRED under the law (longread's control photos / text sets loaded the
  edited eval code 09ae66f9 / ef3c2b35, arm Q ran on 3bc52a92 / dfe32aa0; eval_seq_1958{53,54}.out lines 4 vs 1726 /
  3449): photos +3.2 / +2.7 pt, text +4.9 / +2.7 pt; no loss either way; a photo gain never counts (slots +5.8% > 5%).
  Decide nothing.
- provisional: mixed guard (image + transcription, both sides cap 512, same md5s): +8.0 pt [+4.4, +11.6] p < .001
  (s42, 195793 vs 195763), +4.0 pt [−0.2, +8.0] p .07 (s43, 195794 vs 195784); slots +3.3%: guard held.
- provisional: arm X cost (decides nothing): compression time per question without / with the question, one A100:
  documents 426 / 429 ms (4 pages), photos 100 / 100, text 74 / 74. Stored index: 0 at query time; with the question the
  full time on every question, index not reusable. Job 195756.
- provisional: arm Q finetunes healthy: 437 / 437 steps = 28,000 rows (1 epoch) each, COMPLETED 0:0, no NaN, config
  check 0 unexpected; last-10 training loss .310 / .353 vs control .392 / .400. Jobs 195782 / 195783.
- provisional: G0 feasibility PASS: documents slots per page +1.7% median (80 pages, bar 5%), counter check ×20 +25.6%,
  all image slots inside their grid. Job 195754. Gate 1 plumbing PASS (jobs 195755, 195765).

**Open, and running**
- (none) — campaign closed; STAND-DOWN written by `expmon campaign standby` at the end of this wake.

## Done this wake (2026-12-10 18:43-19:00)
- Woken because longread's health job 195859 ended (my `wake-when`). It passed: 9 files × 1,500 rows, all judged,
  0 unparseable, ≤ 2 answers at the 512 cap; 0 `exceeds`, 0 `Error 802` in eval_seq_195853/4/5.out; per-set md5s as
  recorded (documents = arm Q's code; photos / text = edited code).
- Verifier ALERT (17:43 pass, 1 unsupported claim "gate 2 waits only on the 9 files") was already fixed by the 18:13
  wake; this rewrite keeps every claim tied to a job, probe or file.
- Read gate 2 ONCE: `python3 -I scripts/qcomp/gate2_read.py --unpaired photos,text --json expQ/qcomp/gate2.json`
  (stdlib, 56 s CPU on the login node; not re-run). Verdict line: "PASS on documents (guards unread: photos, text md5
  differs)". Added the without-question vs control pairing with `scripts/paired_judge.py` (documents only, same md5s).
- Recorded: probes `g2_*` on 195793 / 195794, verdicts closed with the gate-2 note, ledger note, news n295633 to the
  sibling loops (qmem depends on it), note on hand-off 183140 (qcomp needs nothing more; longread closes it).
- Rewrote `docs/query_compression.md` wholesale: cap-512 gate-2 table framed as the gap question-free slots leave;
  cap-32 table reduced to one "superseded" line. `expmon display --exp qcomp` refreshed (its "0 table rows" summary is
  gripe be8057a1, +1 given).
- Close-out: `expmon campaign report`, `expmon campaign retro`, Lessons in RETRO.md, retro journal line, standby.
- Launched 0.

## Owned jobs (jobid | arm | state | elapsed | rows | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | PASS, closed |
| 195755 | gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows | PASS, closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | .664, closed |
| 195764 | mixed guard, control s43 | CANCELLED | 56:35 | 0 | node fault homer-012, closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | PASS, closed |
| 195782 | Q finetune s42 | COMPLETED 0:0 | 10:54:32 | 28,000 rows (1 epoch) | closed |
| 195783 | Q finetune s43 | COMPLETED 0:0 | 10:55:10 | 28,000 rows (1 epoch) | closed |
| 195784 | mixed guard, control s43 (relaunch) | COMPLETED 0:0 | 16:14 | 500 questions | .646, closed |
| 195793 | Q reads s42 (6 sets) | COMPLETED 0:0 | 1:59:24 | 1,500 × 5 + 500 | gate 2 PASS docs, closed |
| 195794 | Q reads s43 (6 sets) | COMPLETED 0:0 | 1:58:55 | 1,500 × 5 + 500 | gate 2 PASS docs, closed |
| 195795 | Q step-100 preview s42 | COMPLETED 0:0 | 45:22 | 300 per set | closed |
| 195796-8 | health wrapper smoke + health of reads | COMPLETED 0:0 | seconds | 8 / 6 / 6 files | PASS, closed |
| 195809 | cap-32 count | COMPLETED 0:0 | 0:03 | 18 files | superseded, closed |

## Adopted jobs
(none — 195853 / 195854 / 195855 / 195857 / 195859 are campaign longread's; read only)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0, X, gate 1, Q, mixed guard, gate 2 | done | — |
| Z stage 2 with questions | dropped by the owner 2026-12-10 17:24 | — |

## Health evidence this wake
- longread health_195859.out: documents control .650 / .646, photos .686 / .679, text .718 / .719, uncompressed .824 /
  .707 / .807; slots control documents 646,042 (= arm Q's no-question file), photos 79,322, text 80,003.
- md5 now: gate2_read.py 3c625811, paired_judge.py a3cc13b2. git at wake start 6225056.

## Blockers / needs the owner
- None. To turn the campaign off for good the owner runs `expmon campaign disarm qcomp` when convenient (standby
  already makes every tick a no-op).
