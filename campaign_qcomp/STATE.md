# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- provisional: Feasibility gate G0 PASS: the question adds few memory slots on documents, so the comparison is fair on
  its headline set. Slots per page without / with the question: documents finetune rows 120.0 / 122.3 = +1.7% median
  per page (80 pages, bar 5%); documents eval set 108.5 / 110.7 = +1.9% (80). Counter check: question ×20 = +25.6% (bar
  20%). All 19,532 image slots sit inside their image grid; 4.0% of text slots (47 / 1,177) sit on the question
  prefix. Job 195754 (COMPLETED 0:0, 4:44, homer-010), verdict closed (PASS).
- provisional: reported, not a stop: photos 42.1 / 44.9 slots per page = +5.3% median (+6.4% total, 20 pages); text
  56.8 / 58.9 = +4.6% median (+3.7% total, 20 rows of one passage each). Job 195754.
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100, control weights ft_P_s42: documents 426 / 429 ms (4 pages per question, 107 ms per page), photos
  100 / 100 ms, text 74 / 74 ms. With a stored index the query-time compression is 0 ms; with the question every
  question recompresses its pages (429 / 100 / 74 ms) and the index is not reusable. Job 195756 (COMPLETED 0:0, 7:42,
  homer-010), verdict closed.

**Open, and running**
- Gate-1 smoke of the query-dependent finetune, seed 42, 20 steps = 1,280 rows — job 195755 on homer-010, step 14 of
  20 at 02:50 (90 s per step, the control's rate); config check OK (5 differences, all allowed: the law's allow-list +
  `hf_training.max_steps`, which `ft_qd.sbatch` adds in smoke mode only).
- Smoke of the new eval launcher `scripts/qcomp/eval_q.sbatch` (all 6 reads of one arm-Q model, 20 rows each) on the
  smoke model — job 195765, waits for 195755 (afterok).
- Mixed guard, control side (500 questions, each page as its image then its transcription, unchunked, compressor chunk
  length 2,048, answer cap 512): P-ft s42 job 195763 (homer-010), s43 job 195764 (homer-012), running since 02:50.
- The control's cap-512 reads on documents / photos / text are campaign longread's arm C: jobs 195760 (s42), 195761
  (s43), 195762 (uncompressed decoder), running since 02:27 (still on documents at 02:47). Never a twin here.
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 02:43-02:58)
- ALERT deleted: the automatic code review of the 02:13 wake did not run (its login was out of quota until 02:40); the
  tick retries it after this wake, on the 02:13 files plus `scripts/qcomp/eval_q.sbatch`. No CODEREVIEW.md yet.
- Verifier (VERIFY.md 02:13): 9 / 9 claims supported; fixed its notes — headline claims now carry `provisional:`, the
  stale "longread has not launched" line is replaced (longread runs 195760-195762).
- Launchers of the 02:13 wake are committed in 3bae0c1 with the launched md5s (`git show HEAD:scripts/qcomp/<f> |
  md5sum`: shakeout.py 2df1fa5d, shakeout.sbatch 5c3f3bef, ft_qd.sbatch 13347db0, bench_qd.py 10db52bb, bench_qd.sbatch
  61167518).
- Arm X read and closed (verdict 195756); cost table written in `docs/query_compression.md`.
- Mixed guard: measured the longest transcription of `eval_data/slotcheck_docqa_imgtext_500` from the stored
  transcriptions (`expQ/slotcheck/transcribe/shard?of4.json`, stdlib JSON): 1,268 pages, max 1,038 generated tokens,
  88 at the 1,024 cap → `CML=2048` (≈ 2× room for the question prefix), no CHUNK on both sides. Control model links
  `expQ/qcomp/ctl_P_s4{2,3}/model` → `expQ/rebuild/ft_P_s4{2,3}/model`. Log of 195763 confirms "Compressor max length
  in collator 2048".
- Wrote `scripts/qcomp/eval_q.sbatch` (md5 6f581582, uncommitted at launch): runs the shared `eval_mm_4b.sh`, unchanged,
  on 6 sets of one arm-Q model in one job: QD=1 documents, photos, text (CML 4096), mixed (TOPK 8, CML 2048), then QD=0
  documents and text. Refuses MNT ≠ 512, PX ≠ 1003520, a passed QD / CHUNK / CML / TOPK, and a model whose
  `training_config.yaml` lacks `query_dependent: true`. Stub test on the frontend (bash only, eval_mm_4b.sh's own naming
  lines): `bash -n` OK; the 6 names are `mm_docqa_pisco_px1003520_qd_mnt512_mm_docqa_1500_1m.json`,
  `…_qd_mnt512_mm_naturalqa_1500.json`, `…_cml4096_qd_mnt512_text_mrqa_ood_1500.json`,
  `…_k8_px1003520_cml2048_qd_mnt512_slotcheck_docqa_imgtext_500.json`, `…_px1003520_mnt512_mm_docqa_1500_1m.json`,
  `…_cml4096_mnt512_text_mrqa_ood_1500.json` = the control twins' names plus `_qd`; LIMIT adds `_lim20`; the 3 refusals
  fire.
- Submitted 3 (cap 3): 195763, 195764 (mixed control), 195765 (eval launcher smoke, afterok 195755).

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, verdict closed |
| 195755 | Q gate-1 smoke s42 | RUNNING | since 02:26 | 1,280 rows (20 steps) | ≈ 03:05 | homer-010, -p gpu -C gpu_a100, --time 1:10:00 |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | verdict closed |
| 195763 | mixed guard, control s42 | RUNNING | since 02:50 | 500 questions | ≈ 03:25-03:50 | homer-010, --time 1:40:00 |
| 195764 | mixed guard, control s43 | RUNNING | since 02:50 | 500 questions | ≈ 03:25-03:50 | homer-012, --time 1:40:00 |
| 195765 | eval launcher smoke | PENDING (Dependency 195755) | — | 6 sets × 20 rows | ≈ 03:30-04:30 | --time 1:30:00 |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 shake-out | PASS (195754) | — |
| X cost | done (195756) | report beside every score |
| C control | trained (ft_P_s42 / s43); cap-512 documents / photos / text = longread's 195760 / 195761 (+ uncompressed 195762), running | read `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520[_cml4096]_mnt512_<set>.json`; never a twin |
| Q gate 1 | smoke 195755 running | read: no NaN, finite grad norm, "query-dependent collator" count ≥ 1, loss at or below the control smoke 194988 (.515 / .519 at steps 10 / 20, same seed and rows); eval launcher smoke 195765: 6 × rc 0, 20 rows + judge each, 0 exceeds |
| Q gate 2 | not started | if both smokes and the code review are clean: `gpucap land a100 1`, then `ft_qd.sbatch 42` and `43` (`--stage Q`, `-p gpu -C gpu_a100 --requeue`, `-c 8 --mem 36G`, `--time 13:40:00` = 90 s/step measured × 437 × 1.25, `--exclude homer-011`), and `eval_q.sbatch expQ/qcomp/ft_qd_s42/model` afterok its finetune (`-p gpu-be --exclude homer-[005-009],homer-011 -c 4 --mem 16G --env MNT=512 --env PX=1003520`, `--time` from the cap-512 walls of longread's 195760 + 195763 × 3) = 3 submissions; s43's eval_q at the following wake |
| Q mixed guard | control side running (195763 / 195764) | arm Q side is set 4 of eval_q; read beside the slot growth of the two files (total mems, QD / control − 1) |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- 195756: COMPLETED 0:0 in 7:42 on homer-010 (A100-SXM4-80GB); `bench_qd.json` 30 per-question rows per set, 3 reps,
  2 warm-up; "[pisco] loaded trainable state … connector=<All keys matched successfully>".
- 195755: 14 / 20 steps at 02:50, 90 s per step after the first (223 s); no traceback in the log.
- 195763 / 195764: started on homer-010 / homer-012, FACTORS `max_new_tokens=512 … topk=8 max_pixels=1003520`.
- md5 at launch (this wake): eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748,
  paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001 (= the control finetunes' and G0's); git
  b0d0c61; `git status --short pisco/ eval_mm_4b.sh scripts/eval_mm_docqa.py` clean; scripts/qcomp/eval_q.sbatch new
  (6f581582, uncommitted at launch: next wake checks `git show <tick sha>:scripts/qcomp/eval_q.sbatch | md5sum`).

## Blockers / needs the owner
(none)
