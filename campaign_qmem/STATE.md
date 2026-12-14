# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-14 18:02 (the twenty-second; woken by the owner's REQUEST + GATE of 17:35). Previous: 2026-12-12
14:02 (news, no action), 06:32 (Round 2 closed).
Question: can the question itself reach the decoder as `<MEM>` slots (compressed on its own; documents still compressed
without it) at no loss of judge accuracy, and at what rate (tokens per question slot)?

## TL;DR — where this leaves the question
**provisional: no at 8 tokens per slot after one epoch** (seed 42: documents −6.7 pt [−9.0, −4.5], n 1,500 paired,
job 196240; provisional because training run 196239 missed the loss bar that applied then).
**Round 2 is complete (job 196396, 9 / 9 reads healthy), provisional (one seed):** the start model's rate-8 question
slots keep the question (D2), both models use the question (D1), question slots find the right page (D4) → the loss is
in USING the question's wording while answering.
**Round 3 started this wake (owner REQUEST 2026-12-14 17:35, "as recommended"):** arm Q2 = the same finetune with the
question at 2 tokens per slot (about 6-7 question slots instead of 2), seed 42 only; seed 43 only if seed 42 passes
gate 3 alone. Loss-health bar for question-as-slots runs set by the owner: last-10 ≤ .480 (arm Q's), control gap
printed beside. ≈ 15 GPU-h outside the 40. Cells 24 of 30 after this wake.

**Settled**
- Identity across merge 9ac6bf7 PASS — job 196494, closed: control ft_P_s42, question plain, first 100 documents rows,
  100 / 100 same predictions vs longread's control file. Reads after the merge pair with older files.
- provisional: Arm Q seed 42, gate 2 FAIL — job 196240, closed: question as slots (rate 8) vs control ft_P_s42 plain,
  n 1,500 paired, cap 512: documents .583 vs .650 = −6.7 pt [−9.0, −4.5] (110 / 210 discordant); photos −5.3
  [−7.7, −2.9]; text −6.7 [−9.0, −4.5]; mixed (n 500) −4.2 [−8.2, −0.4]. Known positive: uncompressed vs control
  +17.4 pt (bar +10). Seed floor at cap 512: documents 0.4, photos 0.7, text 0.1, mixed 1.8 pt. Slot growth documents
  +0.61%.
- provisional: same model, deciding nothing (job 196240): question plain (QC=0) documents .657 vs .650 = +0.7
  [−1.3, +2.6]; text .743 vs .718 = +2.5 [+0.7, …]. Finished vs step-100 copy (196289) documents +4.5 [+2.5, …].
- Arm Q seed 43: never trained (law: documents lower bound −9.0 < −4).
- provisional: law prediction for the trained arm wrong (196240); G0 (median 2 question slots at rate 8, +0.495% slot
  growth, 195934) and arm A (≥ 10 pt loss: −19.5 / −20.7, 196054 / 196055) held.
- Step-100 documents preview (decides nothing) — job 196289, closed: .538 vs control .650 = −11.2 pt [−13.4, −8.9].
- Arm A zero-shot at rate 8 — jobs 196054 / 196055, closed, n 1,500 per set: documents −19.5 / −20.7; photos
  −12.4 / −12.5; text −15.5 / −17.0.
- G0 feasibility PASS — job 195934. Identity across 251acd8 PASS — job 195935. Unit tests 67 / 67 — job 195861.
- provisional: Arm Q seed 42 training — job 196239: 437 / 437 steps = 28,000 rows = 1 epoch, 0 NaN, 0 unexpected
  config differences; loss bar of the time MISSED: last-10 .480 vs control .392. Stays MISSED (the owner's new bar
  applies from Q2 on, CAMPAIGN.md "Health bar").
- provisional: Probe R — job 196095, closed "health" (plain-text control 65 / 100 on photos): documents word recall at
  rates 4 / 8 / 16 / 32 = .993 / .988 / .869 / .740 (n 100). Decides nothing.
- provisional: Gate 1 smoke (rate 8) — job 196096: 4 of 5 bars PASS; loss beside control smoke MISSED. Plumbing only.
- Round 2 smoke 196394 plumbing PASS; build 196395 closed (swapped sets 1,500 + 1,500; rebuilt questions exact copy /
  word recall documents rate 8 .872 / .988, rate 32 .211 / .672).
- Round 2 reads health — job 196396 `health_reads_pass=9/9`: 1,500 / 1,500 judged, 0 unparseable, at cap ≤ 0.33%,
  `<MEM>` totals row for row 1,500 / 1,500, 0 exceeds, 0 Error 802.
- provisional: D1 (196396, n 1,500 per set): own question − another row's. Documents control −58.7 pt [−61.4, −56.0],
  arm Q −53.7 [−56.6, −51.0]; text control −60.9 [−63.6, −58.1], arm Q −56.2 [−59.1, −53.5]. Known positive PASS.
- provisional: D2 (196396, n 1,500 per set): control on the question rebuilt from the START model's rate-8 slots −
  control on the true question: documents −0.5 pt [−1.1, +0.1] (8 / 16); text −0.9 [−1.7, −0.2] (10 / 24). Graded
  known positive (rate 32): documents −24.0, text −18.6 — PASS.
- provisional: D3 (rate 8, n 100 per set, job 196395, no CI): exact copy / word recall, documents: start .87 / .990,
  control .77 / .981, arm Q .21 / .911; text: start .83 / .979, control .70 / .972, arm Q .44 / .946.
- provisional: D4 (196396, n 1,500 documents): pick@1 control .987 vs arm Q .985 = −0.2 pt [−0.8, +0.4] (9 / 12,
  p .66); known positive PASS (chance .26).
- provisional: learning curve, documents with slots − control: step 100 −11.2 (196289), step 400 −7.1 [−9.5, −4.8],
  final −6.7; final − step 400 +0.5 [−0.7, +1.6] (196396).
- provisional (descriptive, D5, decides nothing): documents by question slots 1 (73) −15.1 [−26.0, −6.8] / 2 (764)
  −4.3 [−7.6, −1.2] / 3 (432) −8.1 [−12.5, −3.5] / 4+ (231) −9.1 [−15.2, −3.5]; text DROP −16.4 [−22.8, −10.0],
  TextbookQA −12.8 [−18.0, −7.6], RACE +0.4 [−5.2, +6.4] (250 each).

**Open, and running** (arm Q2 = question rate 2, seed 42; arm A2 = zero-shot rate 2)
- Q2 gate-1 smoke, 20 steps = 1,280 rows — job 198502 RUNNING since ≈ 18:12 on homer-007 (A100 visible, md5s as
  recorded, 0 Error 802). Plumbing only.
- Q2 full finetune, 437 steps = 28,000 rows = 1 epoch — job 198503 PENDING (afterok 198502), `--time 15:00:00`,
  `--requeue`. Step 100 (6,400 rows) ≈ 2.8 h after it starts.
- A2 zero-shot rate-2 read of the control (documents, photos, text, n 1,500 each) — job 198504 RUNNING since ≈ 18:11
  on homer-010 (md5s as recorded, 0 Error 802). Decides nothing; also the first full run of the rate-2 eval path.

## Owned jobs (jobid | arm | state | rows | eta | note)
| job | arm | state | rows | eta | note |
|---|---|---|---|---|---|
| 198502 | Q2 smoke | RUNNING homer-007 | 1,280 of 1,280 rows (20 steps) | ≈ 18:55 | `ft_qc.sbatch 42 2 20`, `-p gpu`, `--time 0:50:00` (= 39:31 × 1.25, 196096) |
| 198503 | Q2 seed 42 | PENDING (Dependency) | 0 of 28,000 | ≈ 2026-12-15 07:00 if it starts at 19:00 | `ft_qc.sbatch 42 2`, afterok 198502, `--time 15:00:00` (= 11:59:18 × 1.25, 196239) |
| 198504 | A2 | RUNNING homer-010 | 3 sets × 1,500 | ≈ 19:20 | `eval_qc.sbatch zs_P_s42 A`, env MNT=512 PX=1003520 QCR=2, `-p gpu-be`, `--time 3:32:00` (= 1:10:23 × 3, 196054) |

## Adopted jobs
(none — the other jobs in the queue belong to longread (198495), the Reranking project and other chats, and the
daemon 195708; never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U, G0, identity ×2, A, R, gate 1, step-100 preview, Q (rate 8), Round 2 | closed | — |
| Q2 (rate 2, seed 42) | smoke running, full queued behind it | at `checkpoint-100`: copy it to `expQ/qmem/ft_qc_s42_r2_step100/checkpoint-100` (all but optimizer / scheduler / training_args), launch the documents preview `eval_mm_4b.sh <copy> pisco "" eval_data/mm_docqa_1500_1m` with `--env MNT=512 PX=1003520 QC=1 QCR=2` (`-p gpu-be`, exclude as 196289, `--time 1:31:00` = 30:03 × 3); launch the reads `eval_qc.sbatch expQ/qmem/ft_qc_s42_r2/model Q` with `--env QCR=2` afterok 198503 (`--time 6:04:00` = 2:01:12 × 3, 196240); read the smoke's gate-1 bars (config check allow-list, `compress_query: true` + `query_compr_rate: 2`, no NaN, loss vs control smoke .515 / .519 and arm Q smoke .809 / .724) |
| A2 (zero-shot rate 2) | running | read with `paired_judge.py` vs the control twins (`expQ/longread/ctl_P_s42/eval/`), health by `scripts/qmem/round2_health.py`-style counts; verdict closed (decides nothing) |
| gate 3 (after 198503's reads) | — | rate-2 reads − control, paired; bar documents lower bound > −3, guards > −3; beside: rate 2 − rate 8 (196240), A2, slot growth, QC=0 reads, loss bar ≤ .480 |

## Health evidence and edits this wake
- Owner REQUEST 2026-12-14 17:35 executed: candidate 1 (question rate 2, seed 42) launched as a chain; loss bar (b)
  written into the law. REQUEST, GATE and the answered BLOCKED.md deleted.
- Law amended (CAMPAIGN.md, before any cell): arm rows Q2 / A2, gate 3 written out, "Arm Q2 mid-run" preview rule,
  health bar per the owner, budget and checkpoint lines. Nothing relaxed except what the owner set.
- `docs/question_compression.md`: "where it stands" and the rate table updated (round 3 running).
- No ✗ for this campaign. No code edited. md5 at launch: eval_mm_4b.sh b46cb720, eval_mm_docqa.py ef3c2b35,
  judge_mm_docqa.py 02bc8748, paired_judge.py b1b5135d, model.py 2a1cc007, mm_collator.py 5a8bb256, ft_qc.sbatch
  fdd5863d, eval_qc.sbatch 65e107a7, config_check.py 29ad1852, ft_mm_4b.sh 2b2a9f00; git 969f5a2 (these paths clean).
- Feasibility of rate 2 at eval: the largest decoder prompt in arm Q's rate-8 files is 1,081 tokens (mixed set; documents
  553, text 178, photos 121) against `decoder_max_length` 2048, so ≈ 4× the question's slots fits.
- Capacity: `gpucap land a100 1` → yes, 1 free on `gpu` (7 of the owner's 8 in use before the smoke).
- Verifier (VERIFY.md 2026-12-12 06:44): its repeated point (196239 missed the loss bar and was not relaunched) is now
  answered by the owner's bar; 196239 stays reported MISSED.
- GPU-h: ≈ 25.5 of the 40 before this round (Round 2 inside it). Round 3 (Q2) budget ≈ 15 outside the 40. Cells 24 of
  30 after this wake (198502-198504); the preview and the reads make 26.
- Points: closed `round-is-complete-job` (Round 2 done); opened `q-rows-seen` 0 / 28,000.

## Blockers / needs the owner
- None. The owner's answer is applied; nothing waits on the owner.
