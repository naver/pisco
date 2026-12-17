# STATE — campaign qv   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- The new stage-2 training (detail questions + page values) is **three quarters of the way through its single pass
  and healthy**: 1,832 of 2,489 steps = about 117,000 of 159,289 pages at 2026-12-17 19:45, 0 NaN in 183 logged loss
  points, task mix exactly as ordered (`qa` 0.30 = questions 0.20 + values 0.10), held-out rebuild quality rising
  (Rouge-L .675 → .773 between 30% and 70% of the pass). Nothing can be concluded from its loss — its tasks differ
  from the control's (job 199964).
- **Number recall is a usable metric, paired** (CPU jobs 200032 + 200036, 0 GPU-h): on the 100 dense pages the
  slotcheck overfit model was trained on, number recall .607 → .922, paired difference **+31.5 pt [+26.8, +36.3],
  87 pages up / 6 down, sign test p 1.65e-19, n 98 pages**; the number-minus-other-words deficit collapses from
  −11.0 pt [−15.5, −6.6] to −0.6 pt [−2.5, +1.1]. This is the paired CI + sign test the verifier said was missing,
  so the claim is now complete. The metric may carry a reported claim at gate 1; it still gates nothing.
- **Gate 1 will pair validly**: the nine code files `scripts/firstshot/recall.sbatch` prints (`mem_recall.py`
  9f241620, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256, `recall.sbatch` ca2c425b, `eval_mm_4b.sh`
  b46cb720, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py` 02bc8748, `paired_judge.py` b1b5135d,
  `probe_mem_recall.py` 14730fed) are byte-identical today to the header of the control's rebuild job 198524, and
  the new reads use the same `--exclude homer-[005-009]`. No control re-read is needed — the 5 GPU-h stay released.
- `provisional:` **head-room before the arm** (CPU job 200031, 0 GPU-h, n 360 gold pages): the control finetune
  `ft_D_s42` gets 90 of the 360 wrong with the gold answer present in the uncompressed reference transcription;
  **51 of the 90 (14.2%) have the answer in the page rebuild, 39 (10.8%) do not**; judge .749 when the answer is
  rebuilt (n 203) vs .418 when it is not (n 67). Why provisional, both points raised by the verifier and kept:
  (1) the join is **cross-checkpoint** — the answers are the finetune's, the rebuild is its stage-2 start model's
  (`expQ/firstshot/D/model`), so "the slots hold it" is a stand-in, not the finetune's own slots; (2) the split has
  no known-positive control. It is at least stable across rebuilding checkpoints: the production stage-2 model gives
  49 / 41 on the same 90 questions against 51 / 39.

**Open, and running**
- **Arm QV, the stage 2 with questions and values** (job 199964): 74% of one pass, ~49 s/step, 657 steps left ≈ 9 h,
  so it should end about 2026-12-18 05:00, well inside its 48-h wall (ends 18:46 that day). 24.9 GPU-h of its 40 spent.
- **Gate 1 page recall of the new model** (job 200735, queued `afterok` on the training): the two gate sets in one
  job — 360 eval gold pages (120 per source) and 100 held-out dense PDF pages — paired against the control stage-2
  rebuilds on disk. ~1.6 GPU-h.
- **Wiring check, "did the two new tasks take"** (jobs 200734 running, 200736 queued `afterok`): both stage-2 models
  on 2,400 generated detail questions, one page per question. Favourable to the new model by construction (it
  trained on them), so it catches a mis-wired arm and closes nothing. ~1 GPU-h for the pair.
- Nothing is decided. Gate 1, the wiring check and gate 2 are all unread; the two finetunes (arm F) have not started.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | eta | note)
- 199964 | QV stage 2 | RUNNING | 24.9 h | 1,832/2,489 steps = ~117,000 of 159,289 pages, 0.74 epoch | ~9 h | launched by the pisco chat 2026-12-16 18:46, adopted wake 1; healthy, see below
- 200734 | wiring check, control side | RUNNING (started 19:50) | min | 2,400 questions | ~40 min | D stage-2 model through the symlink `expQ/qgen/D_s2/model`; also proves a non-finetuned model reads at all
- 200735 | gate 1 recall, new model | PENDING `afterok:199964` | — | 360 + 100 pages | ~1.6 h after the training | `--time 2:15:00` from the control's measured 1:26 / 1:27 two-pass jobs
- 200736 | wiring check, new model | PENDING `afterok:199964` | — | 2,400 questions | ~40 min after the training | same settings as 200734
- 200031 | ceiling read (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdict best; now marked provisional above
- 200032 | number known positive, unpaired (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdict best
- 200036 | number known positive, paired (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdict best, recorded this wake

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 199964 (above) — launched under `--exp qv` by the pisco chat before wake 1; adopted, not duplicated.
- Not this campaign's and not touched: 200696 / 200697 (campaign firstshot, arm T finetunes), 195708 (the expmon
  daemon), 198427 (another project).

## Open arms and the next decision for each
| arm | state | next decision |
|---|---|---|
| **QV** — stage 2 with detail questions (0.2) + values (0.1) | RUNNING, 74% of one pass | health at the end: 2,489/2,489 steps, no NaN, task counts; then gate 1 |
| **gate 1 + wiring check** — page recall new − control, and did the new tasks take | both jobs submitted, queued behind the training | read them next wake. Finetunes start unless page recall on the 360 eval gold pages is ≤ −3 pt with its CI below 0, or the arm looks mis-wired (wiring check under +10 pt **and** number recall inside ±1.2 pt) |
| **F** — two finetunes from QV, seeds 42 and 43 | waits on gate 1 | 22 GPU-h + 6 of evals; gate 2 = documents ≥ +3 pt, CI above 0, both seeds. Cheap step first: the CPU config check `scripts/qgen/ft_qv.sbatch <seed> cfg` (its `cfg` branch does not need the start model) |
| **the one allowed repeat** | named, not started | no ready set exists (see the law): if arm F lands promising it becomes ONE owner question, never a wake launch |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: 199964 RUNNING OK; no ✗ belonging to this campaign.
- Arm QV loss trace (every 10 steps, 183 points, 0 NaN, 0 inf): 2.329 at 0.004 epoch → 1.133 at 0.08 → 1.051 at 0.33
  → 1.031 at 0.57 → 0.871 at 0.735; ce 1.645 → 0.761, kd 1.367 → 0.221; grad_norm finite throughout (one 13.86 spike
  at 0.08 epoch, otherwise 0.5–3.7). Held-out eval: loss .995 / .946 / .719 / .791 / .518 and Rouge-L .675 / .672 /
  .749 / .751 / .773 at 0.30 / 0.40 / 0.50 / 0.60 / 0.70 epoch.
- Task counts at 25,002 rows per data worker: drawn `qa` 6,307 (25.2%) plus 884 `qa_no_question` fallbacks (3.5%) =
  28.7%, i.e. the ordered 30% with the no-question pages redrawn as other tasks — exactly the law's health rule.
  Start-up lines present: `[mm-qa]` 129,285 pages / 509,818 questions; `[mm-val]` 73,216 pages (8,473 chart tables +
  64,743 number-line targets), target cap 512.
- Speed 47–52 s/step, stable over 24.9 h; no requeue, no OOM, no traceback in the log.
- Capacity at launch time: 19 GPUs free cluster-wide, 3.1 T free disk (floor 200 G).

## Code changed this wake (the tick commits it)
- None. No source file was edited. The only new artefact is the symlink `expQ/qgen/D_s2/model` →
  `expQ/firstshot/D/model`, which exists so the control's wiring-check output lands under `expQ/qgen/**` as the law
  requires (it is a read-only pointer to the control model, not a copy).
- `docs/qv_results.md` rewritten: the paired number-recall table (job 200036), the provisional caveat on the ceiling
  read, and what is queued behind the training.

## Deviation from the law to record (no rule relaxed)
- The law's arms table says the recall reads run "QV and D in ONE job per set". The control's rebuilds were produced
  on 2026-12-14 by campaign firstshot (jobs 198524 / 198525) and are on disk, so one job per set with both models is
  no longer possible. Job 200735 runs the new model's two passes in one job and pairs against those files; the nine
  code md5s and the node exclusion match the control's job exactly (checked above), which is what the rule protects.
  This is cheaper (1.6 GPU-h against the 2 GPU-h budgeted), not more expensive.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE. Budget spent: 24.9 of 40 GPU-h on the arm, ~0.1 on the control wiring
check, 0 on the three CPU reads; the next wake commits at most 2.6 more (the two queued reads).
