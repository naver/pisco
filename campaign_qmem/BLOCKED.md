## Restart the restate-then-answer training: 2 more jobs than the campaign's cap of 30, no extra GPU-hours
In plain words: if you say yes, the last training round you approved today (the model writes the question back, then answers) starts about 1 hour later instead of never; it needs 2 more SLURM jobs than the campaign's limit of 30 but no GPU-hours beyond the ≈ 16 you already approved.

**What happened.** The data-build job of this round (job 199391, CPU only) wrote the training data correctly:
`data/qmem_restate_docpages` (20,000 rows) and `data/qmem_restate_natural` (8,000 rows), copy check PASS on both (every
column but the answer equal to the source; answers = `Question: <q>\nAnswer: <label>`). Its second check — every
training row through the finetune's own collator (the code that builds batches): prompt ≤ 1,024 tokens, answer
restated — crashed on all 28,000 rows. Cause: a bug in the CHECK, not in the data or in training code. The check set
its length limit to 100,000; the collator pads to a multiple of 64; transformers 5.5.0 refuses a limit that is not a
multiple of 64 (`tokenization_utils_base.py:2381-2391`: "truncation length (100000) is not a multiple of
pad_to_multiple_of (64)"). The finetune itself uses 1,024 = 16 × 64, so it is not affected. Fixed in one line
(`scripts/qmem/restate_build.py`: 100000 → 131072 = 2,048 × 64). The chained finetune (job 199392) waits on the failed
build, so SLURM can never start it.

**Why you are asked.** The law (CAMPAIGN.md "Budget and caps") says any relaunch of a job of this round is your
question first: 29 of the 30 allowed jobs are used. The round now needs the check (job 30), the finetune (job 31) and
the reads (job 32).

**Options**
| option | jobs used | GPU-hours | result |
|---|---|---|---|
| A. allow 32 jobs; re-run the check, then the finetune chained on it | 32 | 0 more (check is CPU, ≈ 10 min; finetune 12.5 + reads ≈ 3.4 were in the ≈ 16 approved) | gate 4 read ≈ 1 day after the restart |
| B. close the round without training | 29 | 0 | the campaign closes on "no at question rates 8 and 2" |

**Recommendation: A**, 0 extra GPU-hours (CPU check ≈ 10 min; the finetune and reads are the ones you approved
2026-12-15 19:59). It weakens no judge, guard or hard rule (the full row check runs before training, unchanged), and can
be undone (`expmon kill`). Executed exactly as written:
1. `expmon kill 199392`, then `expmon verdict 199392 void "never started: its parent build 199391 failed (afterok can never be met)"`.
2. `expmon launch --exp qmem --stage QR_build --after-commit -p gpu-be --gres gpu:0 -c 16 --mem 50G -t 0:30:00 -x 'homer-[005-009]' scripts/qmem/restate_build.sbatch`
   (`--time` = 8:19 measured in 199391 × 3, rounded; `--mem` = MaxRSS 32.8 GB × 1.5; it reuses the written data and
   checks it again).
3. `expmon launch --exp qmem --stage QR --parent <job of step 2> --dependency afterok:<job of step 2> --after-commit -p gpu -C gpu_a100 --gres gpu:1 -c 8 --mem 48G -t 16:00:00 --requeue scripts/qmem/ft_qr.sbatch 42`
   (the recipe of job 199392, unchanged).
4. Law: "Cells ≤ 30" becomes "Cells ≤ 32 (owner, for the QR check relaunch)"; the reads stay one job (job 32).
