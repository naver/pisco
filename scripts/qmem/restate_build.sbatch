#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/restate_build_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/restate_build_%j.out
# Campaign qmem, arm QR (restate-then-answer; campaign_qmem/CAMPAIGN.md gate 4). CPU only, nothing trains:
#   1. scripts/qmem/restate_strip.py --selftest (the read-side stripper the arm's reads use)
#   2. scripts/qmem/restate_build.py: data/qmem_restate_{docpages,natural} = the finetune sets with ONE column changed
#      (mistral_label := "Question: <q>\nAnswer: <label>"), copy checked column by column, then EVERY training row
#      through the finetune's own collator (compress_query, question rate 2): prompt <= 1024, label restated.
#   expmon launch --exp qmem --stage QR_build -p gpu-be --gres=gpu:0 -c 16 --mem 64G -t <T> scripts/qmem/restate_build.sbatch [LIMIT]
# Exit 0 = PASS (the finetune may start: chain it with --dependency afterok); 3 = a check failed; 4 = selftest failed.
# Requeue-safe: a finished set is reused (checked again), a cut save is renamed <dest>.VOID_partial_<t>.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LIMIT=${1:-}
[[ -z "$LIMIT" || "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "LIMIT must be a positive integer"; exit 2; }
echo "FACTORS kind=data_build arm=QR restate=1 query_rate=2 limit=${LIMIT:-all}"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0} cpus ${SLURM_CPUS_PER_TASK:-?}"
git rev-parse --short HEAD; git status --short pisco/ scripts/qmem/ | head
md5sum pisco/mm_collator.py pisco/collator.py pisco/mm_utils.py pisco/model.py scripts/qmem/restate_build.py \
  scripts/qmem/restate_strip.py scripts/qmem/restate_build.sbatch | cut -c1-8,33-
python3 -I scripts/qmem/restate_strip.py --selftest || { echo "=== EXIT CODE 4 ==="; exit 4; }
pixi run python -u scripts/qmem/restate_build.py --workers ${SLURM_CPUS_PER_TASK:-8} ${LIMIT:+--limit $LIMIT}
RC=$?
du -sh data/qmem_restate_docpages data/qmem_restate_natural 2>/dev/null
echo "=== EXIT CODE $RC ==="; exit $RC
