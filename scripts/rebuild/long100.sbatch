#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/long100_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/long100_%j.out
# Campaign rebuild, gate 1 for arm W: build eval_data/rebuild_long100 (100 untrained pdfa pages of >= 1,536 tokens), CPU.
#   expmon launch --exp rebuild --stage W_long100_build -p gpu-be --gres=gpu:0 … scripts/rebuild/long100.sbatch [SCAN] [TAG] [N]
#   smoke: … long100.sbatch 3000 _smoke 5
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SCAN=${1:-60000}; TAG=${2:-}; N=${3:-100}
echo "FACTORS kind=build arm=W_long100_build scan=$SCAN tag=${TAG:-none} n=$N min_tokens=1536"
echo "node $(hostname) git $(git rev-parse --short HEAD)"
md5sum scripts/rebuild/build_long100.py scripts/rebuild/long100.sbatch pisco/collator.py pisco/mm_utils.py | cut -c1-8,33-
OUT=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/long100_${SLURM_JOB_ID}${TAG}
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/rebuild/build_long100.py --out "$OUT" --scan "$SCAN" \
  --tag "$TAG" --n "$N"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
