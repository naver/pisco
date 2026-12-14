#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/rank_topk_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/rank_topk_%j.out
# Campaign lowrate, retrieval arm: ColQwen2 ranks each row's own pages, then the top-K sets are built.
# Usage: rank_topk.sbatch <eval_data set name> [K list=4,8] [LIMIT=0]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache TOKENIZERS_PARALLELISM=false
SET=${1:?set}; K=${2:-4,8}; LIM=${3:-0}
OUT=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/rank_${SET}${LIM:+_lim$LIM}; [[ "$LIM" == 0 ]] && OUT=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/rank_${SET}
echo "FACTORS kind=rank_topk set=$SET k=$K limit=$LIM retriever=colqwen2-v1.0-hf"
md5sum scripts/lowrate/rank_topk.py scripts/build_mm_eval_retrieved.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/lowrate/rank_topk.py rank --data eval_data/$SET --out $OUT --limit $LIM || exit 1
[[ "$LIM" == 0 ]] && { env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/lowrate/rank_topk.py build --data eval_data/$SET --out $OUT --k $K || exit 1; }
echo "=== EXIT CODE 0 ==="
