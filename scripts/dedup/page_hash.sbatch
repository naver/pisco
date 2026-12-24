#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/dedup/page_hash_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/dedup/page_hash_%j.out
# Train-vs-eval overlap check (image difference hash + question strings). CPU only, no model.
# Exit 3 = the known-positive control failed. Usage: page_hash.sbatch [LIMIT=0]   (smoke: page_hash.sbatch 40)
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
LIMIT=${1:-0}
echo "FACTORS kind=dedup version=3 limit=$LIMIT max_dist=100 bits=1024 min_corr=0.95"
echo "node $(hostname)"
md5sum scripts/dedup/page_hash.py | cut -c1-8,33-
OUT=/beegfs/scratch/user/hdejean/pisco/expQ/dedup/run_${SLURM_JOB_ID}
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/dedup/page_hash.py --out "$OUT" --limit "$LIMIT" --num_proc 8 ${EXTRA:+--extra $EXTRA}
