#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/evalcheck/gpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/evalcheck/gpu_%j.out
# Evaluation check, GPU steps: gpu.sbatch <python file, repo-relative> [args...]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
S=$1; shift
echo "FACTORS kind=evalcheck script=$(basename $S) args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-140)"
nvidia-smi -L; git rev-parse --short HEAD
md5sum $S pisco/model.py pisco/mm_collator.py scripts/eval_mm_docqa.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u $S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
