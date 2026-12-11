#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/cpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/cpu_%j.out
# First-shot set, CPU steps: cpu.sbatch <script under scripts/firstshot> [args...]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
S=$1; shift
echo "FACTORS kind=firstshot_cpu script=$S args=$(echo "$*" | tr ' ' '_' | cut -c1-120)"
md5sum scripts/firstshot/$S pisco/mm_collator.py pisco/collator.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/firstshot/$S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
