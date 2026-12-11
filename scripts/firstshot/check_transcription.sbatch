#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/check_tr_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/check_tr_%j.out
# Teacher transcription quality / length statistics (CPU). Usage: check_transcription.sbatch <DATA_DIR> <JSONL> [--no_ref]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HUB_OFFLINE=1
echo "FACTORS kind=check_transcription data=$(basename $1) jsonl=$(basename $2) ${3:+ref=none}"
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/firstshot/check_transcription.py --data "$1" --jsonl "$2" $3
