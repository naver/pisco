#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=0:45:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/bidi_check_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/bidi_check_%j.out
# Campaign bidi, gate 0(b) and 0(c): scripts/bidi/bidi_check.py on one A100 (two models of 8B parameters in fp32 are
# loaded one after the other). Arguments go to the script.
#   expmon launch --exp bidi --stage G0 -p gpu-be --exclude='homer-[005-009]' scripts/bidi/bidi_check.sbatch [--model DIR]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
echo "FACTORS kind=bidi_check args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-120)"
nvidia-smi -L; git rev-parse --short HEAD
md5sum scripts/bidi/bidi_check.py scripts/bidi/bidi_pisco.py pisco/model.py scripts/eval_mm_docqa.py | cut -c1-8,33-
pixi run python -u scripts/bidi/bidi_check.py "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
