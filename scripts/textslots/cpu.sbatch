#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/cpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/cpu_%j.out
# Campaign textslots, CPU steps: cpu.sbatch <script under scripts/textslots> [args...]
#   expmon launch --exp textslots --stage build scripts/textslots/cpu.sbatch build_ft_imgtext.py --tx '…' --out data/textslots_ft_imgtext_20k
#   expmon launch --exp textslots --stage G0b   scripts/textslots/cpu.sbatch tx_check.py check --vllm … --out …
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
S=$1; shift
echo "FACTORS kind=textslots_cpu script=$S args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-120)"
echo "node $(hostname)"
md5sum scripts/textslots/$S pisco/mm_collator.py pisco/collator.py pisco/mm_utils.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/textslots/$S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
