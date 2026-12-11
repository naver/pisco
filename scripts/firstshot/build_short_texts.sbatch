#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_short_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_short_%j.out
# First-shot stage-2 set: 10k short texts (questions + short passages), CPU. Usage: build_short_texts.sbatch [N=10000] [TAG=]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
N=${1:-10000}; TAG=${2:-}
echo "FACTORS kind=build what=firstshot_short_texts n=$N tag=${TAG:-none}"
md5sum scripts/firstshot/build_short_texts.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/firstshot/build_short_texts.py \
  --out /beegfs/scratch/user/hdejean/pisco/data/firstshot_short_texts${TAG} --n "$N"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
