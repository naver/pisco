#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_pages_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_pages_%j.out
# First-shot stage-2 set: 25k scans / infographics / screenshots / screens / tables / diagrams (CPU, no model).
# Usage: build_pages.sbatch [SCALE=1.0] [TAG=]     (smoke: build_pages.sbatch 0.01 _smoke)
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
SCALE=${1:-1.0}; TAG=${2:-}
echo "FACTORS kind=build what=firstshot_pages scale=$SCALE tag=${TAG:-none}"
echo "node $(hostname)"
md5sum scripts/firstshot/build_pages.py scripts/mm_data_utils.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/firstshot/build_pages.py \
  --out /beegfs/scratch/user/hdejean/pisco/data/firstshot_pages${TAG} --scale "$SCALE"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
