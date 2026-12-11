#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/inventory_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/inventory_%j.out
# First-shot stage-2 set: what is on disk and what the_cauldron can supply. CPU only, no model.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache TOKENIZERS_PARALLELISM=false
echo "FACTORS kind=inventory"
md5sum scripts/firstshot/inventory.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/firstshot/inventory.py --out expQ/firstshot/inventory_${SLURM_JOB_ID}.json
