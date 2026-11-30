#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/build_mmlb_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/build_mmlb_%j.out
# Campaign longdoc, arm U repeat (owner REQUEST 2026-11-30): build the MMLongBench-Doc page sets at 10 / 40 pages, the
# closed-book set and the needle set (CPU; downloads the source inside the job). See scripts/longdoc/build_mmlb.py.
# Usage: build_mmlb.sbatch [SUFFIX=]   (SUFFIX=_smoke for a test build)
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache TOKENIZERS_PARALLELISM=false
SFX=${1:-}
echo "FACTORS kind=build_long arm=U sets=mmlb_pages_p10,p40,closedbook,needle_pages suffix=${SFX:-none} source=MMLongBench-Doc px=1003520"
md5sum scripts/longdoc/build_mmlb.py scripts/longdoc/longdoc_build.py
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/longdoc/build_mmlb.py --suffix "$SFX" --workers ${SLURM_CPUS_PER_TASK:-4}
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
