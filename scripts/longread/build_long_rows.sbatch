#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/build_long_rows_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/build_long_rows_%j.out
# Campaign longread, arm F: build the long-row finetune set (CPU). See scripts/longread/build_long_rows.py.
#   expmon launch --exp longread --stage F_build --time … -- scripts/longread/build_long_rows.sbatch TAG [PER_SIZE=1000] [SIZES=10,20,40] [ROWS=20000]
#   smoke: … build_long_rows.sbatch smoke_v2 20 10,20,40 20000 2000   (every 10th row, all sources, 60 long rows; decides nothing)
# Output data/longread_TAG/ (+ long_rows.json); map cache in data/longread_TAG.tmp/.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
TAG=${1:?tag, e.g. docpages_v1}; PER=${2:-1000}; SIZES=${3:-10,20,40}; ROWS=${4:-20000}; SMOKE=${5:-0}
echo "FACTORS kind=build_long_rows arm=F tag=$TAG per_size=$PER sizes=$SIZES rows=$ROWS smoke=$SMOKE keep=4"
md5sum scripts/longread/build_long_rows.py
pixi run python -u scripts/longread/build_long_rows.py --out data/longread_$TAG --per_size $PER --sizes $SIZES --rows $ROWS \
  --smoke $SMOKE --num_proc ${SLURM_CPUS_PER_TASK:-4}
RC=$?; du -sh data/longread_$TAG 2>/dev/null; echo "=== EXIT CODE $RC ==="; exit $RC
