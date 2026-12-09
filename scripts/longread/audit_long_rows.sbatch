#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/audit_long_rows_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/audit_long_rows_%j.out
# Campaign longread, arm F1: the long-row set through the real finetune collator (CPU, no weights).
#   expmon launch --exp longread --stage F1 --time … -- scripts/longread/audit_long_rows.sbatch TAG [DML=6144] [N_LONG=0 (all)] [N_SAME=200]
# Writes data/longread_TAG/audit.json; the gate numbers are read from it (CAMPAIGN.md "Feasibility gate").
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
TAG=${1:?tag}; DML=${2:-6144}; NL=${3:-0}; NS=${4:-200}
echo "FACTORS kind=audit_long_rows arm=F1 tag=$TAG dml=$DML topk=40 n_long=$NL n_same=$NS"
md5sum scripts/longread/audit_long_rows.py scripts/longread/build_long_rows.py pisco/mm_collator.py
pixi run python -u scripts/longread/audit_long_rows.py data/longread_$TAG --dml $DML --topk 40 --n_long $NL \
  --n_same $NS --workers ${SLURM_CPUS_PER_TASK:-4}
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
