#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/nested/nll_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/nested/nll_%j.out
#   nll_nested.sbatch [STEPS=60] [N=300]: answer NLL of the two short finetunes at full / half / quarter budget
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
STEPS=${1:-60}; N=${2:-300}; D=$R/expQ/nested
echo "FACTORS kind=nll_nested steps=$STEPS n=$N strides=1,2,4"; echo "node $(hostname)"; md5sum scripts/nested/*.py | cut -c1-8,33-
pixi run python -u scripts/nested/nll_nested.py --runs ctl=$D/ctl_s42_steps$STEPS nested=$D/nested_s42_steps$STEPS \
  --n $N --max_seen_rows $((STEPS * 64)) --out $D/nll_steps${STEPS}_n$N.json
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
