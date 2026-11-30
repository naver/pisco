#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/eval_seq_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/eval_seq_%j.out
# Campaign longdoc, arm U repeat: run scripts/longdoc/eval_mnt.sbatch on SEVERAL sets of one model / mode, in order, in
# ONE job (one cell). Each eval is exactly the eval_mnt cell it replaces (same launcher, same env, same output name),
# so its result pairs with a single-set cell; the eval launcher's per-job done markers make a requeue resume after the
# last finished set.
#   expmon launch --exp longdoc --stage U --env MNT=512 --env PX=1003520 … scripts/longdoc/eval_seq.sbatch \
#       MODEL MODE [KEY=VAL …] SET [KEY=VAL …] SET …      (a KEY=VAL token exports KEY for every later set)
# Exit code: the last failing set's, else 0; every set runs even if an earlier one failed.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
MODEL=$1; MODE=$2; shift 2
[[ -z "$MODEL" || -z "$MODE" || $# -eq 0 ]] && { echo "usage: eval_seq.sbatch MODEL MODE [KEY=VAL …] SET …"; exit 2; }
md5sum scripts/longdoc/eval_seq.sbatch scripts/longdoc/eval_mnt.sbatch
RC=0; n=0
for a in "$@"; do
  if [[ "$a" != /* && "$a" == [A-Z]*=* ]]; then export "$a"; echo "eval_seq: export $a"; continue; fi
  n=$((n + 1))
  echo "=== eval_seq set $n: $a  (TOPK=${TOPK:-} CML=${CML:-} DML=${DML:-} KEEPF=${KEEPF:-} KEEPM=${KEEPM:-} MNT=${MNT:-})"
  bash scripts/longdoc/eval_mnt.sbatch "$MODEL" "$MODE" "" "$a"; r=$?
  echo "=== eval_seq set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== EXIT CODE $RC ==="; exit $RC
