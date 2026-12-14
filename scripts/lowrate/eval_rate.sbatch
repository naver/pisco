#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/eval_rate_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/eval_rate_%j.out
# Campaign lowrate: scripts/longdoc/eval_seq.sbatch with the inference rate and a row limit. Runs SEVERAL sets of one
# model / mode in order, in ONE job, each through the shared eval_mm_4b.sh (judge chained; its per-job done markers make
# a requeue resume after the last finished set).
#   expmon launch --exp lowrate --stage <arm> --env MNT=512 --env PX=1003520 [--env RATE=4] [--env LIMIT=20] … \
#       scripts/lowrate/eval_rate.sbatch MODEL MODE [KEY=VAL …] SET [KEY=VAL …] SET …
#   RATE  = eval_mm_4b.sh's 5th argument (--image_compr_rate; files get _r<RATE>); unset = the checkpoint's rate (8)
#   LIMIT = eval_mm_4b.sh's 3rd argument (first N rows; own file name)
#   a KEY=VAL token (TOPK, CML, DML, PX, …) exports KEY for every later set. Exit: the last failing set's rc, else 0.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
MODEL=$1; MODE=$2; shift 2
[[ -z "$MODEL" || -z "$MODE" || $# -eq 0 ]] && { echo "usage: eval_rate.sbatch MODEL MODE [KEY=VAL …] SET …"; exit 2; }
[[ "${MNT:-}" =~ ^[0-9]+$ ]] || { echo "eval_rate: set env MNT (the campaign regime is 512)"; exit 2; }
export MNT
echo "eval_rate: RATE=${RATE:-ckpt} LIMIT=${LIMIT:-all} MNT=$MNT PX=${PX:-}"
md5sum scripts/lowrate/eval_rate.sbatch eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py pisco/model.py pisco/mm_collator.py | cut -c1-8,33-
RC=0; n=0
for a in "$@"; do
  if [[ "$a" != /* && "$a" == [A-Z]*=* ]]; then export "$a"; echo "eval_rate: export $a"; continue; fi
  n=$((n + 1))
  echo "=== eval_rate set $n: $a  (RATE=${RATE:-} LIMIT=${LIMIT:-} TOPK=${TOPK:-} CML=${CML:-} DML=${DML:-} PX=${PX:-} MNT=$MNT)"
  bash eval_mm_4b.sh "$MODEL" "$MODE" "${LIMIT:-}" "$a" "${RATE:-}"; r=$?
  echo "=== eval_rate set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== EXIT CODE $RC ==="; exit $RC
