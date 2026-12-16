#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/check_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/check_%j.out
# Question data, check pass (with / without the image). Usage: check.sbatch <GEN_DIR> <name>=<DATA_DIR> [...]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache VLLM_DISABLE_COMPILE_CACHE=1
export C_INCLUDE_PATH=/usr/local/cuda/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
G=${1:?gen dir}; shift
echo "FACTORS kind=qgen_check gen=$(basename $G) sets=$(echo $@ | sed 's#=[^ ]*##g' | tr ' ' ',')"
md5sum scripts/qgen/check_questions_vllm.py | cut -c1-8,33-
RC=0
for SPEC in "$@"; do
  NAME=${SPEC%%=*}; DATA=${SPEC#*=}
  pixi run --manifest-path /beegfs/scratch/user/hdejean/Reranking/vllm_env/pixi.toml python -u scripts/qgen/check_questions_vllm.py \
    --data "$DATA" --gen "$G/$NAME.jsonl" --out "$G/${NAME}_checked.jsonl" || RC=1
done
echo "=== EXIT CODE $RC ==="; exit $RC
