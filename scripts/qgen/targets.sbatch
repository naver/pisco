#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/targets_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/targets_%j.out
# Value targets for stage 2 (chart data tables, number lists; uncompressed Qwen3.5-4B in vLLM, one GPU).
# Env TARGETS_EXTRA = extra generator args (e.g. "--model Qwen/Qwen3.5-9B --idx_file <json>").
# Usage: targets.sbatch <OUT_DIR> <name>=<task>=<DATA_DIR>[#<START>:<END>] [...]     task = table | numbers
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache VLLM_DISABLE_COMPILE_CACHE=1
export C_INCLUDE_PATH=/usr/local/cuda/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
ls /usr/local/cuda/include/cuda.h >/dev/null || { echo "!! no cuda.h on $(hostname)"; exit 2; }
OUT=${1:?out dir}; shift
echo "FACTORS kind=value_targets out=$(basename $OUT) sets=$(echo $@ | tr ' ' ',' | sed 's#/beegfs[^,#]*/##g' | cut -c1-150)"
md5sum scripts/qgen/gen_targets_vllm.py | cut -c1-8,33-
RC=0
for SPEC in "$@"; do
  IFS== read -r NAME TASK REST <<< "$SPEC"; IDX=""
  if [[ "$REST" == *#* ]]; then DATA=${REST%%#*}; RG=${REST#*#}; IDX="--start ${RG%%:*} --end ${RG#*:}"; else DATA=$REST; fi
  pixi run --manifest-path /beegfs/scratch/user/hdejean/Reranking/vllm_env/pixi.toml python -u scripts/qgen/gen_targets_vllm.py \
    --task "$TASK" --data "$DATA" $IDX ${TARGETS_EXTRA:-} --out "$OUT/$NAME.jsonl" || RC=1
done
echo "=== EXIT CODE $RC ==="; exit $RC
