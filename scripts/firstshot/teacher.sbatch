#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/teacher_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/teacher_%j.out
# Teacher text for the first-shot stage-2 set (uncompressed Qwen3.5-4B in vLLM, one GPU).
# Usage: teacher.sbatch <transcribe|describe> <DATA_DIR> <START> <END> <OUT_JSONL>
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache VLLM_DISABLE_COMPILE_CACHE=1
export C_INCLUDE_PATH=/usr/local/cuda/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
ls /usr/local/cuda/include/cuda.h || { echo "!! no cuda.h on $(hostname)"; exit 2; }
nvidia-smi -L
WHAT=${1:?transcribe|describe}
echo "FACTORS kind=teacher what=$WHAT data=$(basename $2) rows=$3-$4"
case $WHAT in
  transcribe) S=scripts/firstshot/teacher_transcribe_vllm.py ;;
  describe)   S=scripts/teacher_describe_vllm.py ;;
  *) echo "unknown $WHAT"; exit 2 ;;
esac
md5sum $S pisco/mm_tasks.py | cut -c1-8,33-
pixi run --manifest-path /beegfs/scratch/user/hdejean/Reranking/vllm_env/pixi.toml python -u $S \
  --data "$2" --start $3 --end $4 --out "$5"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
