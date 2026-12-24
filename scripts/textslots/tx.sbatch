#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/tx_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/tx_%j.out
# Campaign textslots: page transcription by the uncompressed Qwen3.5-4B in vLLM (one GPU), for rows with `doc_images`.
#   expmon launch --exp textslots --stage tx --time … scripts/textslots/tx.sbatch <DATA_DIR> <START> <END> <OUT_JSONL> [more args]
#   check (100 pages already transcribed by the HF path):
#     … scripts/textslots/tx.sbatch eval_data/mm_docqa_1500_1m 0 1500 expQ/textslots/gate0/tx_vllm_100.jsonl --topk 4 --only_keys expQ/textslots/gate0/keys_100.json
# Resumes on requeue (pages already in the output are skipped). Exit 4 = more than 2% empty transcriptions.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache VLLM_DISABLE_COMPILE_CACHE=1
export C_INCLUDE_PATH=/usr/local/cuda/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
ls /usr/local/cuda/include/cuda.h || { echo "!! no cuda.h on $(hostname)"; exit 2; }
nvidia-smi -L
DATA=${1:?data dir}; START=${2:?start row}; END=${3:?end row}; OUT=${4:?out jsonl}; shift 4
echo "FACTORS kind=transcribe_vllm data=$(basename $DATA) rows=$START-$END px=stored max_new_tokens=1024 extra=$(echo "$*" | sed 's#[^ ]*/##g' | tr ' ' '_')"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
md5sum scripts/textslots/transcribe_ft_vllm.py scripts/textslots/tx.sbatch | cut -c1-8,33-
pixi run --manifest-path /beegfs/scratch/user/hdejean/Reranking/vllm_env/pixi.toml python -u scripts/textslots/transcribe_ft_vllm.py \
  --data "$DATA" --start "$START" --end "$END" --out "$OUT" "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
