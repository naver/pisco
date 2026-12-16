#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/widthprobe/eval_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/widthprobe/eval_%j.out
# Width probe of the compressor (docs/matryoshka.md, MatFormer section): the reference finetune read with a fraction of
# the compressor's feed-forward neurons, no training; eval and judge scripts unchanged, same flags as the reference.
#   expmon launch --exp widthprobe --stage eval scripts/probes/eval_width.sbatch <FRAC> [MODE=top|first] [LIMIT] [DATA]
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
export WIDTH_FRAC=${1:?fraction of feed-forward neurons kept}; export WIDTH_MODE=${2:-top}; LIMIT=${3:-}
DATA=${4:-eval_data/mm_docqa_1500_1m}; CKPT=${CKPT:-expQ/rebuild/ft_P_s42/model}
D=expQ/widthprobe/${WIDTH_MODE}${WIDTH_FRAC/./}_$(basename $(dirname $CKPT)); mkdir -p $D/eval
OUTJ=$D/eval/mm_docqa_pisco_px1003520_$(basename $DATA).json
LIM=""; [[ -n "$LIMIT" ]] && { LIM="--limit $LIMIT"; OUTJ="${OUTJ%.json}_lim${LIMIT}.json"; }
echo "FACTORS kind=eval_width frac=$WIDTH_FRAC mode=$WIDTH_MODE ckpt=$(basename $(dirname $CKPT)) data=$(basename $DATA) limit=${LIMIT:-all}"; nvidia-smi -L
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/probes/eval_width.py --mode pisco --checkpoint_path $CKPT \
  --data_path $DATA --output_path $OUTJ --topk_docs 4 --image_max_pixels 1003520 --max_new_tokens 32 $LIM
RC=$?
if [[ $RC -eq 0 ]]; then
  pixi run python -u scripts/judge_mm_docqa.py "$OUTJ" --prompt rubric --judge_model Qwen/Qwen3-8B || RC=4
fi
echo "=== EXIT CODE $RC ==="; exit $RC
