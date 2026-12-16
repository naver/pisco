#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/nested/ft_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/nested/ft_%j.out
# Matryoshka cheap test (docs/matryoshka.md): a SHORT finetune with the recipe of the reference finetune
# (scripts/rebuild/ft.sbatch P 42: 28k rows, bs 1 x accum 64, lr 2e-5, bf16, 1,003,520 px, start expQ/rebuild/P/model).
#   ft_nested.sbatch <ctl|nested> [STEPS=60]     ctl = strides [1] (plain batches), nested = strides [1,2,4]
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=${1:?ctl|nested}; STEPS=${2:-60}
case $ARM in ctl) STR='[1]';; nested) STR='[1,2,4]';; *) echo "arm ctl|nested"; exit 2;; esac
OUT=$R/expQ/nested/${ARM}_s42_steps$STEPS; [[ -f $OUT/model/config.json ]] && { echo "$OUT/model exists"; exit 3; }
mkdir -p $OUT
DATA=$R/data/mm_ft_docpages_20k_1m_teacher:20000,$R/data/mm_ft_natural_8k_teacher:8000
echo "FACTORS kind=ft_nested arm=$ARM strides=$STR max_steps=$STEPS seed=42 start=rebuild/P rows=28000 bs=1 accum=64 lr=2e-5 px=1003520"
echo "node $(hostname)"; git rev-parse --short HEAD; md5sum pisco/train.py pisco/model.py pisco/mm_collator.py scripts/nested/*.py | cut -c1-8,33-
pixi run python -u scripts/nested/train_nested.py --config-path=$R/pisco/configs --config-name=finetune_mm hydra.run.dir="$OUT" \
  model_name_or_path=$R/expQ/rebuild/P/model "data.training_dataset='$DATA'" data.samples=28000 \
  hf_training.per_device_train_batch_size=1 hf_training.gradient_accumulation_steps=64 \
  hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 \
  ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null \
  ++hf_training.max_steps=$STEPS collator_class=nested_budget.NestedFineTuningCollator \
  "+collator_kwargs.nested_strides=$STR" 2>&1 | tee $OUT/stdout.txt
RC=${PIPESTATUS[0]}; echo "=== LOSS ==="; grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" <(tr '\r' '\n' < $OUT/stdout.txt) | tail -8
echo "=== EXIT CODE $RC ==="; exit $RC
