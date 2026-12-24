#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/label_check_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/label_check_%j.out
# Campaign textarm: the uncompressed decoder (Qwen3.5-4B) answers finetune rows from the RAW pages, with the same
# script, prompt, 48-token cap and 4-document cut as the finetune's teacher labels (scripts/relabel_mm_teacher.py, run
# as a tool, never edited), at 1,003,520 px.
#   check <SRC> <OUT> [N]   gate 0 (d): the first N rows (default 100), then the share of answers that contain the
#                           stored answer (scripts/textarm/label_agree.py, bar BAR, default 0.70; exit 4 below it)
#                           e.g. check data/textarm_pagetype_ft_4k expQ/textarm/gate0/label_check_pagetype
#   label <SRC> <OUT>       the training labels of a whole set: <OUT> = <SRC>_teacher (takes --time ~ rows x 1.1 s)
#                           e.g. label data/textarm_pagetype_ft_4k data/textarm_pagetype_ft_4k_teacher
#   (text rows are labelled by the frozen scripts/firstshot/relabel_text.sbatch)
#   check on a set that is ALREADY relabelled (it has a gold_label column, e.g. data/textarm_text_ft_12k_teacher):
#   no new answers are generated (the relabel script refuses a second gold_label column, job 204827); the share is
#   read on the set's own two label columns, first N rows. Needs no GPU: launch it with --gres=gpu:0.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=1
MODE=${1:?check|label}; SRC=${2:?source set}; OUT=${3:?output dir}; N=${4:-100}; BAR=${BAR:-0.70}
[[ -d "$SRC" ]] || { echo "missing $SRC"; exit 2; }
echo "FACTORS kind=label_$MODE src=$(basename $SRC) n=$([[ $MODE == check ]] && echo $N || echo all) px=1003520 cap=48 bar=$BAR"
echo "node $(hostname) git $(git rev-parse --short HEAD)"
md5sum scripts/relabel_mm_teacher.py pisco/collator.py scripts/textarm/label_agree.py scripts/textarm/label_check.sbatch | cut -c1-8,33-
A=(--src "$SRC" --out "$OUT" --shard 0 --n_shards 1 --topk_docs 4 --max_new_tokens 48 --image_max_pixels 1003520)
case $MODE in
  check)
    if /usr/bin/grep -q '"gold_label"' "$SRC/train/dataset_info.json" 2>/dev/null; then
      echo "source is already relabelled (gold_label column): reading its own labels, first $N rows"
      mkdir -p "$OUT"
      pixi run python -u scripts/textarm/label_agree.py "$SRC" --n $N --bar $BAR --out "$OUT/label_agree.json"; RC=$?
      echo "=== EXIT CODE $RC ==="; exit $RC
    fi
    [[ -e "$OUT/shard_00" ]] && { echo "refusing: $OUT/shard_00 exists (rename it VOID_<tag> to redo)"; exit 3; }
    pixi run python -u scripts/relabel_mm_teacher.py "${A[@]}" --limit $N || { echo "=== EXIT CODE 1 ==="; exit 1; }
    pixi run python -u scripts/textarm/label_agree.py "$OUT/shard_00" --bar $BAR --out "$OUT/label_agree.json"; RC=$? ;;
  label)
    [[ -e "$OUT/dataset_dict.json" ]] && { echo "refusing: $OUT is already a finished set"; exit 3; }
    pixi run python -u scripts/relabel_mm_teacher.py "${A[@]}" \
      && pixi run python -u scripts/relabel_mm_teacher.py --src "$SRC" --out "$OUT" --merge; RC=$? ;;
  *) echo "first argument must be check or label"; exit 2 ;;
esac
echo "=== EXIT CODE $RC ==="; exit $RC
