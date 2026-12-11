#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/relabel_text_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/relabel_text_%j.out
# First-shot arm T: teacher answers for the 4,000 text question rows (same script, prompt, 48-token cap and 4-document
# cut as the finetune's teacher labels). Usage: relabel_text.sbatch <SRC> <OUT>
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=1
echo "FACTORS kind=relabel what=firstshot_text src=$(basename $1)"
md5sum scripts/relabel_mm_teacher.py pisco/collator.py | cut -c1-8,33-
pixi run python -u scripts/relabel_mm_teacher.py --src "$1" --out "$2" --shard 0 --n_shards 1 --topk_docs 4 --max_new_tokens 48 \
  && pixi run python -u scripts/relabel_mm_teacher.py --src "$1" --out "$2" --merge
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
