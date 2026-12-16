#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/cpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/cpu_%j.out
# Question data, CPU steps (never on the login node): cpu.sbatch <python file, repo-relative> [args...]
#   merge: cpu.sbatch scripts/qgen/merge_questions.py --gen data/qgen/full --out data/qgen/merged <name>=<dir> ...
#   tests: cpu.sbatch test_mm_qa_collator.py
#   dry run: cpu.sbatch scripts/qgen/dryrun_qa.py --qa data/qgen/merged/qa.jsonl --out expQ/qgen/dryrun.json
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
S=$1; shift
echo "FACTORS kind=qgen_cpu script=$(basename $S) args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-120)"
git rev-parse --short HEAD
md5sum $S pisco/mm_collator.py pisco/mm_qa_collator.py 2>/dev/null | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u $S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
