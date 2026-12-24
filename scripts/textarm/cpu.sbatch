#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/cpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/cpu_%j.out
# Campaign textarm, CPU steps (never on the login node): cpu.sbatch <python file, repo-relative> [args...]
#   expmon launch --exp textarm --stage G0 scripts/textarm/cpu.sbatch scripts/textarm/cut_count.py --out expQ/textarm/gate0/cut_count.json
#   expmon launch --exp textarm --stage G0 scripts/textarm/cpu.sbatch scripts/textarm/dryrun_ft.py --set text12k=data/textarm_text_ft_12k_teacher …
#   also runs the frozen tools as they are: scripts/firstshot/build_text_ft.py, scripts/dedup/page_hash.py, scripts/paired_judge.py
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
S=${1:?python file, repo-relative}; shift
[[ -f "$S" ]] || { echo "missing $S"; exit 2; }
echo "FACTORS kind=textarm_cpu script=$(basename $S) args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-120)"
git rev-parse --short HEAD
md5sum $S pisco/mm_collator.py pisco/collator.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u $S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
