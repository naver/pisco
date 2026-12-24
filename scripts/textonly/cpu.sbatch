#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textonly/cpu_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textonly/cpu_%j.out
# Campaign textonly, CPU steps (never on the login node): cpu.sbatch <python file, repo-relative> [args...]
#   expmon launch --exp textonly --stage G0 scripts/textonly/cpu.sbatch scripts/textonly/overlap_check.py --out expQ/textonly/gate0/overlap.json
#   expmon launch --exp textonly --stage G0 scripts/textonly/cpu.sbatch scripts/textonly/build_check.py expQ/textonly/ft_F_s42_smoke20 --log expQ/textonly/ft_to_<job>.out
#   also runs the frozen tools as they are: scripts/paired_judge.py A B
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
S=${1:?python file, repo-relative}; shift
[[ -f "$S" ]] || { echo "missing $S"; exit 2; }
echo "FACTORS kind=textonly_cpu script=$(basename $S) args=$(echo "$*" | sed 's#/beegfs[^ ]*/##g' | tr ' ' '_' | cut -c1-120)"
git rev-parse --short HEAD
md5sum $S pisco/collator.py scripts/paired_judge.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u $S "$@"
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
