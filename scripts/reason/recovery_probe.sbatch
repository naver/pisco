#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/reason/recovery_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/reason/recovery_%j.out
# Recovery probe (docs/latent_reasoning_review.md shortlist rank 2; inference only): a reasoning chain as text vs as
# <MEM> slots vs absent vs equal-token truncations, answer NLL + greedy accuracy, reference finetune 184778.
# Exit 0 = health OK, 3 = health FAIL (text chain does not beat no chain).
#   expmon launch --exp reason --stage probe -p gpu-be --exclude 'homer-[005-009],homer-[011-014],homer-017,homer-019' --ok-exit 3 scripts/reason/recovery_probe.sbatch [N=500] [SETS=gsm8k,stratos]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
N=${1:-500}; SETS=${2:-gsm8k,stratos}
OUT=$R/expQ/reason/recovery_${SLURM_JOB_ID}
if [[ -f "$OUT/recovery.json" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]] && grep -q '"go"' "$OUT/recovery.json" && [[ $(grep -c '"go"' "$OUT/recovery.json") -ge $(echo "$SETS" | tr ',' '\n' | wc -l) ]]; then echo "requeue: $OUT/recovery.json complete"; exit 0; fi
echo "FACTORS kind=probe arm=recovery n_per_set=$N sets=$SETS model=ft_mm_4b_184778 piece=224"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD
md5sum scripts/eval_mm_docqa.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py scripts/reason/recovery_probe.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/reason/recovery_probe.py --out "$OUT" --n "$N" --sets "$SETS"
RC=$?
echo "=== EXIT CODE $RC ==="; exit $RC
