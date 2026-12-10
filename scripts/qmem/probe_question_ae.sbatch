#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/probeR_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/probeR_%j.out
# Campaign qmem, probe R (campaign_qmem/CAMPAIGN.md arm R; decides nothing): the question compressed alone at question
# rates 4 / 8 / 16 / 32, read back by the stage-2 start model expQ/rebuild/P/model in the AE format; plain-text repeat
# control. N questions spread over each house eval set (documents, photos, text). Exit 0 = health OK, 3 = health FAIL.
#   expmon launch --exp qmem --stage R -p gpu-be --exclude 'homer-[005-009],homer-[011-014],homer-017,homer-019' --ok-exit 3 --time … scripts/qmem/probe_question_ae.sbatch [N=100]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
N=${1:-100}
OUT=$R/expQ/qmem/probeR_${SLURM_JOB_ID}
if [[ -f "$OUT/probeR.json" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/probeR.json exists"; exit 0; fi
echo "FACTORS kind=probe arm=R n_per_set=$N qrates=4,8,16,32 model=rebuild_P px=1003520"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py | head
md5sum scripts/eval_mm_docqa.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py scripts/qmem/probe_question_ae.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/qmem/probe_question_ae.py --out "$OUT" --n "$N"
RC=$?
echo "=== EXIT CODE $RC ==="; exit $RC
