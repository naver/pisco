#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/g0_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/g0_%j.out
# Campaign qcomp, feasibility gate G0 (campaign_qcomp/CAMPAIGN.md): query_dependent on / off through
# MultimodalFineTuningCollator.example_chunks on 20 rows each of the documents / photos finetune sets and the text eval
# set (+ 20 rows of the documents eval set, reported only), PX 1,003,520, rate 8, start model expQ/rebuild/P/model.
# Exit 0 = PASS, 3 = gate FAIL (documents slot inflation > 5%), 4 = counter FAIL, 5 = plumbing / placement FAIL.
#   expmon launch --exp qcomp --stage G0 -p gpu-be --exclude=homer-[005-009] --time … scripts/qcomp/shakeout.sbatch [N=20]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
N=${1:-20}
OUT=$R/expQ/qcomp/g0_${SLURM_JOB_ID}
if [[ -f "$OUT/g0.json" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/g0.json exists"; exit 0; fi
echo "FACTORS kind=probe arm=G0 n_per_set=$N px=1003520 rate=8 model=rebuild_P sets=docpages_ft,natural_ft,text_mrqa_ood,mm_docqa_1500_1m"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/qcomp/ | head
md5sum scripts/qcomp/shakeout.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py pisco/collator.py | cut -c1-8,33-
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/qcomp/shakeout.py --out "$OUT" --n "$N"
RC=$?
echo "=== EXIT CODE $RC ==="; exit $RC
