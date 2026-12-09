#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/bench_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/bench_%j.out
# Campaign qcomp, arm X (cost line, decides nothing; campaign_qcomp/CAMPAIGN.md):
#  (1) scripts/bench_compress_cost.py, unchanged: one documents page, no question, Qwen3.5-4B, 1,003,520 px, rate 8;
#  (2) scripts/qcomp/bench_qd.py: compression time per QUESTION (all its pages, one compress call), query_dependent
#      off / on, documents / photos / text, one GPU, one process. A stored index costs 0 ms at question time.
#   expmon launch --exp qcomp --stage X -p gpu-be --exclude=homer-[005-009] --time … scripts/qcomp/bench_qd.sbatch [N=30]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache TOKENIZERS_PARALLELISM=false
N=${1:-30}
OUT=$R/expQ/qcomp/bench_${SLURM_JOB_ID}; mkdir -p "$OUT"
if [[ -f "$OUT/bench_qd.json" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/bench_qd.json exists"; exit 0; fi
echo "FACTORS kind=bench arm=X n_per_set=$N px=1003520 rate=8 model=ft_P_s42 sets=mm_docqa_1500_1m,mm_naturalqa_1500,text_mrqa_ood_1500"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/qcomp/ | head
md5sum scripts/qcomp/bench_qd.py scripts/bench_compress_cost.py scripts/eval_mm_docqa.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py | cut -c1-8,33-
echo "=== (1) bench_compress_cost.py (unchanged) ==="
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/bench_compress_cost.py --models Qwen/Qwen3.5-4B \
  --data eval_data/mm_docqa_1500_1m --pixels 1003520 --rate 8 --out "$OUT/compress_cost.json"
RC1=$?
echo "=== (2) bench_qd.py ==="
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/qcomp/bench_qd.py --out "$OUT" --n "$N"
RC=$?
echo "bench_compress_cost exit $RC1"
echo "=== EXIT CODE $RC ==="; exit $RC
