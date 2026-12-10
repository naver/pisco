#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/health_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/health_%j.out
# Campaign qcomp: health of eval result files (CAMPAIGN.md "Health per arm" + the share of answers at the cap, bar 5%).
# Runs scripts/longdoc/cell_health.py UNCHANGED (run-only here) on every *.json of each EVAL_DIR: rows, rows judged,
# judge_unparseable, judge, answers at the cap (Qwen3.5 tokenizer, padding/truncation off, len >= cap - 2), prompt
# max, mems_used total, judge per source. CPU only (a tokenizer, seconds per file); the login node never runs it.
#   expmon launch --exp qcomp --stage H … scripts/qcomp/health_q.sbatch EVAL_DIR [EVAL_DIR …]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
[[ $# -ge 1 ]] || { echo "health_q: give at least one eval dir"; exit 2; }
F=()
for d in "$@"; do
  [[ -d "$d" ]] || { echo "health_q: missing dir $d"; exit 2; }
  for f in "$d"/*.json; do [[ -f "$f" && "$(basename "$f")" != health_* && "$f" != *.kept_* ]] && F+=("$f"); done
done
[[ ${#F[@]} -gt 0 ]] || { echo "health_q: no result files under $*"; exit 2; }
CAP=${CAP:-512}   # answers with >= CAP-2 tokens count as "at the cap" (env CAP, default 512)
echo "FACTORS kind=health arm=Q files=${#F[@]} cap=$CAP"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD
md5sum scripts/longdoc/cell_health.py scripts/qcomp/health_q.sbatch | cut -c1-8,33-
OUT=$R/expQ/qcomp/health_${SLURM_JOB_ID}.json
.pixi/envs/default/bin/python -I scripts/longdoc/cell_health.py --cap "$CAP" --json "$OUT" "${F[@]}"; rc=$?
echo "wrote $OUT"; echo "=== EXIT CODE $rc ==="; exit $rc
