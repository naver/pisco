#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/health_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/lowrate/health_%j.out
# Campaign lowrate: the health read the law demands next to every score (CPU only, no GPU). Runs the shared
# scripts/longdoc/cell_health.py (RUN, never edited) over the finished result files given.
#   expmon launch --exp lowrate --stage H --time 0:30:00 scripts/lowrate/health.sbatch NAME FILE [FILE …]
# Per file: n, rows judged, judge_unparseable, judge, answers at the 512-token cap (count and %), max decoder
# prompt tokens, total mems_used, judge per source bucket. Output: expQ/lowrate/health/NAME.json
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
NAME=$1; shift
[[ -z "$NAME" || $# -eq 0 ]] && { echo "usage: health.sbatch NAME FILE [FILE …]"; exit 2; }
for f in "$@"; do [[ -f "$f" ]] || { echo "health: missing file $f"; exit 3; }; done
mkdir -p expQ/lowrate/health
echo "FACTORS kind=health arm=H name=$NAME cap=512 n_files=$#"
md5sum scripts/lowrate/health.sbatch scripts/longdoc/cell_health.py | cut -c1-8,33-
.pixi/envs/default/bin/python -I scripts/longdoc/cell_health.py --cap 512 \
  --json expQ/lowrate/health/"$NAME".json "$@"; rc=$?
echo "=== EXIT CODE $rc ==="; exit $rc
