#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=2:30:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/health_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/health_%j.out
# Campaign longread, arm C health: runs scripts/longdoc/cell_health.py UNCHANGED on named eval files once each is
# JUDGED by the job that writes it (eval_mm_4b.sh marker <dir>/.done/<file>.<JID>.judge). Waits up to WAIT_MIN minutes
# (default 120) for the markers, then checks every file that exists; exit 1 if a marker never came. CPU only.
#   expmon launch --exp longread --stage C_health … scripts/longread/health.sbatch JID:FILE [JID:FILE …]
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R
[[ $# -ge 1 ]] || { echo "health: give JID:FILE pairs"; exit 2; }
echo "FACTORS kind=health arm=C files=$# cap=${CAP:-512}"; echo "node $(hostname)"; git rev-parse --short HEAD
md5sum scripts/longdoc/cell_health.py scripts/longread/health.sbatch | cut -c1-8,33-
END=$(( $(date +%s) + ${WAIT_MIN:-120} * 60 )); MISS=1
while (( MISS > 0 && $(date +%s) < END )); do MISS=0
  for p in "$@"; do f=${p#*:}; [[ -f "$(dirname "$f")/.done/$(basename "$f").${p%%:*}.judge" ]] || MISS=$((MISS + 1)); done
  (( MISS > 0 )) && sleep 60; done
F=(); for p in "$@"; do f=${p#*:}; m="$(dirname "$f")/.done/$(basename "$f").${p%%:*}.judge"
  [[ -f "$m" ]] && echo "judged: $f" || echo "NOT JUDGED (no $m)"; [[ -f "$f" ]] && F+=("$f"); done
OUT=$R/expQ/longread/health_${SLURM_JOB_ID:-local}.json; rc=0
[[ ${#F[@]} -gt 0 ]] && { .pixi/envs/default/bin/python -I scripts/longdoc/cell_health.py --cap "${CAP:-512}" --json "$OUT" "${F[@]}" || rc=$?; }
(( MISS > 0 && rc == 0 )) && rc=1; echo "wrote $OUT"; echo "=== EXIT CODE $rc ==="; exit $rc
