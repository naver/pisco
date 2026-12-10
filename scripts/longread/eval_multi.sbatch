#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/eval_multi_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/eval_multi_%j.out
# Campaign longread: several models in ONE cell (CAMP_MAX_CELLS 30). Groups are split by a lone `::`; each group
# `MODEL MODE [KEY=VAL …] SET …` runs scripts/longdoc/eval_seq.sbatch UNCHANGED in its own bash (its KEY=VAL exports end
# with the group), so every result file is the one a single-model eval_seq cell writes. Then scripts/longdoc/cell_health.py
# (unedited) on every file THIS job judged (<eval dir>/.done/<file>.<JID>.judge). Exit: last failing group's rc, else health's.
#   expmon launch --exp longread … -- scripts/longread/eval_multi.sbatch M1 pisco SET … :: M2 pisco KEY=VAL SET …
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R; J=${SLURM_JOB_ID:-local}
echo "FACTORS kind=eval_multi groups=$(( $(printf '%s\n' "$@" | grep -cx '::') + 1 )) MNT=${MNT:-} PX=${PX:-}"
echo "node $(hostname)"; git rev-parse --short HEAD; md5sum scripts/longread/eval_multi.sbatch | cut -c1-8,33-
RC=0; G=(); D=()
run() { (( ${#G[@]} >= 3 )) || { echo "eval_multi: bad group '${G[*]}'"; RC=2; return; }
  [[ ${G[1]} == base ]] && D+=("$R/expQ/base_qwen35_4b/eval") || D+=("$(dirname "${G[0]}")/eval")
  echo "=== eval_multi group: ${G[*]}"; bash ${EVAL_SEQ:-scripts/longdoc/eval_seq.sbatch} "${G[@]}"; local r=$?
  echo "=== eval_multi group rc=$r"; (( r )) && RC=$r; }
for a in "$@"; do if [[ $a == :: ]]; then run; G=(); else G+=("$a"); fi; done; run
F=(); for d in $(printf '%s\n' "${D[@]}" | sort -u); do for m in "$d"/.done/*."$J".judge; do [[ -f $m ]] && F+=("$d/$(basename "$m" ".$J.judge")"); done; done
echo "eval_multi: ${#F[@]} judged file(s) for health"; H=0
(( ${#F[@]} )) && { .pixi/envs/default/bin/python -I scripts/longdoc/cell_health.py --cap "${MNT:-512}" \
  --json "$R/expQ/longread/health_multi_$J.json" "${F[@]}" || H=$?; }
(( RC == 0 )) && RC=$H; echo "=== EXIT CODE $RC ==="; exit $RC
