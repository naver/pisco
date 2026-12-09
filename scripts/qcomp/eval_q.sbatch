#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/eval_q_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qcomp/eval_q_%j.out
# Campaign qcomp, gate 2 reads of ONE arm-Q model (campaign_qcomp/CAMPAIGN.md): the shared eval_mm_4b.sh, run
# unchanged, on every set in order, in ONE job (one node, one code). Each set is exactly the single eval_mm_4b.sh cell
# it replaces (same env, same output name), so it pairs with the control's twin. eval_mm_4b.sh's per-job done markers
# make a requeue resume after the last finished set.
#   full:  expmon launch --exp qcomp --stage Q_eval --env MNT=512 --env PX=1003520 … scripts/qcomp/eval_q.sbatch MODEL
#   smoke: … scripts/qcomp/eval_q.sbatch expQ/qcomp/ft_qd_s42_smoke20/model 20      (files *_lim20.json)
# Sets, decision first (env per set; MNT / PX come from the launch):          control twin
#   1 documents  mm_docqa_1500_1m              QD=1                           expQ/longread/ctl_P_s<seed>/eval/
#   2 photos     mm_naturalqa_1500             QD=1                           idem (longread arm C)
#   3 text       text_mrqa_ood_1500            QD=1 CML=4096                  idem
#   4 mixed      slotcheck_docqa_imgtext_500   QD=1 TOPK=8 CML=2048 (no CHUNK) expQ/qcomp/ctl_P_s<seed>/eval/
#   5 documents  QD=0   (the training's effect without the question: keeps the index)
#   6 text       QD=0 CML=4096   (text with the prefix is outside the finetune's rows)
# Exit code: the last failing set's, else 0; every set runs even if an earlier one failed.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
MODEL=${1:?arm-Q model dir}; LIMIT=${2:-}
[[ -f "$MODEL/config.json" ]] || { echo "eval_q: missing model $MODEL"; exit 2; }
grep -qE '^ *query_dependent: true' "$(dirname "$MODEL")/training_config.yaml" \
  || { echo "eval_q: $(dirname "$MODEL")/training_config.yaml has no query_dependent: true (not an arm-Q model)"; exit 2; }
[[ "${MNT:-}" == "512" && "${PX:-}" == "1003520" ]] \
  || { echo "eval_q: launch with --env MNT=512 --env PX=1003520 (got MNT='${MNT:-}' PX='${PX:-}')"; exit 2; }
for v in QD CHUNK CML TOPK; do [[ -n "${!v:-}" ]] && { echo "eval_q: $v is set per set here; do not pass it"; exit 2; }; done
[[ -z "$LIMIT" || "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "eval_q: LIMIT must be a positive integer"; exit 2; }
D=$R/eval_data
SETS=(
  "QD=1 TOPK=4 CML= $D/mm_docqa_1500_1m"
  "QD=1 TOPK=4 CML= $D/mm_naturalqa_1500"
  "QD=1 TOPK=4 CML=4096 $D/text_mrqa_ood_1500"
  "QD=1 TOPK=8 CML=2048 $D/slotcheck_docqa_imgtext_500"
  "QD=0 TOPK=4 CML= $D/mm_docqa_1500_1m"
  "QD=0 TOPK=4 CML=4096 $D/text_mrqa_ood_1500"
)
echo "FACTORS kind=eval_q arm=Q model=$(basename "$(dirname "$MODEL")") limit=${LIMIT:-all} mnt=$MNT px=$PX sets=6"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/qcomp/eval_q.sbatch | cut -c1-8,33-
RC=0; n=0
for spec in "${SETS[@]}"; do
  read -r -a A <<< "$spec"; DATA=${A[-1]}; unset 'A[-1]'
  n=$((n + 1))
  echo "=== eval_q set $n: ${spec}"   # CML= (empty) = eval_mm_4b.sh's default 256 and no _cml suffix
  env "${A[@]}" bash eval_mm_4b.sh "$MODEL" pisco "$LIMIT" "$DATA"; r=$?
  echo "=== eval_q set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== HEALTH (exceeds lines in this log; must be 0) ==="
grep -a -c "exceeds --decoder_max_length" "$R/expQ/qcomp/eval_q_${SLURM_JOB_ID}.out"
echo "=== EXIT CODE $RC ==="; exit $RC
