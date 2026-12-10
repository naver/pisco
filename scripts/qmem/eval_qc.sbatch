#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/eval_qc_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/eval_qc_%j.out
# Campaign qmem, reads of ONE model with the question as <MEM>s (campaign_qmem/CAMPAIGN.md): the shared eval_mm_4b.sh,
# run unchanged, on every set in order, in ONE job (one node, one code). Each set is exactly the single eval_mm_4b.sh
# cell it replaces (same env, same output name), so it pairs with the control's twin (same name without _qc).
# eval_mm_4b.sh's per-job done markers make a requeue resume after the last finished set.
#   arm A (zero-shot, model = expQ/qmem/zs_P_s4<2|3>/model, a symlink to the control):
#          expmon launch --exp qmem --stage A --env MNT=512 --env PX=1003520 … scripts/qmem/eval_qc.sbatch MODEL A
#   arm Q (model trained with collator_kwargs.compress_query: true):  … scripts/qmem/eval_qc.sbatch MODEL Q
#   smoke: … scripts/qmem/eval_qc.sbatch MODEL A 20      (files *_lim20.json; plumbing only, never a score)
#   arm Q2: add --env QCR=<rate> (applies to the QC=1 sets only)
# Sets, decision first (env per set; MNT / PX / QCR come from the launch):     control twin
#   A,Q 1 documents  mm_docqa_1500_1m            QC=1                         expQ/longread/ctl_P_s<seed>/eval/
#   A,Q 2 photos     mm_naturalqa_1500           QC=1                         idem (longread arm C)
#   A,Q 3 text       text_mrqa_ood_1500          QC=1 CML=4096                idem
#   Q   4 mixed      slotcheck_docqa_imgtext_500 QC=1 TOPK=8 CML=2048         expQ/qcomp/ctl_P_s<seed>/eval/
#   Q   5 documents  QC=0  (the question back in plain text: does the plain path survive? reported, decides nothing)
#   Q   6 text       QC=0 CML=4096
# Exit code: the last failing set's, else 0; every set runs even if an earlier one failed.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
MODEL=${1:?model dir}; ARM=${2:?A or Q}; LIMIT=${3:-}
[[ -f "$MODEL/config.json" ]] || { echo "eval_qc: missing model $MODEL"; exit 2; }
case $ARM in
  A) [[ "$MODEL" == $R/expQ/qmem/zs_P_s4[23]/model ]] || { echo "eval_qc: arm A reads expQ/qmem/zs_P_s4{2,3}/model only"; exit 2; } ;;
  Q) grep -qE '^ *compress_query: true' "$(dirname "$MODEL")/training_config.yaml" \
       || { echo "eval_qc: $(dirname "$MODEL")/training_config.yaml has no compress_query: true (not an arm-Q model)"; exit 2; } ;;
  *) echo "eval_qc: arm must be A or Q"; exit 2 ;;
esac
[[ "${MNT:-}" == "512" && "${PX:-}" == "1003520" ]] \
  || { echo "eval_qc: launch with --env MNT=512 --env PX=1003520 (got MNT='${MNT:-}' PX='${PX:-}')"; exit 2; }
for v in QC QD CHUNK CML TOPK RAW DML; do [[ -n "${!v:-}" ]] && { echo "eval_qc: $v is set per set here; do not pass it"; exit 2; }; done
[[ -z "$LIMIT" || "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "eval_qc: LIMIT must be a positive integer"; exit 2; }
D=$R/eval_data
SETS=(
  "QC=1 TOPK=4 CML= $D/mm_docqa_1500_1m"
  "QC=1 TOPK=4 CML= $D/mm_naturalqa_1500"
  "QC=1 TOPK=4 CML=4096 $D/text_mrqa_ood_1500"
)
[[ $ARM == Q ]] && SETS+=(
  "QC=1 TOPK=8 CML=2048 $D/slotcheck_docqa_imgtext_500"
  "QC=0 TOPK=4 CML= $D/mm_docqa_1500_1m"
  "QC=0 TOPK=4 CML=4096 $D/text_mrqa_ood_1500"
)
echo "FACTORS kind=eval_qc arm=$ARM model=$(basename "$(dirname "$MODEL")") limit=${LIMIT:-all} mnt=$MNT px=$PX qcr=${QCR:-8} sets=${#SETS[@]}"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py eval_mm_4b.sh | head
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/qmem/eval_qc.sbatch | cut -c1-8,33-
RC=0; n=0
for spec in "${SETS[@]}"; do
  read -r -a A <<< "$spec"; DATA=${A[-1]}; unset 'A[-1]'
  n=$((n + 1))
  echo "=== eval_qc set $n: ${spec}"   # CML= (empty) = eval_mm_4b.sh's default 256 and no _cml suffix
  if [[ "${A[0]}" == "QC=0" ]]; then
    env -u QCR -u QC "${A[@]:1}" bash eval_mm_4b.sh "$MODEL" pisco "$LIMIT" "$DATA"; r=$?
  else
    env "${A[@]}" bash eval_mm_4b.sh "$MODEL" pisco "$LIMIT" "$DATA"; r=$?
  fi
  echo "=== eval_qc set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== HEALTH (lines in this log; each must be 0) ==="
echo "exceeds: $(grep -a -c 'exceeds --decoder_max_length' "$R/expQ/qmem/eval_qc_${SLURM_JOB_ID}.out")"
echo "Error 802: $(grep -a -c 'Error 802' "$R/expQ/qmem/eval_qc_${SLURM_JOB_ID}.out")"
echo "=== EXIT CODE $RC ==="; exit $RC
