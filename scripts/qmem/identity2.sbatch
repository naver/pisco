#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:10:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/identity2_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/identity2_%j.out
# Campaign qmem, the identity check across merge 9ac6bf7 widened to every set gate 3 pairs (campaign_qmem/CAMPAIGN.md,
# md5 rule; verifier 2026-12-14 18:02: the first check, 196494, covered documents with the question plain only).
# The shared eval_mm_4b.sh, run unchanged, LIMIT=100 JUDGE=0 (predictions only), on today's code, vs the file each gate
# pairs with (written on the code before the merge), same query_ids:
#   1 control, photos, plain           vs expQ/longread/ctl_P_s42/eval/  (longread arm C)
#   2 control, text,   plain CML=4096  vs idem
#   3 control, mixed,  plain TOPK=8 CML=2048 vs expQ/qcomp/ctl_P_s42/eval/ (195763)
#   4 arm Q,   documents, question as slots (QC=1, rate 8)          vs expQ/qmem/ft_qc_s42/eval/ (196240)
#   5 arm Q,   text,      question as slots (QC=1, rate 8) CML=4096 vs idem
# Models through fresh symlinks (expQ/qmem/id_merge_P_s42/model -> the control, id_merge_Q_s42/model -> arm Q), so no
# recorded eval dir gets a new file. PASS per read = 100/100 identical predictions and <MEM> counts
# (scripts/qmem/identity_read.py). Usage: expmon launch --exp qmem --stage identity3 --env MNT=512 --env PX=1003520 … THIS
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
[[ "${MNT:-}" == "512" && "${PX:-}" == "1003520" ]] \
  || { echo "identity2: launch with --env MNT=512 --env PX=1003520 (got MNT='${MNT:-}' PX='${PX:-}')"; exit 2; }
for v in QC QCR QD CHUNK CML TOPK RAW DML JUDGE; do [[ -n "${!v:-}" ]] && { echo "identity2: $v is set per read here; do not pass it"; exit 2; }; done
P=$R/expQ/qmem/id_merge_P_s42/model; Q=$R/expQ/qmem/id_merge_Q_s42/model
[[ -f $P/config.json && -f $Q/config.json ]] || { echo "identity2: missing symlinked model ($P or $Q)"; exit 2; }
D=$R/eval_data; C=$R/expQ/longread/ctl_P_s42/eval; M=$R/expQ/qcomp/ctl_P_s42/eval; AQ=$R/expQ/qmem/ft_qc_s42/eval
# "env | model | data | new file (name eval_mm_4b.sh writes) | reference file"
READS=(
  "QC=0|$P|$D/mm_naturalqa_1500|$R/expQ/qmem/id_merge_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_naturalqa_1500_lim100.json|$C/mm_docqa_pisco_px1003520_mnt512_mm_naturalqa_1500.json"
  "QC=0 CML=4096|$P|$D/text_mrqa_ood_1500|$R/expQ/qmem/id_merge_P_s42/eval/mm_docqa_pisco_px1003520_cml4096_mnt512_text_mrqa_ood_1500_lim100.json|$C/mm_docqa_pisco_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json"
  "QC=0 TOPK=8 CML=2048|$P|$D/slotcheck_docqa_imgtext_500|$R/expQ/qmem/id_merge_P_s42/eval/mm_docqa_pisco_k8_px1003520_cml2048_mnt512_slotcheck_docqa_imgtext_500_lim100.json|$M/mm_docqa_pisco_k8_px1003520_cml2048_mnt512_slotcheck_docqa_imgtext_500.json"
  "QC=1|$Q|$D/mm_docqa_1500_1m|$R/expQ/qmem/id_merge_Q_s42/eval/mm_docqa_pisco_px1003520_qc_mnt512_mm_docqa_1500_1m_lim100.json|$AQ/mm_docqa_pisco_px1003520_qc_mnt512_mm_docqa_1500_1m.json"
  "QC=1 CML=4096|$Q|$D/text_mrqa_ood_1500|$R/expQ/qmem/id_merge_Q_s42/eval/mm_docqa_pisco_px1003520_cml4096_qc_mnt512_text_mrqa_ood_1500_lim100.json|$AQ/mm_docqa_pisco_px1003520_cml4096_qc_mnt512_text_mrqa_ood_1500.json"
)
echo "FACTORS kind=identity2 limit=100 mnt=$MNT px=$PX reads=${#READS[@]}"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py eval_mm_4b.sh | head
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/qmem/identity2.sbatch scripts/qmem/identity_read.py | cut -c1-8,33-
RC=0; n=0; pass=0
for spec in "${READS[@]}"; do
  IFS='|' read -r ENVS MODEL DATA NEW REF <<< "$spec"
  read -r -a E <<< "$ENVS"
  n=$((n + 1))
  echo "=== identity2 read $n: $ENVS $(basename "$(dirname "$MODEL")") $(basename "$DATA")"
  if [[ -f "$NEW" ]]; then echo "exists (requeue), reusing $NEW"; r=0
  else env -u QC -u QCR "${E[@]}" JUDGE=0 bash eval_mm_4b.sh "$MODEL" pisco 100 "$DATA"; r=$?; fi
  echo "=== identity2 read $n eval rc=$r"
  if [[ $r -eq 0 && -f "$NEW" ]]; then
    python3 -I scripts/qmem/identity_read.py "$NEW" "$REF"; r=$?
    echo "=== identity2 read $n identity rc=$r"
    [[ $r -eq 0 ]] && pass=$((pass + 1))
  elif [[ $r -eq 0 ]]; then echo "=== identity2 read $n: eval rc 0 but no $NEW"; r=1   # code review 2026-12-15
  fi
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== HEALTH (lines in this log; each must be 0) ==="
echo "exceeds: $(grep -a -c 'exceeds --decoder_max_length' "$R/expQ/qmem/identity2_${SLURM_JOB_ID}.out")"
echo "Error 802: $(grep -a -c 'Error 802' "$R/expQ/qmem/identity2_${SLURM_JOB_ID}.out")"
echo "RESULT identity_pass=$pass/$n"
echo "=== EXIT CODE $RC ==="; exit $RC
