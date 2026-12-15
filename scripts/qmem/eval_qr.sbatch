#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/eval_qr_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/eval_qr_%j.out
# Campaign qmem, arm QR reads (restate-then-answer; campaign_qmem/CAMPAIGN.md gate 4), ONE job, one node, one code.
# Each read = arm Q2's eval_qc.sbatch read of the same set (the shared eval_mm_4b.sh run unchanged, same env, same
# output name) with the restatement removed BEFORE the judge:
#   1. eval_mm_4b.sh with JUDGE=0                 (generation only; writes the file and its .gen done marker)
#   2. scripts/qmem/restate_strip.py FILE          (in place; the raw generation kept as prediction_restate_raw)
#   3. scripts/eval_mm_docqa.py --rescore FILE     (EM / F1 / ANLS on the stripped answer; no model)
#   4. eval_mm_4b.sh again with JUDGE=1            (reuses the generation by its done marker, judges in place)
# A LIMIT-20 smoke of the whole chain on documents runs first (files *_lim20.json); it aborts the job (exit 5) if the
# stripped file is not judged on 20 / 20 rows. Then the reads, decision first:
#   1 documents QC=1  2 photos QC=1  3 text QC=1 CML=4096  4 mixed QC=1 TOPK=8 CML=2048   (QCR=2: arm Q2's rate)
#   5-7 the CONTROL ft_P_s42 read fresh, question plain, on photos / text CML=4096 / mixed TOPK=8 CML=2048, through
#       expQ/qmem/ctl_qr_P_s42/model (a symlink, so no recorded eval dir gets a file); plain eval_mm_4b.sh chain, no
#       strip: the guards pair on the same code, job and node (owner REQUEST 2026-12-15 20:10, "plus the control read")
#   8 documents QC=0  9 text QC=0 CML=4096   (the question back in plain text; reported, decides nothing)
#  10 documents QC=1 on the step-100 snapshot expQ/qmem/ft_qr_s<seed>_step100/checkpoint-100 (preview)
# then scripts/qmem/restate_read.py (RESULT line). Requeue: eval_mm_4b.sh's markers + an idempotent strip resume.
#   expmon launch --exp qmem --stage QR_read --parent <ft jid> --env MNT=512 --env PX=1003520 --env QCR=2 -p gpu-be \
#     -x '<exclude>' --mem 16G -t <T> scripts/qmem/eval_qr.sbatch expQ/qmem/ft_qr_s42/model
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
MODEL=${1:?model dir}
[[ "$MODEL" == /* ]] || MODEL=$R/$MODEL
[[ -f "$MODEL/config.json" ]] || { echo "eval_qr: missing model $MODEL"; exit 2; }
MD=$(dirname "$MODEL")
grep -qE '^ *compress_query: true' "$MD/training_config.yaml" && grep -qE '^ *query_compr_rate: 2$' "$MD/training_config.yaml" \
  && grep -qF 'data/qmem_restate_docpages' "$MD/training_config.yaml" \
  || { echo "eval_qr: $MD/training_config.yaml is not an arm-QR model (compress_query, rate 2, restate data)"; exit 2; }
[[ "${MNT:-}" == "512" && "${PX:-}" == "1003520" && "${QCR:-}" == "2" ]] \
  || { echo "eval_qr: launch with --env MNT=512 --env PX=1003520 --env QCR=2 (got MNT='${MNT:-}' PX='${PX:-}' QCR='${QCR:-}')"; exit 2; }
for v in QC QD CHUNK CML TOPK RAW DML JUDGE; do [[ -n "${!v:-}" ]] && { echo "eval_qr: $v is set per read here; do not pass it"; exit 2; }; done
SNAP=${MD}_step100/checkpoint-100
CTLM=$R/expQ/qmem/ctl_qr_P_s42/model   # -> expQ/rebuild/ft_P_s42/model, the control of gate 4
[[ -f "$CTLM/config.json" ]] || { echo "eval_qr: missing control symlink $CTLM"; exit 2; }
D=$R/eval_data
DOCS=mm_docqa_pisco_px1003520
SETS=(   # env... DATA FILE-PREFIX MODEL
  "QC=1 TOPK=4 CML= $D/mm_docqa_1500_1m ${DOCS}_qc2_mnt512 $MODEL"
  "QC=1 TOPK=4 CML= $D/mm_naturalqa_1500 ${DOCS}_qc2_mnt512 $MODEL"
  "QC=1 TOPK=4 CML=4096 $D/text_mrqa_ood_1500 ${DOCS}_cml4096_qc2_mnt512 $MODEL"
  "QC=1 TOPK=8 CML=2048 $D/slotcheck_docqa_imgtext_500 mm_docqa_pisco_k8_px1003520_cml2048_qc2_mnt512 $MODEL"
  "QC=0 TOPK=4 CML= $D/mm_naturalqa_1500 ${DOCS}_mnt512 $CTLM"
  "QC=0 TOPK=4 CML=4096 $D/text_mrqa_ood_1500 ${DOCS}_cml4096_mnt512 $CTLM"
  "QC=0 TOPK=8 CML=2048 $D/slotcheck_docqa_imgtext_500 mm_docqa_pisco_k8_px1003520_cml2048_mnt512 $CTLM"
  "QC=0 TOPK=4 CML= $D/mm_docqa_1500_1m ${DOCS}_mnt512 $MODEL"
  "QC=0 TOPK=4 CML=4096 $D/text_mrqa_ood_1500 ${DOCS}_cml4096_mnt512 $MODEL"
  "QC=1 TOPK=4 CML= $D/mm_docqa_1500_1m ${DOCS}_qc2_mnt512_checkpoint-100 $SNAP"
)
echo "FACTORS kind=eval_qr arm=QR model=$(basename "$MD") mnt=$MNT px=$PX qcr=$QCR restate_strip=1 sets=${#SETS[@]}"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py eval_mm_4b.sh scripts/qmem/ | head
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/judge_prompts.py scripts/paired_judge.py \
  pisco/model.py pisco/mm_collator.py scripts/qmem/eval_qr.sbatch scripts/qmem/restate_strip.py scripts/qmem/restate_read.py | cut -c1-8,33-
# one read: env spec, data, file prefix, model, [limit] -> rc. A read of the control ($CTLM) is the plain
# eval_mm_4b.sh chain (generation + judge in one call, as its recorded files were made): no restatement to strip.
one() {
  local spec=$1 data=$2 pre=$3 model=$4 lim=${5:-} r
  local -a V E
  read -r -a V <<< "$spec"
  local out="$(dirname "$model")/eval/${pre}_$(basename "$data")${lim:+_lim$lim}.json"
  if [[ "${V[0]}" == "QC=0" ]]; then E=(env -u QCR -u QC "${V[@]:1}"); else E=(env "${V[@]}"); fi
  if [[ "$model" == "$CTLM" ]]; then
    "${E[@]}" JUDGE=1 bash eval_mm_4b.sh "$model" pisco "$lim" "$data"; r=$?
    [[ $r -eq 0 && ! -f "$out" ]] && { echo "!! control eval rc 0 but no $out"; return 1; }
    [[ -f "$out" ]] && python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["summary"]; print("control judged:", s.get("judge"), "unparseable:", s.get("judge_unparseable"), "compress_query:", s.get("compress_query"))' "$out"
    return $r
  fi
  "${E[@]}" JUDGE=0 bash eval_mm_4b.sh "$model" pisco "$lim" "$data"; r=$?
  [[ $r -ne 0 ]] && { echo "!! generation rc=$r"; return $r; }
  [[ -f "$out" ]] || { echo "!! eval rc 0 but no $out"; return 1; }
  python3 -I scripts/qmem/restate_strip.py "$out" || return 6
  pixi run python -u scripts/eval_mm_docqa.py --rescore "$out" --output_path "$out" --data_path - > /dev/null || return 7
  "${E[@]}" JUDGE=1 bash eval_mm_4b.sh "$model" pisco "$lim" "$data"; r=$?
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["summary"]; print("judged:", s.get("judge"), "unparseable:", s.get("judge_unparseable"), "strip:", s.get("restate_strip"))' "$out"
  return $r
}
echo "=== eval_qr smoke: documents, 20 rows, the whole chain ==="
read -r -a S0 <<< "${SETS[0]}"
one "${S0[*]:0:3}" "${S0[3]}" "${S0[4]}" "${S0[5]}" 20 || { echo "=== EXIT CODE 5 (smoke) ==="; exit 5; }
SM="$MD/eval/${S0[4]}_$(basename "${S0[3]}")_lim20.json"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); r=d["records"]; assert len(r)==20 and all(x.get("judge") in (0,1) for x in r) and "restate_strip" in d["summary"], "smoke not judged on 20/20"' "$SM" \
  || { echo "=== EXIT CODE 5 (smoke check) ==="; exit 5; }
RC=0; n=0
for spec in "${SETS[@]}"; do
  read -r -a A <<< "$spec"
  n=$((n + 1))
  echo "=== eval_qr set $n: ${spec}"
  if [[ ! -f "${A[5]}/config.json" ]]; then echo "!! missing model ${A[5]} (step-100 snapshot lost?): set skipped"; RC=8; continue; fi
  one "${A[*]:0:3}" "${A[3]}" "${A[4]}" "${A[5]}"; r=$?
  echo "=== eval_qr set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
echo "=== READ-OUT ==="
python3 -I scripts/qmem/restate_read.py --model_dir "$MD" --json "$MD/eval/restate_read.json" || { [[ $RC -eq 0 ]] && RC=1; }
echo "=== HEALTH (lines in this log; each must be 0) ==="
echo "exceeds: $(grep -a -c 'exceeds --decoder_max_length' "$R/expQ/qmem/eval_qr_${SLURM_JOB_ID}.out")"
echo "Error 802 system: $(grep -a -c 'Error 802: system' "$R/expQ/qmem/eval_qr_${SLURM_JOB_ID}.out")"
echo "=== EXIT CODE $RC ==="; exit $RC
