#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/instr/read_instr_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/instr/read_instr_%j.out
# Campaign instr (campaign_instr/CAMPAIGN.md): the reads of ONE model on ONE set, every prefix in order, in ONE job
# (one node, one code: the prefixes of a model pair on the same md5s).
#   expmon launch --exp instr --stage <arm> -p gpu-be --exclude … --time … \
#       scripts/instr/read_instr.sbatch expQ/instr/<cell>/model <documents|photos|text|mixed> <none,query,I0,I1,I2>
# Prefixes:
#   none   eval_mm_4b.sh QD=0, unchanged (no compressor-side prefix)
#   query  eval_mm_4b.sh QD=1, unchanged (the row's question on the compressor side: OSCAR models, the known positive)
#   I*     scripts/instr/eval_instr.py --prefix I* (the fixed instruction), then scripts/judge_mm_docqa.py (rubric, Qwen3-8B)
#   rowq   G0 (a) only: the row's own question through eval_instr.py (must equal `query`)
# Regime fixed here (CAMPAIGN.md): MNT=512 PX=1003520; per set: documents/photos TOPK=4, text TOPK=4 CML=4096,
# mixed TOPK=8 CML=2048 (as campaign qcomp read it). Env LIMIT=N: first N rows (plumbing; files *_lim<N>.json);
# JUDGE=0 skips the judge. Outputs in $(dirname MODEL)/eval: MODEL must be a symlinked cell dir expQ/instr/<cell>/model.
# Requeue (gpu-be preempts): per-prefix done markers keyed on the job id, as eval_mm_4b.sh does.
# Exit code: the last failing prefix's, else 0; every prefix runs even if an earlier one failed.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
MODEL=${1:?model dir expQ/instr/<cell>/model}; SET=${2:?documents|photos|text|mixed}; PREFIXES=${3:?comma list of none,query,I0,I1,I2}
[[ -f "$MODEL/config.json" ]] || { echo "read_instr: missing model $MODEL"; exit 2; }
case "$MODEL" in */expQ/instr/*/model|expQ/instr/*/model) ;; *) echo "read_instr: MODEL must be expQ/instr/<cell>/model (outputs go to its eval/)"; exit 2;; esac
LIMIT=${LIMIT:-}
[[ -z "$LIMIT" || "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "read_instr: LIMIT must be a positive integer"; exit 2; }
for v in QD QC QCR CML TOPK RAW GOLD CHUNK XD MQ KEEPF KEEPM CFG STYLE NSAMP RATE MINPX DML RANK DENSE DROP KEEPK HS MERGE ADAPTER CSLICE JPROMPT JMODEL; do
  [[ -n "${!v:-}" ]] && { echo "read_instr: $v is fixed per set here; do not pass it"; exit 2; }
done
[[ -z "${MNT:-}" || "$MNT" == "512" ]] && [[ -z "${PX:-}" || "$PX" == "1003520" ]] \
  || { echo "read_instr: the regime is MNT=512 PX=1003520 (got MNT='${MNT:-}' PX='${PX:-}')"; exit 2; }
export MNT=512 PX=1003520
D=$R/eval_data
case "$SET" in
  documents) DATA=$D/mm_docqa_1500_1m;            TOPK=4; CML=;;
  photos)    DATA=$D/mm_naturalqa_1500;           TOPK=4; CML=;;
  text)      DATA=$D/text_mrqa_ood_1500;          TOPK=4; CML=4096;;
  mixed)     DATA=$D/slotcheck_docqa_imgtext_500; TOPK=8; CML=2048;;
  *) echo "read_instr: unknown set $SET"; exit 2;;
esac
EV=$(dirname "$MODEL")/eval; mkdir -p "$EV/.done"
echo "FACTORS kind=read_instr cell=$(basename "$(dirname "$MODEL")") model=$(readlink -f "$MODEL") set=$SET prefixes=$PREFIXES limit=${LIMIT:-all} mnt=$MNT px=$PX topk=$TOPK cml=${CML:-256}"
echo "node $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/instr/eval_instr.py scripts/instr/instr_collator.py scripts/instr/instructions.py \
  scripts/instr/read_instr.sbatch | cut -c1-8,33-
python3 -I scripts/instr/instructions.py
json_ok() { python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }
# eval_mm_4b.sh's file-name suffix for the same settings (TOPK, PX, CML, MNT, data set, LIMIT), so the I* files sit
# beside their none / query twins: mm_docqa_instr-<P>${SUF}.json vs mm_docqa_pisco${SUF}.json (+ _qd for query)
SUF=""; [[ "$TOPK" != "4" ]] && SUF="${SUF}_k${TOPK}"; SUF="${SUF}_px${PX}"; [[ -n "$CML" ]] && SUF="${SUF}_cml${CML}"
SUF2="_mnt${MNT}_$(basename "$DATA")"; LIMSUF=""; [[ -n "$LIMIT" ]] && LIMSUF="_lim${LIMIT}"
RC=0
IFS=',' read -r -a PS <<< "$PREFIXES"
for P in "${PS[@]}"; do
  echo "=== read_instr prefix $P ($(date +%H:%M:%S))"
  case "$P" in
    none|query)
      QDV=0; [[ "$P" == "query" ]] && QDV=1
      env QD=$QDV TOPK=$TOPK CML=$CML bash eval_mm_4b.sh "$MODEL" pisco "$LIMIT" "$DATA"; r=$?;;
    rowq|I[0-9]|I[0-9]x[0-9]*)
      OUTJ="$EV/mm_docqa_instr-${P}${SUF}${SUF2}${LIMSUF}.json"
      MARK=""; [[ -n "${SLURM_JOB_ID:-}" ]] && MARK="$EV/.done/$(basename "$OUTJ").$SLURM_JOB_ID"
      if [[ -n "$MARK" && -f "$MARK.gen" && -f "$OUTJ" ]] && json_ok "$OUTJ"; then
        echo "[read_instr] requeue: generation of $P already done by job $SLURM_JOB_ID, reusing $OUTJ"; r=0
      else
        rm -f "${MARK:-/nonexistent}.gen" "${MARK:-/nonexistent}.judge"
        pixi run python -u scripts/instr/eval_instr.py --checkpoint_path "$MODEL" --data_path "$DATA" --output_path "$OUTJ" \
          --prefix "$P" --topk_docs $TOPK --image_max_pixels $PX --max_new_tokens $MNT ${CML:+--compressor_max_length $CML} \
          ${LIMIT:+--limit $LIMIT}
        r=$?
        [[ $r -eq 0 && -n "$MARK" ]] && touch "$MARK.gen"
      fi
      if [[ $r -eq 0 && "${JUDGE:-1}" == "1" ]]; then
        if [[ -n "$MARK" && -f "$MARK.judge" ]]; then
          echo "[read_instr] requeue: judge of $P already done by job $SLURM_JOB_ID"
        elif pixi run python -u scripts/judge_mm_docqa.py "$OUTJ" --prompt rubric --judge_model Qwen/Qwen3-8B; then
          [[ -n "$MARK" ]] && touch "$MARK.judge"
        else
          echo "!! judge failed for $P (eval json kept, no judge field): exit 4"; r=4
        fi
      fi;;
    *) echo "read_instr: unknown prefix $P"; r=2;;
  esac
  echo "=== read_instr prefix $P rc=$r ($(date +%H:%M:%S))"
  [[ $r -ne 0 ]] && RC=$r
done
if [[ -n "${SLURM_JOB_ID:-}" && -f "$R/expQ/instr/read_instr_${SLURM_JOB_ID}.out" ]]; then
  echo "=== HEALTH (exceeds lines in this log; must be 0) ==="
  grep -a -c "exceeds --decoder_max_length" "$R/expQ/instr/read_instr_${SLURM_JOB_ID}.out"
fi
echo "=== EXIT CODE $RC ==="; exit $RC
