#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/instr/g0_instr_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/instr/g0_instr_%j.out
# Campaign instr, feasibility gate G0 (campaign_instr/CAMPAIGN.md "Decision gates"), ONE job, the first N rows of
# documents (eval_data/mm_docqa_1500_1m), model expQ/instr/qd_s42/model (-> expQ/qcomp/ft_qd_s42/model):
#   1. eval_mm_4b.sh QD=1, unchanged                      (through read_instr.sbatch prefix `query`)
#   2. eval_instr.py with the row's own question           (read_instr.sbatch prefix `rowq`)      -> (a) == 1
#   3. eval_instr.py --count_only none, I1, I1x20         -> (b) prompt equal outside <MEM> runs, (c) slot growth
#   4. scripts/instr/g0_check.py                          -> RESULT line, g0_lim<N>.json; (d) vs the recorded file
#   expmon launch --exp instr --stage G0 … scripts/instr/g0_instr.sbatch expQ/instr/qd_s42/model 100
# Env JUDGE (default 0): 1 also judges the two generated files (the smoke exercises the judge on an eval_instr file).
# Exit: g0_check.py's (0 PASS, 3 (a)/(b) FAIL = the campaign stops, 5 (c) FAIL = a bug), or the first failing step's.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
MODEL=${1:?model dir expQ/instr/<cell>/model}; N=${2:-100}
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "g0_instr: N must be a positive integer"; exit 2; }
DATA=$R/eval_data/mm_docqa_1500_1m
EV=$(dirname "$MODEL")/eval
RECORDED=$R/expQ/qcomp/ft_qd_s42/eval/mm_docqa_pisco_px1003520_qd_mnt512_mm_docqa_1500_1m.json   # job 195793, pre-merge
echo "FACTORS kind=g0_instr cell=$(basename "$(dirname "$MODEL")") model=$(readlink -f "$MODEL") rows=$N judge=${JUDGE:-0} mnt=512 px=1003520 topk=4"
echo "node $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD
nvidia-smi -L
export LIMIT=$N JUDGE=${JUDGE:-0}
bash scripts/instr/read_instr.sbatch "$MODEL" documents query,rowq; r=$?
[[ $r -ne 0 ]] && { echo "g0_instr: step 1-2 failed rc=$r"; echo "=== EXIT CODE $r ==="; exit $r; }
unset LIMIT JUDGE
CNT="$EV/mm_docqa_instrcount-{prefix}_px1003520_mnt512_mm_docqa_1500_1m_lim${N}.json"
pixi run python -u scripts/instr/eval_instr.py --checkpoint_path "$MODEL" --data_path "$DATA" --output_path "$CNT" \
  --prefix none,I1,I1x20 --count_only --topk_docs 4 --image_max_pixels 1003520 --max_new_tokens 512 --limit "$N"; r=$?
[[ $r -ne 0 ]] && { echo "g0_instr: step 3 failed rc=$r"; echo "=== EXIT CODE $r ==="; exit $r; }
c() { echo "${CNT/\{prefix\}/$1}"; }
python3 -I scripts/instr/g0_check.py \
  --qd "$EV/mm_docqa_pisco_px1003520_qd_mnt512_mm_docqa_1500_1m_lim${N}.json" \
  --rowq "$EV/mm_docqa_instr-rowq_px1003520_mnt512_mm_docqa_1500_1m_lim${N}.json" \
  --none "$(c none)" --instr "$(c I1)" --x20 "$(c I1x20)" --recorded "$RECORDED" --out "$EV/g0_lim${N}.json"
r=$?
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "=== HEALTH (exceeds lines in this log; must be 0) ==="
  grep -a -c "exceeds --decoder_max_length" "$R/expQ/instr/g0_instr_${SLURM_JOB_ID}.out"
fi
echo "=== EXIT CODE $r ==="; exit $r
