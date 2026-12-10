#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/ft_qc_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/ft_qc_%j.out
#
# Campaign qmem, arm Q (campaign_qmem/CAMPAIGN.md): the control's finetune, scripts/rebuild/ft.sbatch P <seed>, field
# for field (start expQ/rebuild/P/model, 28k rows, bs 1 x accum 64, lr 2e-5, bf16, 1,003,520 px), plus ONE change:
# +collator_kwargs.compress_query=true (the question as <MEM> slots of its own, compressed WITHOUT the documents; append
# form, job 171696). Copied from scripts/qcomp/ft_qd.sbatch (its query_dependent line replaced; qcomp may still edit it).
#   full:   expmon launch --exp qmem --stage Q  --time … scripts/qmem/ft_qc.sbatch <42|43> [rate=8]
#   smoke:  expmon launch --exp qmem --stage Q_smoke --time … scripts/qmem/ft_qc.sbatch 42 8 20    (gate 1)
#   arm Q2: … ft_qc.sbatch <seed> <R>   (R != 8 adds +collator_kwargs.query_compr_rate=R; rate 8 = the collator's
#           default compr_rate, so arm Q passes no rate key: a flag left at its default is not a factor; G0 checked
#           query_compr_rate=8 == default on every row, job 195934)
# Output expQ/qmem/ft_qc_s<SEED>[_r<R>]/ (smoke: …_smoke<N>/). Config checked at start against expQ/ft_mm_4b_184778
# with the law's allow-list (scripts/rebuild/config_check.py, run, never edited); any other difference kills the run.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
SEED=${1:?seed 42|43}; RATE=${2:-8}; STEPS=${3:-}
case $SEED in
  42) S=() ;;
  43) S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (the control's two seeds)"; exit 2 ;;
esac
[[ "$RATE" =~ ^[1-9][0-9]*$ ]] || { echo "rate must be a positive integer (got '$RATE')"; exit 2; }
[[ -z "$STEPS" || "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "steps must be a positive integer (got '$STEPS')"; exit 2; }
REC=$R/expQ/ft_mm_4b_184778/training_config.yaml
DATA=$R/data/mm_ft_docpages_20k_1m_teacher:20000,$R/data/mm_ft_natural_8k_teacher:8000
START=$R/expQ/rebuild/P/model
ALLOW=model_name_or_path,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,collator_kwargs.compress_query,collator_kwargs.query_compr_rate,hf_training.seed
Q=(+collator_kwargs.compress_query=true); NAME=ft_qc_s$SEED
[[ "$RATE" != "8" ]] && { Q+=(+collator_kwargs.query_compr_rate=$RATE); NAME=${NAME}_r$RATE; }
# ft.sbatch P <seed>'s argv (P's checkpoint saved torch_dtype=float32: its finetune trains in bf16), + the arm's change
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}"
      ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null
      "${Q[@]}")
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
for d in ${DATA//,/ }; do [[ -d "${d%%:*}" ]] || { echo "missing data ${d%%:*}"; exit 2; }; done
X=()
if [[ -n "$STEPS" ]]; then NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps; fi
OUT=$R/expQ/qmem/$NAME
LOG=$R/expQ/qmem/ft_qc_${SLURM_JOB_ID}.out
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft arm=Q compress_query=1 query_rate=$RATE seed=$SEED max_steps=${STEPS:-full} start=rebuild_P rows=28000 bs=1 accum=64 lr=2e-5 px=1003520"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/qmem/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py pisco/collator.py \
  scripts/qmem/ft_qc.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
echo "overrides: ${BASE[*]} ${X[*]}"
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${BASE[@]}" "${X[@]}" &
PID=$!
for _ in $(seq 1 180); do
  [[ "$OUT/training_config.yaml" -nt "$MARK" ]] && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "=== CONFIG CHECK vs $REC ==="
if ! pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; then
  echo "config check FAILED or no config written: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID
  echo "=== EXIT CODE 3 ==="; exit 3
fi
if ! grep -qE '^ *compress_query: true' "$OUT/training_config.yaml"; then
  echo "resolved config has no collator_kwargs.compress_query: true: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID
  echo "=== EXIT CODE 3 ==="; exit 3
fi
wait $PID; RC=$?
echo "=== COLLATOR KWARGS (resolved) ==="
grep -aE '^ *(compress_query|query_compr_rate|query_dependent):' "$OUT/training_config.yaml"
echo "=== NaN lines ==="
tr '\r' '\n' < "$LOG" | grep -aciE "'loss': '?nan|grad_norm': '?nan"
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$LOG" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
