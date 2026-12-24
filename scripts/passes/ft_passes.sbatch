#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/passes/ft_passes_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/passes/ft_passes_%j.out
#
# Campaign passes: finetune of a longer stage 2 (scripts/passes/pt_passes.sbatch). The control finetune recipe, exactly
# as scripts/firstshot/ft_fs.sbatch, with ONE change: the start model expQ/passes/<ARM>/model. So
# expQ/passes/ft_<ARM>_s<SEED> vs expQ/firstshot/ft_D_s<SEED> differ only by the number of stage-2 passes.
#   expmon launch --exp passes --stage A-ft --parent <A jid> --time … scripts/passes/ft_passes.sbatch A 42   (and 43)
#   smoke: … ft_passes.sbatch A <SEED> 20        config only (CPU): … ft_passes.sbatch A <SEED> cfg
# Output expQ/passes/ft_<ARM>_s<SEED>/. Config checked against the reference finetune's at start (config_check.py).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
ARM=${1:?arm A|B}; SEED=${2:?seed 42|43}; STEPS=${3:-}
[[ "$ARM" == A || "$ARM" == B ]] || { echo "arm must be A or B"; exit 2; }
case $SEED in
  42) REC=$R/expQ/ft_mm_4b_184778/training_config.yaml; S=() ;;
  43) REC=$R/expQ/ft_mm_4b_184780/training_config.yaml; S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (the reference's two seeds)"; exit 2 ;;
esac
DATA=$R/data/mm_ft_docpages_20k_1m_teacher:20000,$R/data/mm_ft_natural_8k_teacher:8000
START=$R/expQ/passes/$ARM/model; ALLOW=model_name_or_path
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}")   # the reference's argv
# the stage 2 saves torch_dtype=float32: its finetune trains in bf16 like the control's (ft_fs.sbatch)
BASE+=(++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null)
ALLOW+=,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (the start model need not exist yet)
  OUT=$R/expQ/passes/ft_${ARM}_s${SEED}_cfg; mkdir -p "$OUT"
  FT_DATA=$DATA FT_OUT=$OUT bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${BASE[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | grep -v nvidia | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
for d in ${DATA//,/ }; do [[ -d "${d%%:*}" ]] || { echo "missing data ${d%%:*}"; exit 2; }; done
NAME=ft_${ARM}_s$SEED; X=()
if [[ -n "$STEPS" ]]; then
  [[ "$STEPS" =~ ^[0-9]+$ ]] || { echo "last argument must be cfg or a number of steps"; exit 2; }
  NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps
fi
OUT=$R/expQ/passes/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft data=firstshot arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=passes_$ARM rows=28000 bs=1 accum=64 lr=2e-5 px=1003520"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/passes/ft_passes.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${BASE[@]}" "${X[@]}" &
PID=$!
for _ in $(seq 1 180); do
  [[ "$OUT/training_config.yaml" -nt "$MARK" ]] && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "=== CONFIG CHECK vs $REC (allowed: $ALLOW) ==="
if ! pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; then
  echo "config check FAILED or no config written: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID
  echo "=== EXIT CODE 3 ==="; exit 3
fi
wait $PID; RC=$?
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$R/expQ/passes/ft_passes_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
