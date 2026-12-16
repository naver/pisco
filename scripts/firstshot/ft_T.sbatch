#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/ft_T_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/ft_T_%j.out
#
# Campaign firstshot, arm T (campaign_firstshot/CAMPAIGN.md, gate 3; hand-off aedef7): arm A's finetune recipe
# (scripts/firstshot/ft_fs.sbatch: lr 2e-5, bs 1 x accum 64, bf16, 1,003,520 px) with these changes only:
#   data   = arm A's two sets + data/firstshot_text_ft_4k_teacher:4000  -> 32,000 rows = 500 steps, 1 epoch
#   collator_kwargs.compressor_max_length = 1024 (256 cuts the 1,126-token passages), both T arms alike
#   full   : start = expQ/firstshot/D/model (the new stage 2), everything trains as in arm A
#   frozen : start = expQ/firstshot/init_T_s<SEED> (scripts/firstshot/build_init_fs.sbatch) and
#            +model_config_overrides.freeze_compressor=true (only the decoder adapter trains)
#   DML=<n> in the environment raises collator_kwargs.decoder_max_length (only if the prompt-length check asks)
#   expmon launch --exp firstshot --stage T --time … scripts/firstshot/ft_T.sbatch <full|frozen> <SEED>
#   smoke: … ft_T.sbatch <full|frozen> <SEED> 20      config only (CPU): … ft_T.sbatch <full|frozen> <SEED> cfg
# Output expQ/firstshot/ft_T<full|frozen>_s<SEED>/. Config checked against R's at start (config_check.py).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
KIND=${1:?full|frozen}; SEED=${2:?seed 42|43}; STEPS=${3:-}; ARM=T$KIND
case $SEED in
  42) REC=$R/expQ/ft_mm_4b_184778/training_config.yaml; S=() ;;
  43) REC=$R/expQ/ft_mm_4b_184780/training_config.yaml; S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (R's two seeds)"; exit 2 ;;
esac
DATA=$R/data/mm_ft_docpages_20k_1m_teacher:20000,$R/data/mm_ft_natural_8k_teacher:8000,$R/data/firstshot_text_ft_4k_teacher:4000
ROWS=32000
ALLOW=model_name_or_path,data.training_dataset,data.samples,collator_kwargs.compressor_max_length
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}")   # R's argv
BASE+=(collator_kwargs.compressor_max_length=1024)
case $KIND in
  full)   START=$R/expQ/firstshot/D/model ;;
  frozen) START=$R/expQ/firstshot/init_T_s$SEED
          BASE+=(+model_config_overrides.freeze_compressor=true); ALLOW+=,model_config_overrides.freeze_compressor ;;
  *) echo "first argument must be full or frozen"; exit 2 ;;
esac
if [[ -n "${DML:-}" ]]; then BASE+=(collator_kwargs.decoder_max_length=$DML); ALLOW+=,collator_kwargs.decoder_max_length; fi
if true; then   # D (like P) saves torch_dtype=float32: its finetune trains in bf16 like R's and P's
  BASE+=(++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null)
  ALLOW+=,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype
fi
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (the start model and data need not exist yet)
  OUT=$R/expQ/firstshot/ft_${ARM}_s${SEED}_cfg; mkdir -p "$OUT"
  FT_DATA=$DATA FT_OUT=$OUT bash $R/ft_mm_4b.sh "$START" $ROWS 1 64 "${BASE[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | grep -v nvidia | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
for d in ${DATA//,/ }; do [[ -d "${d%%:*}" ]] || { echo "missing data ${d%%:*}"; exit 2; }; done
NAME=ft_${ARM}_s$SEED; X=()
if [[ -n "$STEPS" ]]; then NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps; fi
OUT=$R/expQ/firstshot/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft data=firstshot arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=$(basename $(dirname $START)) rows=$ROWS cml=1024 dml=${DML:-1024} bs=1 accum=64 lr=2e-5 px=1003520"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/firstshot/ft_T.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
# R's argv (jobs 184778 / 184780, expmon runs) with this arm's start or data.
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" $ROWS 1 64 "${BASE[@]}" "${X[@]}" &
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
wait $PID; RC=$?
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$R/expQ/firstshot/ft_T_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
