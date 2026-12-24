#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/ft_ta_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textarm/ft_ta_%j.out
#
# Campaign textarm (campaign_textarm/CAMPAIGN.md): the text-arm finetune (scripts/firstshot/ft_T.sbatch full: start
# expQ/firstshot/D/model, 20,000 page rows + 8,000 photo rows + 4,000 text rows, text chunk limit 1,024, lr 2e-5,
# bs 1 x accum 64, bf16, 1,003,520 px, 1 epoch) with ONE change per arm:
#   R   the text chunk limit back at 256 (collator_kwargs.compressor_max_length), same 32,000 rows
#   W   text rows 4,000 -> 12,000 (data/textarm_text_ft_12k_teacher)                      -> 40,000 rows
#   B   + 4,000 question rows on tables / web pages / screens / diagrams
#       (data/textarm_pagetype_ft_4k_teacher, scripts/textarm/build_pagetype_ft.py)        -> 36,000 rows
#   SW  same-size twin of W: page rows 20,000 -> 12,000, so 32,000 rows again
#   SB  same-size twin of B: page rows 20,000 -> 16,000, so 32,000 rows again
#   DML=<n> in the environment raises collator_kwargs.decoder_max_length (only if the prompt-length check asks)
#   expmon launch --exp textarm --stage <arm> --time … scripts/textarm/ft_ta.sbatch <R|W|B|SW|SB> <SEED>
#   smoke: … ft_ta.sbatch <arm> <SEED> 20        config only (CPU): … ft_ta.sbatch <arm> <SEED> cfg
# Output expQ/textarm/ft_<arm>_s<SEED>/. Config checked against the reference finetune's at start (config_check.py);
# the allow-list is arm T's, exactly.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
ARM=${1:?arm R|W|B|SW|SB}; SEED=${2:?seed 42|43}; STEPS=${3:-}
case $SEED in
  42) REC=$R/expQ/ft_mm_4b_184778/training_config.yaml; S=() ;;
  43) REC=$R/expQ/ft_mm_4b_184780/training_config.yaml; S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (the reference's two seeds)"; exit 2 ;;
esac
PAGES=$R/data/mm_ft_docpages_20k_1m_teacher; PHOTOS=$R/data/mm_ft_natural_8k_teacher:8000
T4=$R/data/firstshot_text_ft_4k_teacher:4000; T12=$R/data/textarm_text_ft_12k_teacher:12000
PT=$R/data/textarm_pagetype_ft_4k_teacher:4000
CML=1024
case $ARM in
  R)  DATA=$PAGES:20000,$PHOTOS,$T4;      ROWS=32000; CML=256 ;;
  W)  DATA=$PAGES:20000,$PHOTOS,$T12;     ROWS=40000 ;;
  B)  DATA=$PAGES:20000,$PHOTOS,$T4,$PT;  ROWS=36000 ;;
  SW) DATA=$PAGES:12000,$PHOTOS,$T12;     ROWS=32000 ;;
  SB) DATA=$PAGES:16000,$PHOTOS,$T4,$PT;  ROWS=32000 ;;
  *) echo "arm must be R, W, B, SW or SB"; exit 2 ;;
esac
START=$R/expQ/firstshot/D/model
ALLOW=model_name_or_path,data.training_dataset,data.samples,collator_kwargs.compressor_max_length
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}")   # the reference's argv
BASE+=(collator_kwargs.compressor_max_length=$CML)
if [[ -n "${DML:-}" ]]; then BASE+=(collator_kwargs.decoder_max_length=$DML); ALLOW+=,collator_kwargs.decoder_max_length; fi
# the stage 2 saves torch_dtype=float32: its finetune trains in bf16 like the control's (ft_fs.sbatch, ft_T.sbatch)
BASE+=(++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null)
ALLOW+=,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (the start model and data need not exist yet)
  OUT=$R/expQ/textarm/ft_${ARM}_s${SEED}_cfg; mkdir -p "$OUT"
  FT_DATA=$DATA FT_OUT=$OUT bash $R/ft_mm_4b.sh "$START" $ROWS 1 64 "${BASE[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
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
OUT=$R/expQ/textarm/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft data=textarm arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=firstshot_D rows=$ROWS cml=$CML dml=${DML:-1024} bs=1 accum=64 lr=2e-5 px=1003520"
echo "data $DATA"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/textarm/ft_ta.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" $ROWS 1 64 "${BASE[@]}" "${X[@]}" &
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
tr '\r' '\n' < "$R/expQ/textarm/ft_ta_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
