#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/ft_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/ft_%j.out
# Campaign longread, arm T (campaign_longread/CAMPAIGN.md): the control's finetune (scripts/rebuild/ft.sbatch P = ft_P_s4{2,3},
# same argv) on the long-row set, with the collator limits it needs; config-checked against the control's own config.
#   ft_long.sbatch <42|43> [STEPS = smoke | cfg = resolve + check only, CPU -p gpu-be --gres=gpu:0] [TAG=docpages_v1]
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R
SEED=${1:?seed 42|43}; STEPS=${2:-}; TAG=${3:-docpages_v1}; S=(); [[ $SEED == 43 ]] && S=(+hf_training.seed=43)
[[ $SEED == 42 || $SEED == 43 ]] || { echo "seed must be 42 or 43"; exit 2; }
REC=$R/expQ/rebuild/ft_P_s$SEED/training_config.yaml; START=$R/expQ/rebuild/P/model; NAME=T_${TAG}_s$SEED
DATA=$R/data/longread_$TAG:20000,$R/data/mm_ft_natural_8k_teacher:8000
ALLOW=data.training_dataset,collator_kwargs.topk_docs,collator_kwargs.decoder_max_length
A=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}" ++model_config_overrides.torch_dtype=bfloat16
  ++model_config_overrides.frozen_base_dtype=null ++collator_kwargs.topk_docs=40 ++collator_kwargs.decoder_max_length=6144)
if [[ $STEPS == cfg ]]; then NAME=${NAME}_cfg; A+=(--cfg job)
elif [[ -n $STEPS ]]; then NAME=${NAME}_smoke$STEPS; A+=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps; fi
OUT=$R/expQ/longread/$NAME; MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}
if [[ -f $OUT/model/config.json ]]; then echo "$OUT/model exists: nothing to redo"; [[ ${SLURM_RESTART_COUNT:-0} -gt 0 ]]; exit $(( $? ? 3 : 0 )); fi
mkdir -p $OUT; touch $MARK
echo "FACTORS kind=ft_long arm=T seed=$SEED max_steps=${STEPS:-full} data=longread_$TAG topk=40 dml=6144 rows=28000 bs=1 accum=64 lr=2e-5 px=1003520"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; md5sum ft_mm_4b.sh pisco/train.py pisco/model.py \
  pisco/mm_collator.py pisco/mm_utils.py scripts/longread/ft_long.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${A[@]}" > >(tee $OUT/stdout.txt) 2>&1 &
PID=$!
for _ in $(seq 1 180); do [[ $OUT/training_config.yaml -nt $MARK ]] && break; kill -0 $PID 2>/dev/null || break; sleep 5; done
[[ $STEPS == cfg ]] && { wait $PID; sleep 3; awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' $OUT/stdout.txt > $OUT/training_config.yaml; }
echo "=== CONFIG CHECK vs $REC ==="
if ! pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; then
  echo "config check FAILED or no config written: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID; echo "=== EXIT CODE 3 ==="; exit 3; fi
wait $PID; RC=$?; echo "=== LOSS (last 20) ==="; grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" <(tr '\r' '\n' < $OUT/stdout.txt) | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
