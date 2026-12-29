#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=14:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/ft_bidi_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/ft_bidi_%j.out
#
# Campaign bidi (campaign_bidi/CAMPAIGN.md): ONE text question finetune = the text-only reference recipe, arm S2 of
# scripts/textonly/ft_to.sbatch value for value (start expQ/firstshot/D/model, 100,000 rows of
# maxoul/pisco_finetuning_data, bs 4 x accum 32, lr 1e-4, chunks of 256 tokens, decoder 512, bf16, gradient
# checkpointing, adamw_torch, 1 epoch), trained through scripts/bidi/train_bidi.py (BidiPISCO), with per arm:
#   K   the causal twin: attn_implementation=sdpa written out (unset already resolves to sdpa in transformers 5.5,
#       modeling_utils.get_correct_attn_implementation), slot flag OFF = today's model
#   B   K + bidi_slots=true: the <MEM> slots of a chunk see each other in both directions in the compressor's
#       full-attention layers; the text stays causal
#   expmon launch --exp bidi --stage <arm> scripts/bidi/ft_bidi.sbatch <K|B> <42|43>
#   smoke: … ft_bidi.sbatch <arm> <seed> 20        config only (CPU): … ft_bidi.sbatch <arm> <seed> cfg
# Output expQ/bidi/ft_<arm>_s<seed>/ (model/, training_config.yaml). The resolved config is checked against the
# July run's at start (scripts/rebuild/config_check.py); a run with an unlisted difference is killed.
# A requeued job resumes from its last checkpoint-N in the same folder (pisco/train.py:247).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=${1:?arm K|B}; SEED=${2:?seed 42|43}; STEPS=${3:-}
REC=$R/expQ/ft_100K_4b_5M_144096/training_config.yaml
START=$R/expQ/firstshot/D/model
ROWS=100000; LR=1e-4; SAVE=1000
ALLOW=model_name_or_path,hf_training.seed,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,model_config_overrides.attn_implementation
# the page pretraining saves fp32 trainable weights: its finetune trains in bf16, as every finetune from it
M=(++model_name_or_path="$START" ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null
   ++model_config_overrides.attn_implementation=sdpa)
case $ARM in
  K) ;;
  B) M+=(++model_config_overrides.bidi_slots=true); ALLOW+=,model_config_overrides.bidi_slots ;;
  *) echo "arm must be K or B"; exit 2 ;;
esac
case $SEED in 42) S=() ;; 43) S=(+hf_training.seed=43) ;; *) echo "seed must be 42 or 43"; exit 2 ;; esac
NAME=ft_${ARM}_s$SEED
X=()
if [[ -n "$STEPS" && "$STEPS" != cfg ]]; then
  [[ "$STEPS" =~ ^[0-9]+$ ]] || { echo "last argument must be cfg or a number of steps"; exit 2; }
  NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps
fi
[[ "$STEPS" == cfg ]] && NAME=${NAME}_cfg
OUT=$R/expQ/bidi/$NAME
# the argv of scripts/textonly/ft_to.sbatch S2, value for value (--config-path: Hydra cannot find pisco/configs by
# itself when pisco/train.py is imported and not run as the main script)
ARGV=(--config-path=$R/pisco/configs --config-name=finetune "${M[@]}" hydra.run.dir="$OUT" data.samples=$ROWS
      collator_kwargs.compressor_max_length=256 collator_kwargs.decoder_max_length=512
      hf_training.per_device_train_batch_size=4 hf_training.gradient_accumulation_steps=32
      hf_training.gradient_checkpointing=true hf_training.learning_rate=$LR
      hf_training.save_steps=$SAVE hf_training.save_total_limit=2 hf_training.eval_steps=400
      +hf_training.optim=adamw_torch "${S[@]}" "${X[@]}")
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (CPU; the start model need not exist)
  mkdir -p "$OUT"
  pixi run python scripts/bidi/train_bidi.py "${ARGV[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft_text_bidi arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=S2 rows=$ROWS lr=$LR bs=4 accum=32 cml=256 dml=512"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ scripts/bidi/ | head
nvidia-smi -L
md5sum pisco/train.py pisco/model.py pisco/collator.py pisco/collator_utils.py pisco/configs/finetune.yaml \
  scripts/bidi/ft_bidi.sbatch scripts/bidi/train_bidi.py scripts/bidi/bidi_pisco.py scripts/rebuild/config_check.py | cut -c1-8,33-
LOG=$R/expQ/bidi/ft_bidi_${SLURM_JOB_ID}.out
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
setsid pixi run python scripts/bidi/train_bidi.py "${ARGV[@]}" &
PID=$!
for _ in $(seq 1 240); do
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
echo "=== [bidi] lines of the model build ==="; grep -a '^\[bidi\]' "$LOG" | sort | uniq -c
# the saved model must carry the arm's flag: K off, B on
if [[ $RC -eq 0 && -f "$OUT/model/config.json" ]]; then
  FLAG=$(python3 -c "import json,sys; print(str(bool(json.load(open(sys.argv[1])).get('bidi_slots'))).lower())" "$OUT/model/config.json")
  WANT=false; [[ $ARM == B ]] && WANT=true
  [[ "$FLAG" == "$WANT" ]] || { echo "saved config has bidi_slots=$FLAG, arm $ARM wants $WANT"; RC=5; }
fi
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$LOG" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
# a run shorter than logging_steps (50) prints no step loss: its mean train_loss is in the closing summary line
LAST=$(tr '\r' '\n' < "$LOG" | grep -aoE "\{'loss': '?[0-9.na]+" | tail -1 | grep -oE "[0-9.na]+$")
MEAN=$(tr '\r' '\n' < "$LOG" | grep -aoE "'train_loss': '?[0-9.na]+" | tail -1 | grep -oE "[0-9.na]+$")
[[ $RC -eq 0 && -f "$OUT/model/config.json" ]] && echo "RESULT arm=$ARM seed=$SEED rows=$ROWS last_loss=${LAST:-none} train_loss=${MEAN:-none} bidi_slots=$FLAG model=saved"
echo "=== EXIT CODE $RC ==="; exit $RC
