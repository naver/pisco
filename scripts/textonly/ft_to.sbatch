#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=14:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textonly/ft_to_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textonly/ft_to_%j.out
#
# Campaign textonly (campaign_textonly/CAMPAIGN.md): ONE text question finetune, the July recipe of job 144096
# (qwen35_4b_ft.sh: pisco/train.py --config-name=finetune, maxoul/pisco_finetuning_data, bs 4 x accum 32, lr 1e-4,
# chunks of 256 tokens, decoder 512, bf16, gradient checkpointing, adamw_torch, 1 epoch), with ONE change per arm:
#   F     no start model: a NEW model built from the config (today's architecture: 8 tokens per slot, spread
#         layout, position stride 8, connector MLP 4096, LoRA r 64 on both sides), 100,000 rows
#   S1    start = today's text pretraining   expQ/archq3/pt_text_5M_spread/model, 100,000 rows
#   S2    start = the page-pretrained model  expQ/firstshot/D/model,             100,000 rows
#   Z28   S2 with 28,000 rows
#   L     S2 with lr 2e-5
#   Z500  the whole set (data.samples=500000; the set holds 453,023 rows), save_steps 500; start S2's, or
#         START_ARM=F|S1 in the environment (the owner checkpoint's choice)
#   expmon launch --exp textonly --stage <arm> --time … scripts/textonly/ft_to.sbatch <F|S1|S2|Z28|L|Z500> <42|43>
#   smoke: … ft_to.sbatch <arm> <seed> 20        config only (CPU): … ft_to.sbatch <arm> <seed> cfg
# Output expQ/textonly/ft_<arm>_s<seed>/ (model/, training_config.yaml). The resolved config is checked against the
# July run's at start (scripts/rebuild/config_check.py); a run with an unlisted difference is killed.
# A requeued job resumes from its last checkpoint-N in the same folder (pisco/train.py:247).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=${1:?arm F|S1|S2|Z28|L|Z500}; SEED=${2:?seed 42|43}; STEPS=${3:-}
REC=$R/expQ/ft_100K_4b_5M_144096/training_config.yaml
S1M=$R/expQ/archq3/pt_text_5M_spread/model; S2M=$R/expQ/firstshot/D/model
ROWS=100000; LR=1e-4; SAVE=1000; FROM=S2
case $ARM in
  F)    FROM=F ;;
  S1)   FROM=S1 ;;
  S2)   ;;
  Z28)  ROWS=28000 ;;
  L)    LR=2e-5 ;;
  Z500) ROWS=500000; SAVE=500; FROM=${START_ARM:-S2} ;;
  *) echo "arm must be F, S1, S2, Z28, L or Z500"; exit 2 ;;
esac
case $SEED in 42) S=() ;; 43) S=(+hf_training.seed=43) ;; *) echo "seed must be 42 or 43"; exit 2 ;; esac
ALLOW=model_name_or_path,data.samples,hf_training.learning_rate,hf_training.seed
[[ $ARM == Z500 ]] && ALLOW+=,hf_training.save_steps
case $FROM in
  F)  START=; M=(++model_name_or_path=null
        +model.init_args._target_=pisco.model.PISCO +model.init_args.config._target_=pisco.model.PISCOConfig
        +model.init_args.config.decoder_model_name=Qwen/Qwen3.5-4B +model.init_args.config.compressor_model_name=Qwen/Qwen3.5-4B
        +model.init_args.config.compr_rate=8 +model.init_args.config.compressor_mlp_hidden_dim=4096
        +model.init_args.config.lora_decoder=true +model.init_args.config.lora_r_decoder=64
        +model.init_args.config.lora_compressor=true +model.init_args.config.lora_r_compressor=64
        +model.init_args.config.compressor_mem_layout=spread +model.init_args.config.mem_position_stride=8)
      ALLOW+=,model.init_args ;;       # the block of expQ/archq3/pt_text_5M_spread/training_config.yaml, value for value
  S1) START=$S1M; M=(++model_name_or_path="$START") ;;
  S2) START=$S2M  # the page pretraining saves fp32 trainable weights: its finetune trains in bf16, as every finetune from it
      M=(++model_name_or_path="$START" ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null)
      ALLOW+=,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype ;;
  *) echo "START_ARM must be F, S1 or S2"; exit 2 ;;
esac
NAME=ft_${ARM}_s$SEED; [[ $ARM == Z500 && $FROM != S2 ]] && NAME=ft_${ARM}from${FROM}_s$SEED
X=()
if [[ -n "$STEPS" && "$STEPS" != cfg ]]; then
  [[ "$STEPS" =~ ^[0-9]+$ ]] || { echo "last argument must be cfg or a number of steps"; exit 2; }
  NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps
fi
[[ "$STEPS" == cfg ]] && NAME=${NAME}_cfg
OUT=$R/expQ/textonly/$NAME
# the July launcher's argv (qwen35_4b_ft.sh), value for value, with this arm's start, rows and learning rate
ARGV=(--config-name=finetune "${M[@]}" hydra.run.dir="$OUT" data.samples=$ROWS
      collator_kwargs.compressor_max_length=256 collator_kwargs.decoder_max_length=512
      hf_training.per_device_train_batch_size=4 hf_training.gradient_accumulation_steps=32
      hf_training.gradient_checkpointing=true hf_training.learning_rate=$LR
      hf_training.save_steps=$SAVE hf_training.save_total_limit=2 hf_training.eval_steps=400
      +hf_training.optim=adamw_torch "${S[@]}" "${X[@]}")
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (CPU; the start model need not exist)
  mkdir -p "$OUT"
  pixi run python pisco/train.py "${ARGV[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -z "$START" || -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft_text arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=$FROM rows=$ROWS lr=$LR bs=4 accum=32 cml=256 dml=512"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
nvidia-smi -L
md5sum pisco/train.py pisco/model.py pisco/collator.py pisco/collator_utils.py pisco/configs/finetune.yaml \
  scripts/textonly/ft_to.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
setsid pixi run python pisco/train.py "${ARGV[@]}" &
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
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$R/expQ/textonly/ft_to_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
# a run shorter than logging_steps (50) prints no step loss: its mean train_loss is in the closing summary line
LAST=$(tr '\r' '\n' < "$R/expQ/textonly/ft_to_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.na]+" | tail -1 | grep -oE "[0-9.na]+$")
MEAN=$(tr '\r' '\n' < "$R/expQ/textonly/ft_to_${SLURM_JOB_ID}.out" | grep -aoE "'train_loss': '?[0-9.na]+" | tail -1 | grep -oE "[0-9.na]+$")
[[ $RC -eq 0 && -f "$OUT/model/config.json" ]] && echo "RESULT arm=$ARM seed=$SEED rows=$ROWS last_loss=${LAST:-none} train_loss=${MEAN:-none} model=saved"
echo "=== EXIT CODE $RC ==="; exit $RC
