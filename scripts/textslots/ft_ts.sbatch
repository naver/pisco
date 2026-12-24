#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-12:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/ft_ts_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/textslots/ft_ts_%j.out
#
# Campaign textslots (campaign_textslots/CAMPAIGN.md), arms T and N: the reference finetune recipe (scripts/rebuild/
# ft.sbatch arm P = scripts/firstshot/ft_fs.sbatch with the start model expQ/rebuild/P/model: R's argv, 28,000 rows,
# bs 1 x accum 64, lr 2e-5, bf16, 1,003,520 px) where the 20,000 document rows carry, per page, its image THEN a
# transcription (8 documents a row). The row format forces three settings and nothing else changes:
#   collator_kwargs.topk_docs 4 -> 8, collator_kwargs.chunk_docs false -> true,
#   collator_kwargs.decoder_max_length 1024 -> the builder's dml.txt (largest row, nothing cut).
#   arm T: data/textslots_ft_imgtext_20k   (each page's own transcription)
#   arm N: data/textslots_ft_wrongtext_20k (another page's transcription: same format, wrong words)
# The 8,000 photo rows are those of the reference, unchanged. So ft_<ARM>_s<SEED> vs expQ/rebuild/ft_P_s<SEED> differ
# only in the document rows and those three settings.
#   expmon launch --exp textslots --stage T --time … scripts/textslots/ft_ts.sbatch T 42     (and 43; N likewise)
#   smoke: … ft_ts.sbatch T 42 20        config only (CPU, no data needed): … ft_ts.sbatch T 42 cfg
# Output expQ/textslots/ft_<ARM>_s<SEED>/. Config checked against R's at start (scripts/rebuild/config_check.py).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
ARM=${1:?arm T|N}; SEED=${2:?seed 42|43}; STEPS=${3:-}
case $ARM in
  T) DOCS=$R/data/textslots_ft_imgtext_20k ;;
  N) DOCS=$R/data/textslots_ft_wrongtext_20k ;;
  *) echo "arm must be T or N"; exit 2 ;;
esac
case $SEED in
  42) REC=$R/expQ/ft_mm_4b_184778/training_config.yaml; S=() ;;
  43) REC=$R/expQ/ft_mm_4b_184780/training_config.yaml; S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (R's two seeds)"; exit 2 ;;
esac
DATA=$DOCS:20000,$R/data/mm_ft_natural_8k_teacher:8000
START=$R/expQ/rebuild/P/model
ALLOW=model_name_or_path,data.training_dataset,collator_kwargs.topk_docs,collator_kwargs.chunk_docs,collator_kwargs.decoder_max_length,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,hf_training.seed
if [[ "$STEPS" == cfg ]]; then DML=${DML:-1536}; else
  [[ -f "$DOCS/dml.txt" ]] || { echo "missing $DOCS/dml.txt (scripts/textslots/build_ft_imgtext.py)"; exit 2; }
  DML=$(cat "$DOCS/dml.txt")
fi
[[ "$DML" =~ ^[0-9]+$ && $DML -le 2048 ]] || { echo "decoder_max_length '$DML' is not a number <= 2048"; exit 2; }
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}"   # R's argv
      ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null  # P saves float32: bf16 like ft_P
      collator_kwargs.topk_docs=8 ++collator_kwargs.chunk_docs=true collator_kwargs.decoder_max_length=$DML)
if [[ "$STEPS" == cfg ]]; then      # resolve the config only (the data need not exist yet)
  OUT=$R/expQ/textslots/ft_${ARM}_s${SEED}_cfg; mkdir -p "$OUT"
  FT_DATA=$DATA FT_OUT=$OUT bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${BASE[@]}" --cfg job > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | grep -v nvidia | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
for d in ${DATA//,/ }; do [[ -d "${d%%:*}" ]] || { echo "missing data ${d%%:*}"; exit 2; }; done
NAME=ft_${ARM}_s$SEED; X=()
if [[ -n "$STEPS" ]]; then NAME=${NAME}_smoke$STEPS; X=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps; fi
OUT=$R/expQ/textslots/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft data=textslots arm=$ARM seed=$SEED max_steps=${STEPS:-full} start=P rows=28000 bs=1 accum=64 lr=2e-5 px=1003520 topk=8 chunk_docs=true dml=$DML"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/textslots/ft_ts.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
cat "$DOCS/stats.json" | head -30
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
wait $PID; RC=$?
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$R/expQ/textslots/ft_ts_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
