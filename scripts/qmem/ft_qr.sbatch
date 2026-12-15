#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/ft_qr_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/ft_qr_%j.out
#
# Campaign qmem, arm QR = restate-then-answer (campaign_qmem/CAMPAIGN.md gate 4; owner REQUEST 2026-12-15 19:59).
# Arm Q2's finetune (scripts/qmem/ft_qc.sbatch <seed> 2: the control's recipe + the question as <MEM> slots at question
# rate 2) with ONE change: the training rows are data/qmem_restate_{docpages,natural} (scripts/qmem/restate_build.py),
# the same rows in the same order whose target is "Question: <q>\nAnswer: <label>" instead of "<label>".
#   expmon launch --exp qmem --stage QR --parent <build jid> --dependency afterok:<build jid> -p gpu --mem 48G \
#     --time … scripts/qmem/ft_qr.sbatch <42|43>
# Output expQ/qmem/ft_qr_s<SEED>/. Checks, each kills the run: config vs expQ/ft_mm_4b_184778 with the law's allow-list
# + data.training_dataset (scripts/rebuild/config_check.py, run, never edited); the resolved config carries
# compress_query: true, query_compr_rate: 2 and exactly the two restate sets; the first collated sample's labels read
# "Question: … Answer: …". Step-100 preview: checkpoint-100's model files are copied to expQ/qmem/ft_qr_s<SEED>_step100/
# when they appear (save_total_limit 2 deletes checkpoint-100 at step 300; known_issues).
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
SEED=${1:?seed 42|43}; RATE=2
case $SEED in
  42) S=() ;;
  43) S=(+hf_training.seed=43) ;;
  *) echo "seed must be 42 or 43 (the control's two seeds)"; exit 2 ;;
esac
REC=$R/expQ/ft_mm_4b_184778/training_config.yaml
DATA=$R/data/qmem_restate_docpages:20000,$R/data/qmem_restate_natural:8000
START=$R/expQ/rebuild/P/model
ALLOW=model_name_or_path,model_config_overrides.torch_dtype,model_config_overrides.frozen_base_dtype,collator_kwargs.compress_query,collator_kwargs.query_compr_rate,hf_training.seed,data.training_dataset
Q=(+collator_kwargs.compress_query=true +collator_kwargs.query_compr_rate=$RATE); NAME=ft_qr_s$SEED
# ft_qc.sbatch <seed> 2's argv, field for field; the data change goes through FT_DATA as in ft.sbatch arm L
BASE=(hf_training.learning_rate=2e-5 +model_config_overrides.image_max_pixels=1003520 "${S[@]}"
      ++model_config_overrides.torch_dtype=bfloat16 ++model_config_overrides.frozen_base_dtype=null
      "${Q[@]}")
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
for d in ${DATA//,/ }; do [[ -f "${d%%:*}/dataset_dict.json" ]] || { echo "missing data ${d%%:*}"; exit 2; }; done
OUT=$R/expQ/qmem/$NAME
SNAPD=$R/expQ/qmem/${NAME}_step100; SNAP=$SNAPD/checkpoint-100
LOG=$R/expQ/qmem/ft_qr_${SLURM_JOB_ID}.out
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=ft arm=QR restate=1 compress_query=1 query_rate=$RATE seed=$SEED max_steps=full start=rebuild_P rows=28000 bs=1 accum=64 lr=2e-5 px=1003520 ft_data=qmem_restate"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/qmem/ | head
md5sum ft_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py pisco/collator.py \
  scripts/qmem/ft_qr.sbatch scripts/qmem/restate_build.py scripts/rebuild/config_check.py | cut -c1-8,33-
echo "overrides: ${BASE[*]}  data: $DATA"
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
FT_DATA=$DATA FT_OUT=$OUT setsid bash $R/ft_mm_4b.sh "$START" 28000 1 64 "${BASE[@]}" &
PID=$!
die() { echo "$1: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID; echo "=== EXIT CODE 3 ==="; exit 3; }
for _ in $(seq 1 180); do
  [[ "$OUT/training_config.yaml" -nt "$MARK" ]] && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "=== CONFIG CHECK vs $REC ==="
pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW" || die "config check FAILED or no config written"
grep -qE '^ *compress_query: true' "$OUT/training_config.yaml" || die "resolved config has no collator_kwargs.compress_query: true"
grep -qE "^ *query_compr_rate: $RATE\$" "$OUT/training_config.yaml" || die "resolved config has no collator_kwargs.query_compr_rate: $RATE"
grep -qxF "  training_dataset: $DATA" "$OUT/training_config.yaml" || die "resolved data.training_dataset is not exactly $DATA"
echo "=== LABEL CHECK (first collated sample) ==="
for _ in $(seq 1 720); do   # up to 1 h: dataset into RAM + model load
  grep -aq '^---- labels -----' "$LOG" && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
LAB=$(awk '/^---- labels -----/{getline; print; exit}' "$LOG")
echo "${LAB:0:400}"
[[ "$LAB" == *"Question: "*"Answer: "* ]] || die "the first collated sample's labels are not 'Question: … Answer: …'"
# Step-100 preview snapshot while the run trains (the files a PISCO eval loads; no optimizer / scheduler state)
while kill -0 $PID 2>/dev/null; do
  if [[ ! -d "$SNAP" && -f "$OUT/checkpoint-100/trainer_state.json" ]]; then
    sleep 120   # let the checkpoint's last writes land
    mkdir -p "$SNAP.tmp" && for f in "$OUT"/checkpoint-100/*; do
      case $(basename "$f") in optimizer.pt|scheduler.pt|training_args.bin) ;; *) cp -r "$f" "$SNAP.tmp/" ;; esac
    done
    if [[ $(du -sb "$OUT/checkpoint-100/decoder_state.pt" | cut -f1) == $(du -sb "$SNAP.tmp/decoder_state.pt" 2>/dev/null | cut -f1) ]]; then
      mv "$SNAP.tmp" "$SNAP"; cp "$OUT/training_config.yaml" "$SNAPD/"; echo "step-100 snapshot -> $SNAP"
    else
      mv "$SNAP.tmp" "$SNAP.VOID_$(date +%s)"; echo "!! step-100 snapshot size mismatch: set aside, preview lost"
    fi
  fi
  sleep 60
done
wait $PID; RC=$?
echo "=== COLLATOR KWARGS (resolved) ==="
grep -aE '^ *(compress_query|query_compr_rate|query_dependent):' "$OUT/training_config.yaml"
echo "=== step-100 snapshot: $([[ -d $SNAP ]] && echo present || echo MISSING) ==="
echo "=== NaN lines ==="
tr '\r' '\n' < "$LOG" | grep -aciE "'loss': '?nan|grad_norm': '?nan"
echo "=== LOSS (last 20) ==="
tr '\r' '\n' < "$LOG" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -20
echo "=== EXIT CODE $RC ==="; exit $RC
