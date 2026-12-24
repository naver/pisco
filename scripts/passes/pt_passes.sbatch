#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=3-12:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/passes/pt_passes_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/passes/pt_passes_%j.out
#
# Campaign passes (campaign_passes/CAMPAIGN.md): the first-shot stage 2 (arm D of scripts/firstshot/pt_fs.sbatch, run
# as recorded in expQ/firstshot/D/training_config.yaml) with ONE change: the number of passes over its 159,353 rows.
#   pt_passes.sbatch 2            arm A: fresh from stage 1, ONE linear schedule over 2 passes (4,978 steps) -> expQ/passes/A/
#   pt_passes.sbatch 4            arm B, fresh: one schedule over 4 passes (9,956 steps)                     -> expQ/passes/B/
#   pt_passes.sbatch cont <N>     arm B, continued: start = expQ/passes/A/model, N more passes; the schedule restarts
#                                 (ONE extra listed difference: model_name_or_path)                         -> expQ/passes/B/
#   a last argument "cfg" resolves the config only (CPU): … -p gpu-be --gres=gpu:0 --mem 16G --time 0:20:00 … 2 cfg
#   a last argument <steps> is a smoke (output …_smoke<steps>/): … --time 1:30:00 … 2 20
#   expmon launch --exp passes --stage A --time <s/step x steps x 1.25> scripts/passes/pt_passes.sbatch 2
# The resolved config is compared with D's (scripts/rebuild/config_check.py, run as a tool): any difference other than
# hf_training.num_train_epochs (cont: + model_name_or_path; smoke: + max_steps) kills the run (exit 3).
# Resumable: a requeue or a relaunch after TIMEOUT restarts in the same dir and reloads the last checkpoint-N.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
REC=$R/expQ/firstshot/D/training_config.yaml
ALLOW=hf_training.num_train_epochs
case "${1:-}" in
  2)    ARM=A; N=2; FORM=fresh; START=$R/expQ/archq3/pt_text_5M_spread/model; STEPS=${2:-} ;;
  4)    ARM=B; N=4; FORM=fresh; START=$R/expQ/archq3/pt_text_5M_spread/model; STEPS=${2:-} ;;
  cont) ARM=B; N=${2:?passes to add}; FORM=cont; START=$R/expQ/passes/A/model; STEPS=${3:-}; ALLOW+=,model_name_or_path
        [[ "$N" =~ ^[1-9]$ ]] || { echo "cont needs a number of passes (1-9)"; exit 2; } ;;
  *) echo "usage: pt_passes.sbatch 2|4 [cfg|<steps>]   or   pt_passes.sbatch cont <N> [cfg|<steps>]"; exit 2 ;;
esac
DATA=$R/data/firstshot_s2_pdfa,$R/data/firstshot_wiki_desc,$R/data/firstshot_s2_photos,$R/data/firstshot_s2_pages,$R/data/firstshot_s2_charts,$R/data/nav_pretrain_desc:5000,$R/data/firstshot_short_texts_desc
X=(++model_config_overrides.torch_dtype=float32 ++model_config_overrides.frozen_base_dtype=bfloat16)   # arm D, unchanged
# Arm D's argv (scripts/firstshot/pt_fs.sbatch) plus the number of passes.
BASE=(+model_config_overrides.image_max_pixels=1003520 hf_training.learning_rate=3e-5
  collator_kwargs.p_text=0.5 collator_kwargs.p_image_ae=0.2 collator_kwargs.p_image_cont=0.05
  +collator_kwargs.p_desc=0.15 +collator_kwargs.p_find=0.1 +model_config_overrides.kd_weight=0.5
  +collator_kwargs.teacher_inputs=true +collator_kwargs.teacher_max_length=6144 ++hf_training.seed=43
  ++hf_training.num_train_epochs=$N)
if [[ "$STEPS" == cfg ]]; then      # resolve the config only: proves Hydra takes this arm's overrides as written
  OUT=$R/expQ/passes/${ARM}_${FORM}${N}_cfg; mkdir -p "$OUT"
  PT_DATA=$DATA PT_OUT=$OUT bash $R/pt_mm_4b.sh 160000 8 8 merger "$START" "${BASE[@]}" "${X[@]}" --cfg job \
    > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | grep -v nvidia | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
[[ -f "$START/config.json" ]] || { echo "missing start model $START"; exit 2; }
NAME=$ARM
if [[ -n "$STEPS" ]]; then
  [[ "$STEPS" =~ ^[0-9]+$ ]] || { echo "last argument must be cfg or a number of steps"; exit 2; }
  NAME=${ARM}_${FORM}${N}_smoke$STEPS; X+=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps
fi
OUT=$R/expQ/passes/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
# one form per run dir: a relaunch that resumes must be the same recipe
F="$OUT/.recipe"; RCP="form=$FORM passes=$N start=$START"
if [[ -f "$F" && "$(cat "$F")" != "$RCP" ]]; then echo "run dir $OUT was started as: $(cat "$F"); refusing: $RCP"; exit 3; fi
echo "$RCP" > "$F"
echo "FACTORS kind=pt_stage2 arm=$ARM passes=$N form=$FORM data=firstshot seed=43 max_steps=${STEPS:-full} start=$(basename $(dirname $START)) rows=159353 bs=8 accum=8 lr=3e-5 px=1003520 fp32=1"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0} last checkpoint: $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)"
git rev-parse --short HEAD; git status --short pisco/ | head
md5sum pt_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/passes/pt_passes.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
PT_DATA=$DATA PT_OUT=$OUT setsid bash $R/pt_mm_4b.sh 160000 8 8 merger "$START" "${BASE[@]}" "${X[@]}" &
PID=$!
for _ in $(seq 1 180); do      # train.py writes the config before loading data; 15 min at most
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
echo "=== LOSS (logged every 10 steps, last 30) ==="
tr '\r' '\n' < "$R/expQ/passes/pt_passes_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -30
echo "=== TASK COUNTS (last per worker) ==="
grep -a '\[mm-pretrain\] task counts' "$R/expQ/passes/pt_passes_${SLURM_JOB_ID}.out" | tail -4
echo "=== EXIT CODE $RC ==="; exit $RC
