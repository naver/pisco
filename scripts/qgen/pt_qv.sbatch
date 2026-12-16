#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/pt_qv_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qgen/pt_qv_%j.out
#
# Stage-2 arm QV (owner 2026-12-16: "one arm with detail questions and value targets together"): the first-shot stage 2
# (arm D of scripts/firstshot/pt_fs.sbatch, run as recorded in expQ/firstshot/D/training_config.yaml) with ONE change:
# the collator = pisco.mm_value_collator.MultimodalValuePretrainingCollator with a share P_QA of detail questions
# (data/qgen/merged/qa.jsonl) and a share P_VAL of value targets (verified chart tables, number lines); the other
# tasks keep their proportions in the rest. Same data, start model, steps, lr, precision, seed.
#   config only (CPU): sbatch -p gpu-be --gres=gpu:0 --mem 16G --time 0:20:00 scripts/qgen/pt_qv.sbatch cfg
#   smoke: sbatch --time 1:30:00 scripts/qgen/pt_qv.sbatch 20          full: sbatch scripts/qgen/pt_qv.sbatch
# Output expQ/qgen/QV/ (smoke: expQ/qgen/QV_smoke<N>/). The resolved config is compared with D's
# (scripts/rebuild/config_check.py, run as a tool): any difference other than the collator keys below (and max_steps
# for a smoke) kills the run (exit 3). Resumable: a requeue restarts in the same dir and reloads checkpoint-N.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
ARM=QV; STEPS=${1:-}; P_QA=${P_QA:-0.2}; P_VAL=${P_VAL:-0.1}; T=$R/data/qgen/targets
REC=$R/expQ/firstshot/D/training_config.yaml
START=$R/expQ/archq3/pt_text_5M_spread/model
DATA=$R/data/firstshot_s2_pdfa,$R/data/firstshot_wiki_desc,$R/data/firstshot_s2_photos,$R/data/firstshot_s2_pages,$R/data/firstshot_s2_charts,$R/data/nav_pretrain_desc:5000,$R/data/firstshot_short_texts_desc
ALLOW=collator_class,collator_kwargs.p_qa,collator_kwargs.qa_path,collator_kwargs.p_val,collator_kwargs.val_paths
X=(++model_config_overrides.torch_dtype=float32 ++model_config_overrides.frozen_base_dtype=bfloat16)   # arm P, unchanged
# Arm P's argv (expQ/rebuild/P/.hydra/overrides.yaml) minus the data, which comes from PT_DATA.
BASE=(+model_config_overrides.image_max_pixels=1003520 hf_training.learning_rate=3e-5
  collator_kwargs.p_text=0.5 collator_kwargs.p_image_ae=0.2 collator_kwargs.p_image_cont=0.05
  +collator_kwargs.p_desc=0.15 +collator_kwargs.p_find=0.1 +model_config_overrides.kd_weight=0.5
  +collator_kwargs.teacher_inputs=true +collator_kwargs.teacher_max_length=6144 ++hf_training.seed=43
  collator_class=pisco.mm_value_collator.MultimodalValuePretrainingCollator
  +collator_kwargs.p_qa=$P_QA +collator_kwargs.qa_path=$R/data/qgen/merged/qa.jsonl +collator_kwargs.p_val=$P_VAL
  "+collator_kwargs.val_paths=[$T/charts_table_verified.jsonl,$T/pdfa_numbers.jsonl,$T/pages_numbers.jsonl]")
if [[ "$STEPS" == cfg ]]; then      # resolve the config only: proves Hydra takes this arm's overrides as written
  OUT=$R/expQ/qgen/${ARM}_cfg; mkdir -p "$OUT"
  PT_DATA=$DATA PT_OUT=$OUT bash $R/pt_mm_4b.sh 160000 8 8 merger "$START" "${BASE[@]}" "${X[@]}" --cfg job \
    > "$OUT/cfg_stdout.txt" 2>&1
  awk '/^output_dir:/{p=1} /^=== EXIT CODE/{p=0} p' "$OUT/cfg_stdout.txt" > "$OUT/training_config.yaml"
  grep -a -iE 'error|exception' "$OUT/cfg_stdout.txt" | grep -v nvidia | head -5
  pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; RC=$?
  echo "=== EXIT CODE $RC ==="; exit $RC
fi
NAME=$ARM
if [[ -n "$STEPS" ]]; then
  NAME=${ARM}_smoke$STEPS; X+=(++hf_training.max_steps=$STEPS); ALLOW+=,hf_training.max_steps
fi
OUT=$R/expQ/qgen/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=pt_stage2 arm=$ARM p_qa=$P_QA p_val=$P_VAL data=firstshot seed=43 max_steps=${STEPS:-full} start=pt_text_5M_spread rows=159353 bs=8 accum=8 lr=3e-5 px=1003520 fp32=1"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum pt_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py pisco/mm_qa_collator.py pisco/mm_value_collator.py \
  scripts/qgen/pt_qv.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
PT_DATA=$DATA PT_OUT=$OUT setsid bash $R/pt_mm_4b.sh 160000 8 8 merger "$START" "${BASE[@]}" "${X[@]}" &
PID=$!
for _ in $(seq 1 180); do      # train.py writes the config before loading data; 15 min at most
  [[ "$OUT/training_config.yaml" -nt "$MARK" ]] && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "=== CONFIG CHECK vs $REC (only the collator keys; smoke: max_steps) ==="
if ! pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; then
  echo "config check FAILED or no config written: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID
  echo "=== EXIT CODE 3 ==="; exit 3
fi
wait $PID; RC=$?
echo "=== LOSS (logged every 10 steps, last 30) ==="
tr '\r' '\n' < "$R/expQ/qgen/pt_qv_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -30
echo "=== TASK COUNTS (last per worker) ==="
grep -a -E '\[mm-(pretrain|val|qa)\]' "$R/expQ/qgen/pt_qv_${SLURM_JOB_ID}.out" | tail -4
echo "=== EXIT CODE $RC ==="; exit $RC
