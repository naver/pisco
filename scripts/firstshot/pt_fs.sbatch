#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/pt_fs_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/pt_fs_%j.out
#
# Campaign firstshot, arm D (campaign_firstshot/CAMPAIGN.md): the fp32 control stage 2 of campaign rebuild (arm P of
# scripts/rebuild/pt_stage2.sbatch, run as recorded in expQ/rebuild/P/training_config.yaml) with ONE change: the
# training data (data.training_dataset = the first-shot sets, docs/firstshot_dataset.md section 2, 159,353 rows).
#   smoke: expmon launch --exp firstshot --stage D_smoke --time 1:30:00 scripts/firstshot/pt_fs.sbatch 20
#   full:  expmon launch --exp firstshot --stage D --time <smoke s/step x 2490 x 1.25> scripts/firstshot/pt_fs.sbatch
#   config only (CPU): expmon launch --exp firstshot --stage D_cfg -p gpu-be --gres=gpu:0 --mem 16G --time 0:20:00 \
#          scripts/firstshot/pt_fs.sbatch cfg
# Output expQ/firstshot/D/ (smoke: expQ/firstshot/D_smoke<N>/). The resolved config is compared with P's
# (scripts/rebuild/config_check.py, run as a tool): any difference other than data.training_dataset (and max_steps
# for a smoke) kills the run (exit 3). Resumable: a requeue restarts in the same dir and reloads checkpoint-N.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
ARM=D; STEPS=${1:-}
REC=$R/expQ/rebuild/P/training_config.yaml
START=$R/expQ/archq3/pt_text_5M_spread/model
DATA=$R/data/firstshot_s2_pdfa,$R/data/firstshot_wiki_desc,$R/data/firstshot_s2_photos,$R/data/firstshot_s2_pages,$R/data/firstshot_s2_charts,$R/data/nav_pretrain_desc:5000,$R/data/firstshot_short_texts_desc
ALLOW=data.training_dataset
X=(++model_config_overrides.torch_dtype=float32 ++model_config_overrides.frozen_base_dtype=bfloat16)   # arm P, unchanged
# Arm P's argv (expQ/rebuild/P/.hydra/overrides.yaml) minus the data, which comes from PT_DATA.
BASE=(+model_config_overrides.image_max_pixels=1003520 hf_training.learning_rate=3e-5
  collator_kwargs.p_text=0.5 collator_kwargs.p_image_ae=0.2 collator_kwargs.p_image_cont=0.05
  +collator_kwargs.p_desc=0.15 +collator_kwargs.p_find=0.1 +model_config_overrides.kd_weight=0.5
  +collator_kwargs.teacher_inputs=true +collator_kwargs.teacher_max_length=6144 ++hf_training.seed=43)
if [[ "$STEPS" == cfg ]]; then      # resolve the config only: proves Hydra takes this arm's overrides as written
  OUT=$R/expQ/firstshot/${ARM}_cfg; mkdir -p "$OUT"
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
OUT=$R/expQ/firstshot/$NAME
if [[ -f "$OUT/model/config.json" ]]; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/model complete, nothing to redo"; exit 0; fi
  echo "refusing to overwrite $OUT/model"; exit 3
fi
mkdir -p "$OUT"
echo "FACTORS kind=pt_stage2 arm=$ARM data=firstshot seed=43 max_steps=${STEPS:-full} start=pt_text_5M_spread rows=159353 bs=8 accum=8 lr=3e-5 px=1003520 fp32=1"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; git rev-parse --short HEAD; git status --short pisco/ | head
md5sum pt_mm_4b.sh pisco/train.py pisco/model.py pisco/mm_collator.py pisco/mm_utils.py \
  scripts/firstshot/pt_fs.sbatch scripts/rebuild/config_check.py | cut -c1-8,33-
MARK=$OUT/.started_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}; touch "$MARK"
PT_DATA=$DATA PT_OUT=$OUT setsid bash $R/pt_mm_4b.sh 160000 8 8 merger "$START" "${BASE[@]}" "${X[@]}" &
PID=$!
for _ in $(seq 1 180); do      # train.py writes the config before loading data; 15 min at most
  [[ "$OUT/training_config.yaml" -nt "$MARK" ]] && break
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "=== CONFIG CHECK vs $REC (law: only data.training_dataset; smoke: max_steps) ==="
if ! pixi run python -I scripts/rebuild/config_check.py "$REC" "$OUT/training_config.yaml" "$ALLOW"; then
  echo "config check FAILED or no config written: killing the run"; kill -TERM -- -$PID 2>/dev/null; wait $PID
  echo "=== EXIT CODE 3 ==="; exit 3
fi
wait $PID; RC=$?
echo "=== LOSS (logged every 10 steps, last 30) ==="
tr '\r' '\n' < "$R/expQ/firstshot/pt_fs_${SLURM_JOB_ID}.out" | grep -aoE "\{'loss': '?[0-9.]+'?[^}]*\}" | tail -30
echo "=== TASK COUNTS (last per worker) ==="
grep -a '\[mm-pretrain\] task counts' "$R/expQ/firstshot/pt_fs_${SLURM_JOB_ID}.out" | tail -4
echo "=== EXIT CODE $RC ==="; exit $RC
