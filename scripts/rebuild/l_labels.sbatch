#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/labels_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/labels_%j.out
#
# Campaign rebuild, arm L (CAMPAIGN.md "Arms" row L): judge the teacher label of every finetune row R trained on
# (first 20,000 rows of mm_ft_docpages_20k_1m_teacher, first 8,000 of mm_ft_natural_8k_teacher) against the dataset
# gold with the Qwen3-8B rubric judge, then DROP the judged-wrong rows (refusals count as wrong).
# Tools are RUN, never edited: scripts/mmrl_teacher_split.py dump/build, scripts/judge_mm_docqa.py.
# Health (law): rows judged = rows dumped; 100 planted rows per set: 50 exact gold copies judged right and 50 golds
# swapped with another row's judged wrong, each >= 95 % (scripts/rebuild/l_labels.py check), else exit 4.
#   smoke: expmon launch --exp rebuild --stage L_labels_smoke -p gpu-be --exclude=homer-[005-009] --time … \
#            scripts/rebuild/l_labels.sbatch 300        (first 300 rows of each set; outputs expQ/rebuild/labels/smoke300/)
#   full:  expmon launch --exp rebuild --stage L_labels … scripts/rebuild/l_labels.sbatch
#          -> data/rebuild_ft_clean_docpages, data/rebuild_ft_clean_natural (never overwritten), judged files
#             under expQ/rebuild/labels/. A requeue resumes: dumps, planted files and the judge marker are kept.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
LIMIT=${1:-}
if [[ -n "$LIMIT" ]]; then OUT=$R/expQ/rebuild/labels/smoke$LIMIT; else OUT=$R/expQ/rebuild/labels; fi
mkdir -p "$OUT"
nvidia-smi -L
echo "FACTORS kind=l_labels limit=${LIMIT:-full} judge=Qwen3-8B prompt=rubric"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0} git $(git rev-parse --short HEAD)"
md5sum scripts/mmrl_teacher_split.py scripts/judge_mm_docqa.py scripts/judge_prompts.py pisco/reward.py \
  scripts/rebuild/l_labels.py scripts/rebuild/l_labels.sbatch | cut -c1-8,33-
SETS=("docpages $R/data/mm_ft_docpages_20k_1m_teacher 20000" "natural $R/data/mm_ft_natural_8k_teacher 8000")
FILES=(); NAMES=()
for s in "${SETS[@]}"; do
  read -r NAME DATA N <<< "$s"
  [[ -n "$LIMIT" ]] && N=$LIMIT
  TOTAL=$(pixi run python -I scripts/rebuild/l_labels.py nrows --data "$DATA" | tail -1)
  echo "=== $NAME: $DATA has $TOTAL rows, R trained on the first $N ==="
  [[ "$TOTAL" =~ ^[0-9]+$ && "$TOTAL" -ge "$N" ]] || { echo "bad row count '$TOTAL'"; exit 2; }
  SRC=$DATA
  if [[ "$TOTAL" -gt "$N" ]]; then
    SRC=$OUT/src_$NAME
    [[ -f "$SRC/dataset_dict.json" ]] || pixi run python -I scripts/rebuild/l_labels.py subset --data "$DATA" --n "$N" \
      --out "$SRC" || { echo "subset failed"; exit 1; }
  fi
  J=$OUT/${NAME}_judge.json
  if [[ ! -e "$J" ]]; then
    pixi run python -u scripts/mmrl_teacher_split.py dump --data "$SRC" --out "$J.tmp" && mv "$J.tmp" "$J" \
      || { echo "dump failed"; exit 1; }
  fi
  ND=$(python3 -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))['records']))" "$J")
  [[ "$ND" == "$N" ]] || { echo "dump has $ND rows, expected $N"; exit 2; }
  P=$OUT/${NAME}_planted.json
  [[ -e "$P" ]] || python3 -I scripts/rebuild/l_labels.py plant --dump "$J" --out "$P" --n 100 --seed 0 || exit 1
  FILES+=("$J" "$P"); NAMES+=("$NAME:$SRC")
done
if [[ ! -e "$OUT/.judged" ]]; then
  echo "=== judge ${#FILES[@]} files ==="
  pixi run python -u scripts/judge_mm_docqa.py "${FILES[@]}" --batch_size 64 || { echo "judge failed"; exit 1; }
  touch "$OUT/.judged"
fi
RC=0
for ns in "${NAMES[@]}"; do
  NAME=${ns%%:*}; SRC=${ns#*:}
  python3 -I scripts/rebuild/l_labels.py check --dump "$OUT/${NAME}_judge.json" --planted "$OUT/${NAME}_planted.json" \
    || { echo "HEALTH FAIL $NAME"; RC=4; continue; }
  echo "=== $NAME: refusals count as wrong ==="
  python3 -I scripts/rebuild/l_labels.py final --judged "$OUT/${NAME}_judge.json" --out "$OUT/${NAME}_final.json" \
    ${L_KEEP_GOLD_REFUSAL:+--keep_gold_refusal} || exit 1   # env L_KEEP_GOLD_REFUSAL=1: owner question 2026-12-01
  if [[ -n "$LIMIT" ]]; then CLEAN=$OUT/clean_$NAME; else CLEAN=$R/data/rebuild_ft_clean_$NAME; fi
  if [[ -e "$CLEAN" ]]; then echo "exists, kept: $CLEAN"; continue; fi
  pixi run python -u scripts/mmrl_teacher_split.py build --data "$SRC" --judged "$OUT/${NAME}_final.json" \
    --out_pd "$CLEAN" || { echo "build failed"; exit 1; }
done
echo "=== EXIT CODE $RC ==="; exit $RC
