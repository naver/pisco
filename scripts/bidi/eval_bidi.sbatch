#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:30:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/eval_bidi_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/bidi/eval_bidi_%j.out
# Campaign bidi: the read of scripts/longdoc/eval_seq.sbatch (several sets of one model in ONE job, each set the cell
# eval_mm_4b.sh runs), with ONE change: the model is loaded through scripts/bidi/eval_bidi.py (BidiPISCO), so a
# checkpoint trained with bidi_slots is compressed with the attention pattern it was trained with.
# How: eval_mm_4b.sh is run from a copy in which the path scripts/eval_mm_docqa.py is replaced by
# scripts/bidi/eval_bidi.py and nothing else (the diff is printed and must be that one line). Same env, same output
# names, same judge, same requeue markers. eval_mm_4b.sh, scripts/eval_mm_docqa.py and the judge are not edited.
#   expmon launch --exp bidi --stage <arm> --env MNT=512 --env PX=1003520 -p gpu-be --exclude='homer-[005-009]' \
#     scripts/bidi/eval_bidi.sbatch MODEL pisco CML=4096 <mrqa> CML=256 CHUNK=1 <mrqa> CHUNK=0 CML=4096 TOPK=10 <hotpot>
# env LIMIT=N reads the first N questions of every set (plumbing only; the file gets a _limN name).
# Exit code: the last failing set's, else 0; every set runs even if an earlier one failed.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
MODEL=$1; MODE=$2; shift 2
[[ -z "$MODEL" || -z "$MODE" || $# -eq 0 ]] && { echo "usage: eval_bidi.sbatch MODEL MODE [KEY=VAL …] SET …"; exit 2; }
[[ "${MNT:-}" =~ ^[0-9]+$ && "$MNT" != "32" ]] || { echo "eval_bidi: set env MNT to an integer other than 32"; exit 2; }
export MNT
md5sum scripts/longdoc/eval_seq.sbatch scripts/longdoc/eval_mnt.sbatch
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py pisco/model.py
md5sum scripts/bidi/eval_bidi.sbatch scripts/bidi/eval_bidi.py scripts/bidi/bidi_pisco.py
python3 -c "import json,sys; print('checkpoint bidi_slots =', json.load(open(sys.argv[1]+'/config.json')).get('bidi_slots'))" "$MODEL"
COPY=$R/expQ/bidi/.eval_mm_4b_bidi_${SLURM_JOB_ID:-$$}.sh
sed 's#scripts/eval_mm_docqa\.py --mode#scripts/bidi/eval_bidi.py --mode#' eval_mm_4b.sh > "$COPY"
ND=$(diff eval_mm_4b.sh "$COPY" | grep -c '^[<>]')
diff eval_mm_4b.sh "$COPY" | cut -c1-160
[[ "$ND" == "2" ]] || { echo "eval_bidi: the copy differs from eval_mm_4b.sh by $ND lines, expected 1 changed line"; rm -f "$COPY"; exit 3; }
RC=0; n=0
for a in "$@"; do
  if [[ "$a" != /* && "$a" == [A-Z]*=* ]]; then export "$a"; echo "eval_bidi: export $a"; continue; fi
  n=$((n + 1))
  echo "=== eval_bidi set $n: $a  (TOPK=${TOPK:-} CML=${CML:-} CHUNK=${CHUNK:-} DML=${DML:-} MNT=${MNT:-})"
  bash "$COPY" "$MODEL" "$MODE" "${LIMIT:-}" "$a"; r=$?
  echo "=== eval_bidi set $n rc=$r"
  [[ $r -ne 0 ]] && RC=$r
done
rm -f "$COPY"
echo "=== EXIT CODE $RC ==="; exit $RC
