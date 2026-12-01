#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/cued_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/rebuild/cued_%j.out
# Campaign rebuild, gate 1 for arm W: cued readout of a long page's last / top window (scripts/rebuild/cued_recall.py).
#   expmon launch --exp rebuild --stage W_cued … scripts/rebuild/cued_recall.sbatch SET NAME:MODEL:FMT:WIN:SLOTS [...]
#   plumbing: env LIMIT=5 -> first 5 pages, every file (passes and ref_<window>.json) under recall/cued_lim5/
# Outputs expQ/rebuild/recall/cued/ (or cued_lim<N>/); a pass whose file exists is skipped, so a requeue resumes.
# Pair: python3 -I scripts/rebuild/cued_pair.py --dir expQ/rebuild/recall/cued   (plumbing: --dir …/cued_lim5)
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
SET=${1:?eval_data set name}; shift
nvidia-smi -L
echo "FACTORS kind=cued_recall set=$SET limit=${LIMIT:-all} passes=$*"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0} git $(git rev-parse --short HEAD)"
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/longdoc/mem_recall.py scripts/rebuild/cued_recall.py scripts/rebuild/cued_recall.sbatch \
  | cut -c1-8,33-
OUT=$R/expQ/rebuild/recall/cued; LIM=()
[[ -n "${LIMIT:-}" ]] && { OUT=${OUT}_lim$LIMIT; LIM=(--limit "$LIMIT"); }
pixi run python -u scripts/rebuild/cued_recall.py --data_path "$R/eval_data/$SET" --out_dir "$OUT" "${LIM[@]}" "$@"
RC=$?
if [[ $RC == 0 ]]; then
  python3 -I -c "import json,sys,glob; fs=sorted(glob.glob(sys.argv[1]+'/*.json')); \
[print('[plumbing]', f.split('/')[-1], 'pages', len(r), 'words', [len(x['text'].split()) for x in r][:5], \
'stride', {x.get('stride') for x in r}) for f in fs if not f.split('/')[-1].startswith(('ref_','gate_')) \
for r in [json.load(open(f))['records']]]" "$OUT"
fi
echo "=== EXIT CODE $RC ==="; exit $RC
