#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:45:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/g0_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/g0_%j.out
# Campaign qmem: arm U (the CPU unit tests, run as run_tests_cpu.sh does) + feasibility gate G0
# (campaign_qmem/CAMPAIGN.md): compress_query off / on on 20 rows each of the documents finetune set and the three house
# eval sets, through the finetune path (torch_call) and the eval path (gen_pisco), model expQ/rebuild/ft_P_s42/model,
# PX 1,003,520, document rate 8, question rates 4 / 8 / 16 / 32; + the one-row padding count on 100 photo finetune rows.
# Exit 0 = PASS, 3 = (a) FAIL, 5 = (b) FAIL, 4 = instrument FAIL, 6 = G0 PASS but a unit test failed.
#   expmon launch --exp qmem --stage G0 -p gpu-be --exclude 'homer-[005-009],homer-[011-014],homer-017,homer-019' --time 0:45:00 scripts/qmem/g0_qslots.sbatch [N=20] [NPAD=100]
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
N=${1:-20}; NPAD=${2:-100}
OUT=$R/expQ/qmem/g0_${SLURM_JOB_ID}
if [[ -f "$OUT/g0.json" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then echo "requeue: $OUT/g0.json exists"; exit 0; fi
echo "FACTORS kind=probe arm=G0 n_per_set=$N n_pad=$NPAD px=1003520 rate=8 qrates=4,8,16,32 model=ft_P_s42 compress_query=0,1"
echo "node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py eval_mm_4b.sh test_mm_collators.py | head
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py pisco/mm_utils.py test_mm_collators.py scripts/qmem/g0_qslots.py | cut -c1-8,33-
echo "=== ARM U: unit tests (test_positions.py test_mm_collators.py test_freeze.py, as run_tests_cpu.sh) ==="
URC=0
for t in test_positions.py test_mm_collators.py test_freeze.py; do
  echo "--- $t"; env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u $t 2>&1 | grep -aE "^(Ran |OK|FAILED|ERROR:|FAIL:)" ; [[ ${PIPESTATUS[0]} -eq 0 ]] || URC=1
done
echo "=== ARM U EXIT $URC ==="
echo "=== G0 ==="
env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u scripts/qmem/g0_qslots.py --out "$OUT" --n "$N" --n_pad "$NPAD"
RC=$?
[[ $RC -eq 0 && $URC -ne 0 ]] && RC=6
echo "=== EXIT CODE $RC ==="; exit $RC
