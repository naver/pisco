#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=7:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/round2_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/qmem/round2_%j.out
# Campaign qmem, round 2 inference probes (campaign_qmem/CAMPAIGN.md "Round 2", owner REQUEST 2026-12-11 16:52).
# Nothing trains. Three phases, chained smoke -> build -> read (--dependency afterok):
#   smoke  every path on a few rows: build (12 rows per set, sets eval_data/qmem_smoke_*), D4 on 6 rows, the shared
#          eval_mm_4b.sh on the smoke swap / rebuilt sets for both models, then the readout. Exit != 0 on any failure.
#   build  D1 swapped-question sets, D2 rebuilt-question sets (start model readback at rates 8 / 32), D3 readbacks
#          (scripts/qmem/round2_build.py) -> eval_data/qmem_{swapq,reconq8,reconq32}_{docs,text}, expQ/qmem/round2/
#   read   D4 attention probe (scripts/qmem/attn_probe.py), then 9 reads with eval_mm_4b.sh run unchanged (MNT 512,
#          PX 1003520, judge): D1 arm Q (QC=1) and control on the swapped sets, D2 control on the rebuilt sets (rate 8
#          and 32), the step-400 checkpoint of arm Q (QC=1) on documents; then scripts/qmem/round2_report.py.
#   expmon launch --exp qmem --stage D --env MNT=512 --env PX=1003520 -p gpu-be -x '<exclude>' -t <T> scripts/qmem/round2.sbatch <phase>
# Requeue: build renames its partial outputs to VOID_*_r<restart> and starts over; read reuses eval_mm_4b.sh's done
# markers and a finished d4.json.
source ~/.bashrc
R=/beegfs/scratch/user/hdejean/pisco
cd $R
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/beegfs/scratch/user/hdejean/Reranking/cache
PHASE=${1:?smoke|build|read}
[[ "${MNT:-}" == "512" && "${PX:-}" == "1003520" ]] \
  || { echo "round2: launch with --env MNT=512 --env PX=1003520 (got MNT='${MNT:-}' PX='${PX:-}')"; exit 2; }
for v in QC QCR QD CHUNK CML TOPK RAW DML LIMIT; do [[ -n "${!v:-}" ]] && { echo "round2: $v is set per read here; do not pass it"; exit 2; }; done
RST=${SLURM_RESTART_COUNT:-0}
echo "FACTORS kind=probe arm=round2 phase=$PHASE mnt=$MNT px=$PX model=ft_qc_s42+ft_P_s42"
echo "node $(hostname) restart $RST"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
git rev-parse --short HEAD; git status --short pisco/ scripts/eval_mm_docqa.py eval_mm_4b.sh | head
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py scripts/paired_judge.py pisco/model.py \
  pisco/mm_collator.py scripts/qmem/round2.sbatch scripts/qmem/round2_build.py scripts/qmem/attn_probe.py \
  scripts/qmem/round2_report.py | cut -c1-8,33-
D=$R/eval_data; Q=$R/expQ/qmem/ft_qc_s42/model; C=$R/expQ/qmem/zs_P_s42/model   # C = symlink to ft_P_s42 (control)
PY="env CONDA_OVERRIDE_CUDA=12.7 pixi run python -u"
RC=0
read_set() {   # read_set <model> <QC 0|1> <CML or ''> <data>: one eval_mm_4b.sh cell, unchanged
  local m=$1 qc=$2 cml=$3 data=$4 r
  echo "=== round2 read: $(basename "$(dirname "$m")")/$(basename "$m") QC=$qc CML=${cml:-256} $(basename "$data")"
  if [[ $qc == 1 ]]; then env QC=1 TOPK=4 CML=$cml bash eval_mm_4b.sh "$m" pisco "" "$data"; r=$?
  else env -u QC TOPK=4 CML=$cml bash eval_mm_4b.sh "$m" pisco "" "$data"; r=$?; fi
  echo "=== round2 read rc=$r"; [[ $r -ne 0 ]] && RC=$r
}
case $PHASE in
  smoke)
    O=$R/expQ/qmem/round2_smoke
    if [[ $RST -gt 0 ]]; then for p in $O $D/qmem_smoke_*; do [[ -e $p ]] && mv "$p" "$(dirname "$p")/VOID_$(basename "$p")_r$RST"; done; fi
    $PY scripts/qmem/round2_build.py --out $O --prefix qmem_smoke_ --limit 12 || { echo "=== EXIT CODE 4 (build)"; exit 4; }
    $PY scripts/qmem/attn_probe.py --out $O/d4 --limit 6 || { echo "=== EXIT CODE 5 (d4)"; exit 5; }
    read_set $Q 1 "" $D/qmem_smoke_swapq_docs
    read_set $C 0 "" $D/qmem_smoke_swapq_docs
    read_set $C 0 4096 $D/qmem_smoke_reconq8_text
    for f in $R/expQ/qmem/ft_qc_s42/eval/mm_docqa_pisco_px1003520_qc_mnt512_qmem_smoke_swapq_docs.json \
             $R/expQ/qmem/zs_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_qmem_smoke_swapq_docs.json \
             $R/expQ/qmem/zs_P_s42/eval/mm_docqa_pisco_px1003520_cml4096_mnt512_qmem_smoke_reconq8_text.json; do   # textual paths: zs_P_s42/model is a symlink, model/.. would leave expQ/qmem
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); r=d["records"]; assert len(r)==12, len(r); assert all(x.get("judge") is not None for x in r), "unjudged"; print("smoke file OK", sys.argv[1], d["summary"].get("compress_query", False))' "$f" || RC=6
    done
    python3 scripts/qmem/round2_report.py --build $O --d4 $O/d4 | head -40
    ;;
  build)
    O=$R/expQ/qmem/round2
    if [[ $RST -gt 0 ]]; then
      for p in $O $D/qmem_swapq_docs $D/qmem_swapq_text $D/qmem_reconq8_docs $D/qmem_reconq8_text $D/qmem_reconq32_docs $D/qmem_reconq32_text; do
        [[ -e $p ]] && mv "$p" "$(dirname "$p")/VOID_$(basename "$p")_r$RST"
      done
    fi
    $PY scripts/qmem/round2_build.py --out $O --prefix qmem_; RC=$?
    ;;
  read)
    O=$R/expQ/qmem/round2
    for s in swapq_docs swapq_text reconq8_docs reconq8_text reconq32_docs reconq32_text; do
      [[ -d $D/qmem_$s ]] || { echo "round2 read: missing $D/qmem_$s (build not done)"; exit 2; }
    done
    if [[ -f $O/d4/d4.json ]]; then echo "d4.json exists (requeue): kept"
    else $PY scripts/qmem/attn_probe.py --out $O/d4 || RC=5; fi
    read_set $Q 1 "" $D/qmem_swapq_docs                                  # D1 arm Q, documents
    read_set $C 0 "" $D/qmem_swapq_docs                                  # D1 control, documents
    read_set $C 0 "" $D/qmem_reconq8_docs                                # D2 control, rate-8 rebuilt
    read_set $C 0 "" $D/qmem_reconq32_docs                               # D2 graded known positive
    read_set $R/expQ/qmem/ft_qc_s42/checkpoint-400 1 "" $D/mm_docqa_1500_1m   # learning curve, step 400
    read_set $Q 1 4096 $D/qmem_swapq_text                                # D1 arm Q, text
    read_set $C 0 4096 $D/qmem_swapq_text                                # D1 control, text
    read_set $C 0 4096 $D/qmem_reconq8_text                              # D2 control, text
    read_set $C 0 4096 $D/qmem_reconq32_text                             # D2 graded known positive, text
    python3 scripts/qmem/round2_report.py --build $O --d4 $O/d4 --json $O/round2_report.json
    ;;
  *) echo "round2: phase must be smoke, build or read"; exit 2 ;;
esac
echo "=== HEALTH (lines in this log; each must be 0) ==="
echo "exceeds: $(grep -a -c 'exceeds --decoder_max_length' "$R/expQ/qmem/round2_${SLURM_JOB_ID}.out")"
echo "Error 802: $(grep -a -c 'Error 802' "$R/expQ/qmem/round2_${SLURM_JOB_ID}.out")"
echo "=== EXIT CODE $RC ==="; exit $RC
