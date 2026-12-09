#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/eval_mnt_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longdoc/eval_mnt_%j.out
# Campaign longdoc, arm E: the shared eval launcher eval_mm_4b.sh with ONE change, the answer cap.
#   MNT=256 expmon launch --exp longdoc --stage E --env MNT=256 … scripts/longdoc/eval_mnt.sbatch <same args as eval_mm_4b.sh>
# Why: on LongDocURL the uncompressed decoder answers in full sentences and the shared 32-token cap cuts ~2/3 of its
# answers mid-sentence (jobs 191634 / 191635), so its score measures the cap, not the reading.
# How (since 2026-12-09): eval_mm_4b.sh reads the cap from env MNT itself (same output suffix `_mnt$MNT`, same
# `max_new_tokens=$MNT` FACTORS key as the copy-and-sed this wrapper used to make), so it now only checks MNT and
# calls the shared launcher; file names of the longdoc results are unchanged. md5s are still logged.
source ~/.bashrc
cd /beegfs/scratch/user/hdejean/pisco
[[ "${MNT:-}" =~ ^[0-9]+$ && "$MNT" != "32" ]] || { echo "eval_mnt: set env MNT to an integer other than 32 (32 = use eval_mm_4b.sh)"; exit 2; }
[[ -n "${STYLE:-}" && "$STYLE" != "brief" ]] && { echo "eval_mnt: STYLE=expand sets its own cap; refused"; exit 2; }
md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py pisco/model.py
export MNT
bash eval_mm_4b.sh "$@"
