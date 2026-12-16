#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0:15:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/nested/test_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/nested/test_%j.out
source ~/.bashrc; cd /beegfs/scratch/user/hdejean/pisco
echo "FACTORS kind=unit_tests"
pixi run python -u scripts/nested/test_nested.py; RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
