#!/bin/bash
# One experiment on one GPU. Set the partition and any account flags for your cluster, e.g.
#   sbatch --partition=gpu scripts/run.slurm configs/gemma3_4b.yaml
#   sbatch --partition=gpu scripts/run.slurm configs/gemma3_4b.yaml --stages reliability,report
#SBATCH --job-name=truthworlds
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
uv sync --locked --all-extras
uv run truthworlds plan "$1"
uv run truthworlds run "$@"
