#!/bin/bash
#SBATCH --job-name=shap-sample
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=18:00:00

set -euo pipefail

REPO=/media/harish/Samsung_2TB/ResearchOS/Projects/Active/Wind-gust-nowcasting-from-station-observations-and-TabPFN/git_repos/TabPFN-based-gust-nowcasting-from-mesonet-observations
PYTHON=/home/harish/miniforge3/envs/gustnow-next/bin/python

cd "$REPO"
export PYTHONUNBUFFERED=1
"$PYTHON" scripts/08_shap_sample_sensitivity.py --steps "$SHAP_STEP"
