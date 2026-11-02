#!/bin/bash
#SBATCH --propagate=NONE
#SBATCH --job-name=gust-pred
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=5-00:00:00
#SBATCH --output=slurm_logs/gust-pred-%x-%j.out

# One forecast run (scripts/05_train_predict.py) on the DGX: setup PRED_CASE on test set PRED_TEST.
# Submit from the repo root with gustnow-next active (the job inherits that python), e.g.
#   for t in test_2023_gust5_sep12h test_2023_gust10_sep12h test_2023_gust14_sep12h; do
#     for c in hrrr nysm hybrid; do
#       PRED_CASE=$c PRED_TEST=$t sbatch -J "$c-$t" slurm/predict_dgx.slurm; done; done
# Optional PRED_EXTRA_ARGS is passed through, e.g. PRED_EXTRA_ARGS=--keep-distribution for case studies.
# Set the variables inline: on the DGX, `--export=ALL,VAR=...` leaves jobs held with
# "user env retrieval failed".
set -euo pipefail
: "${PRED_CASE:?PRED_CASE must be set}"
: "${PRED_TEST:?PRED_TEST must be set}"

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
python -c "import gustnow, tabpfn" || { echo "gustnow-next is not active" >&2; exit 2; }
python scripts/05_train_predict.py --case "$PRED_CASE" --test "$PRED_TEST" ${PRED_EXTRA_ARGS:-}
