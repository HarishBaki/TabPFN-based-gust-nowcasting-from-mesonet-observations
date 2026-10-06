#!/bin/bash
#SBATCH --propagate=NONE
#SBATCH --job-name=shap-prod
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/shap-prod-%j.out

# One production SHAP lead on the DGX (default freetier QOS: 8 jobs/GPUs per user). Submit through
# slurm/run_shap_production.sh from the repo root with gustnow-next active; this job inherits that
# python and SHAP_STEP.
set -euo pipefail
: "${SHAP_STEP:?SHAP_STEP must be set}"

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
python -c "import gustnow, tabpfn, shapiq" || { echo "gustnow-next is not active" >&2; exit 2; }
python scripts/10_shap_production.py --steps "$SHAP_STEP" ${SHAP_EXTRA_ARGS:-}
