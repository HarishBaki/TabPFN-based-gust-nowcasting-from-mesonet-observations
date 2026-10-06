#!/bin/bash
#SBATCH --job-name=shap-prod
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/shap-prod-%j.out

# One production SHAP lead on Chaos. Submit through slurm/run_shap_production.sh from the repo root
# with gustnow-next active; this job inherits that python and SHAP_STEP.
set -euo pipefail
: "${SHAP_STEP:?SHAP_STEP must be set}"

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
python -c "import gustnow, tabpfn, shapiq" || { echo "gustnow-next is not active" >&2; exit 2; }
python scripts/10_shap_production.py --steps "$SHAP_STEP" ${SHAP_EXTRA_ARGS:-}
