#!/bin/bash
set -euo pipefail

# Submit production SHAP leads, one Slurm job per lead, throttled against this user's total
# queued/running jobs. Chaos (3 GPUs, no queue) and the DGX (freetier: 8 jobs/user) each take half of
# the computed leads by default, so the same command on both machines never overlaps.
#
# Usage (repo root, gustnow-next active):
#   slurm/run_shap_production.sh machine=chaos            # Chaos half (11 leads)
#   slurm/run_shap_production.sh machine=dgx              # DGX half (10 leads)
#   slurm/run_shap_production.sh machine=chaos 270 285    # explicit lead minutes, no split
#   slurm/run_shap_production.sh status                   # writes results/shap_production/status.csv
#
# Overrides: MAX_PARALLEL=2, POLL_SECONDS=60, DRY_RUN=1 (print only), FORCE_MACHINE=1 (skip host
# check), SHAP_EXTRA_ARGS="--max-chunks 1" (smoke test).

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
RUNNER=scripts/10_shap_production.py

# Use the active environment's python, not whatever `python` is first on PATH (tmux login shells can
# put the conda base python first). Jobs inherit this PATH. The orchestrator's own python calls are
# single-threaded: OpenBLAS sizing buffers for every login-node core can exceed the login memory limit.
if [[ -z "${CONDA_PREFIX:-}" || ! -x "${CONDA_PREFIX}/bin/python" ]]; then
    echo "ERROR: activate gustnow-next first" >&2
    exit 2
fi
export PATH="${CONDA_PREFIX}/bin:${PATH}"
py() { OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${CONDA_PREFIX}/bin/python" "$@"; }

MACHINE="${1:-}"
MACHINE="${MACHINE#machine=}"
shift || true

if [[ "${MACHINE}" == status ]]; then
    py "${RUNNER}" --status
    exit
fi

case "${MACHINE}" in
    chaos) DEFAULT_MAX_PARALLEL=3 ;;
    dgx)   DEFAULT_MAX_PARALLEL=8 ;;
    *) echo "usage: $0 machine={chaos,dgx} [lead minutes...] | status" >&2; exit 2 ;;
esac
MAX_PARALLEL="${MAX_PARALLEL:-${DEFAULT_MAX_PARALLEL}}"
POLL_SECONDS="${POLL_SECONDS:-30}"
DRY_RUN="${DRY_RUN:-0}"
SLURM_SCRIPT="slurm/shap_production_${MACHINE}.slurm"

HOST="$(hostname -s)"
HOST_LC="${HOST,,}"
if [[ "${FORCE_MACHINE:-0}" != 1 && "${HOST_LC}" != "${MACHINE}"* ]]; then
    echo "ERROR: machine=${MACHINE} but this host is ${HOST} (FORCE_MACHINE=1 to override)" >&2
    exit 2
fi
py -c "import gustnow, tabpfn, shapiq" || { echo "ERROR: gustnow, tabpfn or shapiq failed to import with ${CONDA_PREFIX}/bin/python" >&2; exit 2; }

if [[ $# -gt 0 ]]; then
    LEADS=("$@")
else
    read -r -a LEADS <<< "$(py "${RUNNER}" --split "${MACHINE}")"
fi

# Leads already complete on this machine (merged file validates) are skipped.
py "${RUNNER}" --status > /dev/null
COMPLETE=" $(awk -F, 'NR > 1 && $4 == "complete" {printf "%s ", $1}' results/shap_production/status.csv)"

mkdir -p slurm_logs
echo "Host: ${HOST}  machine=${MACHINE}  MAX_PARALLEL=${MAX_PARALLEL} (total jobs from squeue -u ${USER})"
echo "Leads (min): ${LEADS[*]}"

submitted=()
for LEAD in "${LEADS[@]}"; do
    if (( LEAD % 15 != 0 || LEAD < 15 || LEAD > 360 )); then
        echo "ERROR: lead ${LEAD} is not a production lead (15..360 every 15 min)" >&2
        exit 2
    fi
    STEP=$(( LEAD / 5 - 1 ))
    JOB_NAME="shapP_T$(printf '%03d' "${LEAD}")"
    if [[ "${COMPLETE}" == *" ${LEAD} "* ]]; then
        echo "T+${LEAD}: complete; skipping"
        continue
    fi
    if [[ -n "$(squeue -u "${USER}" -h -n "${JOB_NAME}" 2>/dev/null)" ]]; then
        echo "T+${LEAD}: ${JOB_NAME} already queued/running; skipping"
        continue
    fi
    if [[ "${DRY_RUN}" == 1 ]]; then
        echo "T+${LEAD}: would submit ${SLURM_SCRIPT} with SHAP_STEP=${STEP}"
        continue
    fi
    while [ "$(squeue -u "${USER}" -h | wc -l)" -ge "${MAX_PARALLEL}" ]; do
        echo "Reached MAX_PARALLEL=${MAX_PARALLEL} jobs. Waiting ${POLL_SECONDS}s..."
        sleep "${POLL_SECONDS}"
    done
    jid=$(SHAP_STEP="${STEP}" SHAP_MACHINE="${MACHINE}" sbatch --parsable \
        --job-name="${JOB_NAME}" \
        --output="slurm_logs/${JOB_NAME}-%j.out" \
        "${SLURM_SCRIPT}")
    submitted+=("${jid}")
    echo "T+${LEAD}: submitted ${JOB_NAME} job=${jid}"
    sleep 1
done

echo "=============================================="
echo "Submitted ${#submitted[@]} job(s) on ${MACHINE}."
echo "Progress: squeue -u ${USER}; $0 status"
echo "Logs: slurm_logs/shapP_T<lead>-<jobid>.out"
echo "=============================================="
