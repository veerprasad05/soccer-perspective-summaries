#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export HF_HOME="$PWD/.hf-cache"
stage=${1:?}
root=${2:?}
index=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$root/done"
marker="$root/done/$stage-$index"
exec 9>"$marker.lock"
flock 9
if [[ ! -e "$marker" ]]; then
    module=src.final_study
    if [[ "$stage" == score-dev || "$stage" == score-test ]]; then
        module=src.retry_stance_score
    fi
    python -u -m "$module" "$stage" --root "$root" --index "$index"
    touch "$marker"
fi
