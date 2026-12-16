#!/usr/bin/env bash
#SBATCH --job-name=prompt-pilot
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=results/prompt_contrasts_v1/slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export HF_HOME="$PWD/.hf-cache"
stage=${1:?expected a pilot stage}
root=results/prompt_contrasts_v1
lock="$stage"
if [[ "$stage" == generate ]]; then lock="generate-${SLURM_ARRAY_TASK_ID:?}"; fi
if [[ "$stage" == calibrate || "$stage" == score ]]; then lock=judge; fi
exec 9>"$root/$lock.lock"
flock -n 9 || { echo "Another task is writing $lock"; exit 1; }
case "$stage" in
    smoke|extract|merge)
        python -u -m src.prompt_pilot "$stage"
        ;;
    generate)
        strengths=(1 2 5)
        python -u -m src.prompt_pilot generate --magnitude "${strengths[SLURM_ARRAY_TASK_ID]}"
        ;;
    calibrate|score)
        python -u -m src.prompt_pilot_eval "$stage"
        if [[ "$stage" == score ]]; then python -u -m src.prompt_pilot_eval report; fi
        ;;
    *) echo "Unknown stage: $stage"; exit 2 ;;
esac
