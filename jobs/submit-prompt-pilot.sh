#!/usr/bin/env bash
# Run from the project root on Insomnia.
set -euo pipefail
root=results/prompt_contrasts_v1
mkdir -p "$root"
.venv/bin/python -m src.prompt_pilot prepare
.venv/bin/python -m src.prompt_pilot_eval sheet
common=(--parsable -A edu -p short)
gpu=(--gres=gpu:A6000:1)
job=jobs/prompt-pilot.sbatch
smoke=$(sbatch "${common[@]}" "${gpu[@]}" -t 00:30:00 "$job" smoke)
echo "Smoke $smoke"
extract=$(sbatch "${common[@]}" "${gpu[@]}" -t 02:00:00 --dependency="afterok:${smoke%%;*}" "$job" extract)
echo "Extract $extract"
array=$(sbatch "${common[@]}" "${gpu[@]}" -t 01:00:00 --array=0-2%2 --dependency="afterok:${extract%%;*}" "$job" generate)
echo "Generate $array"
merge=$(sbatch "${common[@]}" --mem=4G --cpus-per-task=1 -t 00:20:00 --dependency="afterok:${array%%;*}" "$job" merge)
echo "Merge $merge"
