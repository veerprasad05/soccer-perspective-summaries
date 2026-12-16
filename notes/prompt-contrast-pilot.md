# Prompt-contrast pilot on Insomnia

Run from the existing checkout after pushing the commit from your workstation.

```bash
cd /insomnia001/depts/edu/users/vsp2117/soccer-perspective-summaries
git switch experiment/concise-steering
git pull --ff-only origin experiment/concise-steering
source .venv/bin/activate
python -m unittest discover -s tests -q
bash jobs/submit-prompt-pilot.sh
squeue -u "$USER"
```

The submitter prints four Slurm IDs. It uses the repo's established edu/short A6000 allocation and shared scratch model cache. Each GPU worker loads one pinned model. Smoke uses two training records. Full extraction reads 200 training records at three layers. Array tasks 0, 1, 2 apply strengths 1, 2, 5 at layer 20 and write separate resumable shards. The CPU merge validates the 600 rows. The 15 IDs are frozen by the prepare stage. The GPU stages use the pre-existing private processed records, full summary vectors and metadata, train and dev A6000 open-neutral baselines, direct concise dev outputs, and the full A6000 layer-20 sweep under results/. Git omits these artifacts. If preflight reports a missing file, copy that exact saved artifact from the existing experiment.

## Human review and scoring

The submitter creates `results/prompt_contrasts_v1/human.csv` before the GPU work starts. Have the reader fill in the exact favored team name or `neither`, supporter voice (0 detached, 1 faint, 2 clear, 3 sustained), and the phrase supporting the judgment. Keep the original row order. The saved human ratings survive repeat submissions.

Run Luna calibration on a CPU node. Export your existing API key in the submission environment. If needed, enter it with `read -rs -p 'OpenAI API key: ' OPENAI_API_KEY; export OPENAI_API_KEY; echo`. Check cluster access to the API if the job reports a connection failure.

```bash
p=results/prompt_contrasts_v1
sbatch -A edu -p short --cpus-per-task=1 --mem=4G -t 00:30:00 jobs/prompt-pilot.sbatch calibrate
```

After calibration finishes and the sheet is filled, compare human and Luna ratings. Inspect disagreements, especially on the losing side. If the reader systematically sees a different team, resolve the rubric before interpreting the full grid. Any rubric change needs a new rubric version and a fresh ratings file.

```bash
python -m src.prompt_pilot_eval compare
```

After the merge job succeeds, validate all 600 requests without spending API credit, then submit CPU scoring and reporting. This resumes the same ratings file and caches identical blinded requests. Scoring takes one API request per unique combination of facts, text and rubric that still needs a judgment.

```bash
python -m src.prompt_pilot_eval score --dry-run
sbatch -A edu -p short --cpus-per-task=1 --mem=4G -t 04:00:00 jobs/prompt-pilot.sbatch score
```

Inspect `contrasts.csv` first, using `primary=True` for magnitude 2. Positive differences mean more movement toward the intended club than the comparator. Each 95% interval resamples 15 matched fixtures. `effects.csv` and `stance.svg` show the three magnitudes. The random line uses the sign of the A-minus-B intervention. The B-minus-neutral comparison in contrasts.csv uses the corresponding positive random perturbations. `conditions.csv` includes the three direct-prompt controls. `outputs.csv` has individual summaries, outcomes, voice, stance, fluency, and limited score/winner checks. Inspect rows marked review against the input record in merged.jsonl, including draws. A missing rule match is inconclusive. Copy the result directory back from scratch for analysis.

## Monitor and retry

Inspect `sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode` and `$p/slurm-*.out`. For a failed generation shard, repeat its array index after diagnosing the first error. For example, if only index 1 failed and the other two succeeded:

```bash
retry=$(sbatch --parsable -A edu -p short --gres=gpu:A6000:1 -t 01:00:00 --array=1 jobs/prompt-pilot.sbatch generate)
sbatch -A edu -p short --cpus-per-task=1 --mem=4G -t 00:20:00 --dependency="afterok:${retry%%;*}" jobs/prompt-pilot.sbatch merge
```

An earlier merge waiting on a failed array may show DependencyNeverSatisfied. Cancel that obsolete pending job using its specific ID. Failed or timed-out API scoring resumes with the same score submission command. The experiment uses development matches for diagnosis. A later run at another layer requires its own matching completed-summary and random controls.

For a diagnostic follow-up on an allocated A6000, the prompt runner also accepts a development ID list, layer, contrast and signed multipliers. For example:

```bash
srun -A edu -p short --gres=gpu:A6000:1 --mem=64G --cpus-per-task=4 -t 01:00:00 env HF_HOME="$PWD/.hf-cache" .venv/bin/python -m src.prompt_pilot generate --match-ids results/prompt_contrasts_v1/ids.json --layer 12 --contrast A_minus_B --coefficients=-2,2
```

Follow-up outputs use separate files keyed by their configuration. The fixed layer-20 merge only reads the original pilot shards.
