# Queue the final soccer steering study

Use the same Insomnia checkout, A6000 cache, Python environment and private data as the scored pilot. The final pipeline uses its own output directory, `results/final_study_v1/`. Run after the workstation commit has been pushed.

```bash
cd /insomnia001/depts/edu/users/vsp2117/soccer-perspective-summaries
git switch experiment/concise-steering
git pull --ff-only origin experiment/concise-steering
source .venv/bin/activate
python -m unittest discover -s tests -q
bash jobs/submit-final-study.sh --dry-run
```

The dry run checks the pinned source and vector checksums, scans existing artifacts, and prints the missing generation count and the upper bound on billable judge requests. It can import complete rows from partial prompt follow-up shards and both `controls-l*.jsonl` files. Let any previously submitted layer jobs finish first to maximize reuse. Supply `OPENAI_API_KEY` in the submission environment. If needed, enter it privately:

```bash
read -rs -p 'OpenAI API key: ' OPENAI_API_KEY
export OPENAI_API_KEY
echo
bash jobs/submit-final-study.sh
squeue -u "$USER"
```

One command queues smoke, development generation, merge, scoring, selection, test preparation, held-out generation, merge, scoring and reporting. The launcher records the Slurm IDs and parent jobs in `jobs.json`. GPU arrays run at most two fixtures concurrently. CPU judge arrays run at most four. Completed generations and validated API responses are checkpointed on scratch. If Luna returns an invalid stance rating, the score worker resumes from cache up to twice within the allocation, using the same request and rubric. A third rejection leaves the shard incomplete and surfaces the traceback. After a timeout or transient API failure, inspect the corresponding `slurm-*.out` log and rerun the same submission command. Completed tasks have markers under `done/`. Active tasks keep their original jobs; failed array elements can resume individually. Keep the working checkout at the same commit while the queue runs.

## What gets evaluated

- The main grid has 5,600 development rows across 50 fixtures. Direct fan and balanced baselines use the archived concise prompts. The main steering curves use the open neutral prompt. All three layers use the layer's completed-summary vector norm, three magnitudes and three random seeds. Team A corresponds to negative stance. Positive A−B alpha targets A. Positive B−neutral alpha targets B.
- The 270 additional rows cover 15 pilot fixtures. At layer 20, strength 2, apply each club-minus-neutral direction to the exact balanced wording used in extraction. Compare with the open prompt by paired differences in movement. For the cancellation diagnostic, steer the two direct supporter prompts toward the opposing club using each A−B method. All diagnostic prompt baselines are regenerated on A6000. The remaining directed effect uses the matched balanced baseline for that fixture. A remaining-effect interval contained within ±0.5 stance points supports cancellation when the original directed effect is established.
- For each distinct fixture and summary, Luna rates allegiance, supporter voice, emotion, uncertainty and fluency under the calibrated pilot rubric. A separate blinded request extracts goals in club order and the claimed result. Software compares them with the source record. An unambiguous score can establish the result. Conflicting claims count as contradictions. Omitted and unresolved claims count as failures for selection. Thirty additional seeded summaries receive a claim-level audit against the BBC record. Each cache record includes the request hash, returned model, response ID and usage. The pre-deduplication bound is 13,730 requests including test and audit. Exact pilot stance judgments are reused. Scoring can take longer than generation.
- The frozen selection uses only development results. Both signs must move toward their target, and the two-sign mean learned advantage over matched random controls must be positive. Either sign may add at most one score/result failure and lose at most 0.5 mean fluency points relative to open neutral. Break ties by advantage, smaller magnitude, then lower layer. Each method that fails these criteria uses layer 20 at magnitude 1 as a prespecified reference. The test worker verifies the checksum of the selection and the scored development table before loading the 49 held-out fixtures.

## Review and outputs

The launcher creates `human/human.csv` before GPU generation starts. A reader can rate these 24 shuffled summaries while the queue runs. Fill the exact team name or `neither`, voice (0 detached to 3 sustained supporter voice), and supporting phrase. Preserve the original order. After development scoring, update the comparison using:

```bash
python -m src.final_study human
```

Find the new agreement results in `human/calibration.csv`. The earlier review of direct and unsteered summaries is in `results/prompt_contrasts_v1/calibration.csv`.

| Output under the final study directory | Use |
|---|---|
| `dev/direct.csv`, `dev/direct-paired-gap.csv` | Three prompt conditions, overall and by match outcome, with paired B−A gap |
| `dev/signed-steering.svg`, `dev/club-minus-neutral.svg` and their CSVs | Signed stance, fluency and score/result accuracy across strengths and layers; supporter voice in the club-minus-neutral panels |
| `dev/method-comparisons.csv`, `dev/selection-candidates.csv` | Matched extraction-method differences, random controls, quality criteria, match-bootstrap intervals |
| `dev/diagnostics.csv` | Effects of neutral wording, weakening of a directed prompt, equivalence and reversal |
| `dev/examples.csv`, `dev/opposing-identical.csv`, `claim-audit.jsonl` | Side-by-side source material, duplicate counts and supporting factual evidence |
| `selection.json`, `test/held-out.csv`, `test/direct.csv` | Frozen method settings, held-out effects and direct baseline recognition |
| Each split's `scored.jsonl` and `conditions.csv` | Full texts and scores, first team mentioned, first-person voice, fluency and factuality |

The wider historical layer-20 sweep, including ±0.5 and ±10, is supplementary and uses its original stance rubric. Its results are in `results/stance_judge_dev_concise_open_a6000_luna_v3.csv`. For the final write-up, use both direct summaries for Galatasaray–Arsenal alongside the BBC facts, annotate the differences yourself, and inspect at least one failed steering pair. Cite PASS for audience-tailored match reporting, Rimsky et al. for contrastive activation addition, and Stolfo et al. for instruction-token extraction. The course feedback asks the student to write the interpretation. Team-order robustness, event-valence probing, a second model and human-journalism transfer are future experiments.
