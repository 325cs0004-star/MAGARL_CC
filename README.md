# MAGARL: Failure-Resilient IoT Edge Resource Allocation over Mobile Gateways

Code to build the episodes, run the experiment and replay trained policies. Confidential: for the authors and reviewers only.

## Contents

| Path | What it is |
|---|---|
| `models/`, `env/`, `baselines/`, `data/`, `evaluation/`, `config.py` | the simulator, the policies, the episode dataset and the evaluation |
| `configs/default.yaml` | every setting of a run (nine policies, seeds 42 to 83) |
| `scripts/` | dataset build and check, experiment, checkpoint replay |
| `setup.sh`, `requirements.txt`, `run_all.sh` | installing and running |

## Set up

Python 3.9 or newer. A CPU is enough for the smoke run; use a GPU for the full experiment.

```bash
./setup.sh
```

It detects CUDA. `./setup.sh --cpu` skips the CUDA-specific install.

## Check that it runs

```bash
./run_all.sh --smoke-only
```

It builds the episodes, checks them and runs a short wiring test. Do not read the ordering of the smoke results.

## Run the experiment

```bash
.venv/bin/python scripts/run_experiment.py --workers 2 --device cuda --out-dir results
```

It trains and evaluates the nine policies on the same stored episodes for 42 seeds.

## Results

In `results/`:

- `summary.csv`: one row per policy. `test_*` columns are the main setting: MAGARL and its two ablations re-offer evicted tasks, and the six baselines run in their own adapted configurations without it. `prov_*` columns give every policy the re-offer. `tx40_*` and `tx90_*` are the 40- and 90-gateway transfer tests.
- `per_seed_results.csv` and `timeseries.csv`: the per-seed values and running series.
- `significance_vs_proposed.csv`: paired comparisons with MAGARL on the per-seed reward.
- `resolved_config.yaml`: the exact configuration of the run.
- `checkpoints/`: one side file per policy and seed, plus the trained weights of the learned policies.

## Replay saved policies

```bash
.venv/bin/python scripts/replay_checkpoints.py --checkpoints results/checkpoints --out-dir results_replay
```

A replay checks the hashes of the episode files. With episodes other than those of the training run, add `--ignore-dataset-check`.
