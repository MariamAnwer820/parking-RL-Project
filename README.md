# Autonomous Parking: Unified SAC + HER Benchmark

A single, self-contained, runnable project that benchmarks four
reinforcement-learning configurations on the `parking-v0` (highway-env)
task:

| # | Experiment        | `use_her` | `reward_type` | Notebook |
|---|-------------------|-----------|---------------|----------|
| 1 | SAC (Dense)       | `False`   | `"dense"`     | `1_SAC_Dense.ipynb` |
| 2 | SAC (Sparse)      | `False`   | `"sparse"`    | `2_SAC_Sparse.ipynb` |
| 3 | SAC + HER (Dense) | `True`    | `"dense"`     | `3_SAC_HER_Dense.ipynb` |
| 4 | SAC + HER (Sparse)| `True`    | `"sparse"`    | `4_SAC_HER_Sparse.ipynb` |

> **Two bugs were found and fixed in this pass -- see [§9](#9-bug-fixes) below
> before you trust old results.** In short: the `"sparse"` reward setting was
> silently ignored by `highway-env` (all runs were secretly dense), and
> `SAC.load()` crashed for every HER-trained model during evaluation.

All four experiments share **exactly the same** implementation; only two
configuration knobs differ between runs. This removes duplicated code,
makes maintenance easier, and ensures all experiments are comparable.

---

## 1. Project layout

```
parking-her-benchmark/
├── README.md                       ← this file
├── requirements.txt                ← Python dependencies
├── parking_sac_experiment.py       ← unified module (config + train + eval + plot + compare) -- FIXED, see §9
├── run_all_experiments.py          ← CLI entry-point: runs all 4 experiments end-to-end
├── build_split_notebooks.py        ← regenerates the 4 notebooks below from this module
├── 1_SAC_Dense.ipynb               ← Experiment 1 only: SAC, dense reward
├── 2_SAC_Sparse.ipynb              ← Experiment 2 only: SAC, sparse reward
├── 3_SAC_HER_Dense.ipynb           ← Experiment 3 only: SAC + HER, dense reward
├── 4_SAC_HER_Sparse.ipynb          ← Experiment 4 only: SAC + HER, sparse reward
└── experiments/                    ← created at runtime (models, plots, summaries)
```

Each notebook is self-contained end-to-end for its one experiment: it imports
`parking_sac_experiment.py`, builds its `ExperimentConfig` (300,000 timesteps,
seeds `[0, 42, 123, 456]`), trains all 4 seeds, evaluates, plots, and includes
a discussion section. Run whichever notebook(s) you need -- they don't depend
on each other. Regenerate all four at once with `python build_split_notebooks.py`.

After a full run, `experiments/` will contain:

```
experiments/
├── sac_dense/
│   ├── seed_0/{logs,eval_logs,models,checkpoints}/
│   ├── seed_42/...
│   ├── seed_123/...
│   ├── plots/{training_reward_curve,success_rate_curve,final_eval_results}.png
│   └── summary.json
├── sac_sparse/...
├── sac_her_dense/...
├── sac_her_sparse/...
├── comparison_table.csv            ← machine-readable summary
└── comparison_overview.png         ← side-by-side bar chart of all 4 experiments
```

---

## 2. Install

```bash
# Python 3.9+ recommended (tested on 3.10 / 3.11 / 3.12)
cd parking-her-benchmark
python -m venv .venv
source .venv/bin/activate             # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Quick sanity check:

```bash
python -c "import gymnasium, highway_env, stable_baselines3, torch; \
           print('gymnasium', gymnasium.__version__); \
           print('highway_env', highway_env.__version__); \
           print('sb3', stable_baselines3.__version__); \
           print('torch', torch.__version__)"
```

---

## 3. Run

### Option A — Run all four experiments from the command line

```bash
python run_all_experiments.py
```

This trains all four configurations (4 seeds × 300,000 timesteps each = 16 runs)
and writes the comparison table to:

- `experiments/comparison_table.csv`
- `experiments/comparison_overview.png`

Tunable flags:

```bash
# Smaller budget for a quick smoke-test
python run_all_experiments.py --total-timesteps 30000 --seeds 0 1

# Force re-training even if results already exist
python run_all_experiments.py --no-skip-existing

# Custom output location
python run_all_experiments.py --output-root /tmp/my_run
```

### Option B — Run a single experiment from the command line

```bash
# SAC + HER, sparse reward, 300k steps, default seeds
python parking_sac_experiment.py \
    --name sac_her_sparse --use-her --reward-type sparse \
    --total-timesteps 300000 --seeds 0 42 123 456

# SAC, dense reward (the baseline)
python parking_sac_experiment.py --name sac_dense --total-timesteps 300000
```

### Option C — Run from the notebook

```bash
jupyter notebook SAC_Unified_Experiments.ipynb
```

Then run all cells top-to-bottom. The notebook contains the full discussion
sections (convergence / stability / final performance / Dense-vs-Sparse &
HER-vs-non-HER observations for each experiment, plus a final comparison
covering all four contrasts and the research questions from the proposal).

---

## 4. Unified protocol (identical across all four experiments)

| Knob                      | Value                                   |
|---------------------------|-----------------------------------------|
| Algorithm                 | SAC (Stable-Baselines3)                 |
| Policy network            | `MultiInputPolicy`, `net_arch=[256,256]`|
| Training timesteps        | `300,000` per seed                       |
| Random seeds              | `[0, 42, 123, 456]`                       |
| `learning_rate`           | `3e-4`                                  |
| `batch_size`              | `256`                                   |
| `buffer_size`             | `100,000`                               |
| `gamma`                   | `0.99`                                  |
| `tau`                     | `0.005`                                 |
| `learning_starts`         | `10,000`                                |
| `train_freq` / `grad_steps`| `1` / `1`                              |
| `ent_coef`                | `"auto"` (SB3 default)                  |
| HER `n_sampled_goal`      | `8` (when `use_her=True`)               |
| HER `goal_selection_strategy` | `"future"` (when `use_her=True`)    |
| `eval_freq`               | `10,000`                                |
| Eval episodes (callback)  | `5`                                     |
| Eval episodes (final)     | `20` (deterministic)                    |
| Reward type               | highway-env native `config={"reward_type": "sparse"}` for sparse; default dense otherwise |

Plots generated (identical titles / axes / formatting for every experiment):

1. `training_reward_curve.png` — smoothed episode reward per seed over timesteps
2. `success_rate_curve.png`    — success rate (%) per seed at each eval checkpoint
3. `final_eval_results.png`    — per-seed final eval reward (± std) and success rate

Comparison outputs:

- `comparison_table.csv` — `experiment`, `mean_success_rate`, `std_success_rate`,
  `mean_episode_reward`, `std_episode_reward`, `mean_episode_length`,
  `std_episode_length`
- `comparison_overview.png` — side-by-side bar charts of all three metrics
  across the four experiments

---

## 5. Reproducibility

- Python, NumPy, and PyTorch (CPU + CUDA) are all seeded per run via
  `set_global_seed(seed)`.
- Training env is seeded with `SEED`; eval env is seeded with `SEED + 1_000_000`
  to guarantee non-overlapping episode seeds.
- Each seed gets its own directory tree (`seed_<SEED>/{logs,eval_logs,models,checkpoints}/`)
  so runs never overwrite each other.
- Per-experiment `summary.json` captures the full config + per-seed metrics
  for downstream analysis.

---

## 6. Expected runtime

On a single CPU (no GPU):

| Configuration       | ~Wall-clock per seed | Total (4 seeds) |
|---------------------|----------------------|-----------------|
| SAC (Dense)         | ~10–15 h             | ~40–60 h        |
| SAC (Sparse)        | ~10–15 h             | ~40–60 h        |
| SAC + HER (Dense)   | ~15–25 h             | ~60–100 h       |
| SAC + HER (Sparse)  | ~15–25 h             | ~60–100 h       |
| **All four**        |                      | **~9–12 days**  |

GPU (any CUDA-capable card) typically cuts these by 30–50 %, bringing a
full four-experiment sweep down to roughly 4–7 days. For a quick smoke-test
use `--total-timesteps 30000 --seeds 0 1`.

---

## 7. Notes on the refactor

This project supersedes four earlier notebooks that each had slightly
different hyperparameters, two divergent sparse-reward conventions, and a
few broken cells. The unified version:

- Uses **one** sparse-reward convention (highway-env native
  `config={"reward_type": "sparse"}`) everywhere.
- Pins **identical** SAC hyperparameters across all four experiments —
  only `use_her` and `reward_type` are allowed to vary.
- Fixes the `n_sampled_goal` comment bug (was documented as 4, actually 8).
- Repairs the broken list-comprehension syntax in the original HER plot
  cells (`her_means = ... for s in SEEDS]` was missing the leading `[`).
- Makes `ent_coef` explicit (was silently relying on the SB3 default).
- Standardises `SAC.load(..., env=raw_env)` usage across all evaluation
  code paths.
- Adds machine-readable CSV + JSON outputs in addition to the original
  stdout-only summary tables.

---

## 9. Bug fixes

Two real bugs were found while reviewing `parking_sac_experiment.py` and are
fixed in this version:

**1. The `"sparse"` reward setting was silently ignored.**
`highway-env`'s `Configurable.configure()` merges whatever dict you pass to
`gym.make("parking-v0", config=...)` into `default_config()` via a plain
`dict.update()` -- it does not validate keys. `ParkingEnv.default_config()`
has no `"reward_type"` entry, and neither `ParkingEnv._reward` nor
`compute_reward` ever reads `self.config["reward_type"]`. So
`config={"reward_type": "sparse"}` was accepted, stored, and then never
used -- every experiment, "sparse" ones included, trained on the same dense
weighted-distance reward. This matches the earlier finding (from the original
four-notebook version of this project) that `highway-env` silently drops
unrecognized config keys.

*Fix:* a new `SparseRewardWrapper(gym.Wrapper)` in `parking_sac_experiment.py`
computes success/failure using the env's own distance-based
`compute_reward` and the env's own `success_goal_reward` threshold, then
returns `0.0` on success / `-1.0` otherwise. `make_env()` applies it whenever
`reward_type == "sparse"`. It also overrides `compute_reward` itself so
`HerReplayBuffer` (which calls `env.compute_reward` directly to relabel
goals) recomputes the *sparse* reward for relabeled goals too.

**2. `SAC.load()` crashed for every HER-trained model during evaluation.**
Loading a model trained with `HerReplayBuffer` without passing an `env`
raises `AssertionError: You must pass an environment when using
HerReplayBuffer` inside `_setup_model()`. This broke both the per-checkpoint
success-rate rollouts (`collect_success_rate_curve`) and the final evaluation
(`run_final_evaluation`) for both HER experiments.

*Fix:* both functions now build the raw evaluation env first and call
`SAC.load(path, env=raw_env)`.

Both fixes were verified with short smoke-test runs (reduced timesteps/buffer)
confirming: (a) dense vs. sparse now produce visibly different per-step
rewards, and (b) `run_experiment()` completes end-to-end for HER configs
without the `AssertionError`.

---

## 10. License & citation

Code released under the MIT License. If you use this benchmark in academic
work, please cite:

> Mariam. *Autonomous Parking: Benchmarking Off-Policy Algorithms with HER.*
> 2025.

Algorithm references:

- Haarnoja et al. **Soft Actor-Critic: Off-Policy Maximum Entropy Deep
  Reinforcement Learning with a Stochastic Actor.** ICML 2018.
- Andrychowicz et al. **Hindsight Experience Replay.** NeurIPS 2017.
- Leurent. **highway-env: An Environment for Autonomous Driving Simulation.**
  2020. <https://github.com/eleurent/highway-env>
- Raffin et al. **Stable-Baselines3: Reliable Reinforcement Learning
  Implementations.** JMLR 2021.
