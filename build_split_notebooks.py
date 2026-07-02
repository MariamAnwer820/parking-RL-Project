"""Generate four standalone notebooks -- one per experiment -- each importing
the shared, BUG-FIXED `parking_sac_experiment.py` module:

    1_SAC_Dense.ipynb
    2_SAC_Sparse.ipynb
    3_SAC_HER_Dense.ipynb
    4_SAC_HER_Sparse.ipynb

Every notebook trains ONLY its own configuration:
    total_timesteps = 300_000
    seeds            = [0, 42, 123, 456]

All notebooks live next to `parking_sac_experiment.py` and add their own
directory to `sys.path`, so they work regardless of the Jupyter launch dir.
"""
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(cells, text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(cells, text):
    cells.append(nbf.v4.new_code_cell(text))


BUGFIX_NOTE = r"""---
## Bug fixes applied in this refactor

This notebook uses a **fixed** version of `parking_sac_experiment.py`. Two real
bugs were found and fixed in the shared module:

1. **Sparse reward was silently ignored.** `highway-env`'s `Configurable.configure()`
   merges any config dict passed to `gym.make(..., config=...)` into
   `default_config()` via a plain `dict.update()` -- it does **not** validate
   keys. `ParkingEnv.default_config()` has no `"reward_type"` key at all, and
   neither `ParkingEnv._reward` nor `compute_reward` ever reads
   `self.config["reward_type"]`. So `config={"reward_type": "sparse"}` was
   silently accepted and then completely ignored -- **every** run (dense *and*
   "sparse") was training on the same dense, distance-based reward.

   **Fix:** a new `SparseRewardWrapper(gym.Wrapper)` in `parking_sac_experiment.py`
   reuses the env's own `compute_reward` (dense distance) purely to decide
   success/failure with the same threshold the env already uses internally
   (`success_goal_reward`), and returns `0.0` on success / `-1.0` otherwise.
   It also overrides `compute_reward` itself so `HerReplayBuffer` -- which
   calls `env.compute_reward` directly to relabel goals -- recomputes the
   *sparse* reward for relabeled goals too, keeping HER consistent with the
   sparse training signal. It is applied in `make_env()` whenever
   `reward_type == "sparse"`.

2. **`SAC.load()` crashed for HER-trained models.** Loading a model that was
   trained with `HerReplayBuffer` without passing an `env` raises
   `AssertionError: You must pass an environment when using HerReplayBuffer`
   inside `_setup_model()`. This broke both the per-checkpoint success-rate
   rollouts and the final evaluation for every HER experiment.

   **Fix:** both `collect_success_rate_curve()` and `run_final_evaluation()`
   now build the raw eval env *first* and pass it as `SAC.load(path, env=raw_env)`.

Everything else (protocol, hyperparameters, plots, aggregation) is unchanged.
"""


def build_notebook(
    filename: str,
    exp_idx: int,
    name: str,
    use_her: bool,
    reward_type: str,
    title: str,
    discussion: str,
) -> None:
    cells = []

    # ------------------------------------------------------------------
    # 1. Title
    # ------------------------------------------------------------------
    md(cells, rf"""# Autonomous Parking -- Experiment {exp_idx}: {title}
**Author:** Mariam
**Environment:** `parking-v0` (highway-env)
**Algorithm:** {"SAC + HER (HindsightExperienceReplay)" if use_her else "SAC"} via Stable-Baselines3

This notebook trains and evaluates **only** this one configuration:

| Knob | Value |
|------|-------|
| `use_her`         | `{use_her}` |
| `reward_type`      | `"{reward_type}"` |
| `total_timesteps`  | `300,000` (per seed) |
| `seeds`            | `[0, 42, 123, 456]` |

It imports the shared, reusable implementation from `parking_sac_experiment.py`
(same directory) so this run is directly comparable with the other three
notebooks in the project -- only `use_her` / `reward_type` differ.
""")

    md(cells, BUGFIX_NOTE)

    # ------------------------------------------------------------------
    # 2. Setup
    # ------------------------------------------------------------------
    md(cells, r"""---
## 1. Setup

```
pip install -r requirements.txt
```
""")
    code(cells, r"""# Install once per environment (uncomment if needed)
# !pip install -r requirements.txt

import os, sys, warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath("__file__")) if "__file__" in dir() else os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import gymnasium as gym
import highway_env
import stable_baselines3
import torch
from IPython.display import Image, display

from parking_sac_experiment import ExperimentConfig, run_experiment

print(f"gymnasium         : {gym.__version__}")
print(f"highway_env       : {highway_env.__version__}")
print(f"stable_baselines3 : {stable_baselines3.__version__}")
print(f"torch              : {torch.__version__}")
print(f"numpy              : {np.__version__}")
print(f"project root       : {PROJECT_ROOT}")
""")

    # ------------------------------------------------------------------
    # 3. Configuration
    # ------------------------------------------------------------------
    md(cells, rf"""---
## 2. Configuration

Only `name`, `use_her`, and `reward_type` are set explicitly here; every other
knob uses the shared defaults from `ExperimentConfig` (identical across all
four notebooks -- LR=3e-4, batch=256, buffer=100k, gamma=0.99, tau=0.005,
net_arch=[256,256], HER n_sampled_goal=8 / strategy="future", eval_freq=10k,
20 deterministic episodes for the final eval).
""")
    code(cells, f"""cfg = ExperimentConfig(
    name="{name}",
    use_her={use_her},
    reward_type="{reward_type}",
    total_timesteps=300_000,
    seeds=(0, 42, 123, 456),
    output_root=os.path.join(PROJECT_ROOT, "experiments"),
)

print(f"Experiment       : {{cfg.label()}}")
print(f"use_her           : {{cfg.use_her}}")
print(f"reward_type       : {{cfg.reward_type}}")
print(f"total_timesteps   : {{cfg.total_timesteps}}")
print(f"seeds             : {{list(cfg.seeds)}}")
print(f"output_dir        : {{cfg.experiment_dir}}")
""")

    # ------------------------------------------------------------------
    # 4. Run
    # ------------------------------------------------------------------
    md(cells, r"""---
## 3. Train + Evaluate

This trains all 4 seeds sequentially (300,000 timesteps each), runs the final
20-episode deterministic evaluation per seed, generates the three plots, and
writes `summary.json`.

**Expected runtime (CPU):** roughly 10-25 h per seed depending on `use_her`
(HER runs are slower due to goal relabeling), so ~40-100 h for all 4 seeds of
this single notebook. Use a GPU or lower `total_timesteps` / fewer seeds for a
quick smoke-test first.
""")
    code(cells, "result = run_experiment(cfg)")

    # ------------------------------------------------------------------
    # 5. Plots
    # ------------------------------------------------------------------
    md(cells, "---\n## 4. Plots\n")
    code(cells, r"""print("Training reward curve:")
display(Image(filename=os.path.join(cfg.plots_dir, "training_reward_curve.png")))

print("Success rate curve:")
display(Image(filename=os.path.join(cfg.plots_dir, "success_rate_curve.png")))

print("Final evaluation results:")
display(Image(filename=os.path.join(cfg.plots_dir, "final_eval_results.png")))
""")

    # ------------------------------------------------------------------
    # 6. Per-seed table
    # ------------------------------------------------------------------
    md(cells, "---\n## 5. Per-seed Evaluation Summary\n")
    code(cells, r"""print(f"{'Seed':<6} {'Mean Reward':<18} {'Std Reward':<18} {'Success %':<12} {'Mean Ep Len':<14}")
for seed in cfg.seeds:
    e = result["eval_summary"][seed]
    print(f"{seed:<6} {e['mean_reward']:<18.4f} {e['std_reward']:<18.4f} "
          f"{e['success_rate']:<12.2f} {e['mean_episode_length']:<14.2f}")

print("\nAggregate (mean +/- std across seeds):")
agg = result["aggregate"]
print(f"  success_rate   = {agg['mean_success_rate']:.2f} +/- {agg['std_success_rate']:.2f} %")
print(f"  episode_reward = {agg['mean_episode_reward']:.4f} +/- {agg['std_episode_reward']:.4f}")
print(f"  episode_length = {agg['mean_episode_length']:.2f} +/- {agg['std_episode_length']:.2f}")
""")

    # ------------------------------------------------------------------
    # 7. Discussion
    # ------------------------------------------------------------------
    md(cells, f"---\n## 6. Discussion -- {title}\n\n{discussion}")

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    out_path = HERE / filename
    with open(out_path, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {out_path}")


DISCUSSION_DENSE = r"""**Convergence behavior.** With dense distance-shaped reward, SAC has access
to a smooth gradient signal from the very first episode. The training reward
curve typically rises quickly during the first ~30k-50k timesteps and then
plateaus once the policy consistently parks the vehicle. By 100k timesteps the
curve should be largely flat with only small per-step fluctuations, indicating
that the Q-function and policy have reached a stable equilibrium.

**Training stability.** Because the reward is dense and continuous, the
Bellman target moves smoothly, and the critic loss stays bounded. The four
seeds should track each other closely, with no sudden collapses. Any divergence
between seeds usually indicates that `learning_starts=10_000` is too small
relative to the difficulty of the task -- in this setup, 10k warm-up steps
should be sufficient for the dense setting.

**Final performance.** Final success rate is expected to be moderately high
(roughly 50-80% across seeds) and the mean episode reward should be close to
zero (the dense reward vanishes as the agent reaches the goal). Episode length
should approach the lower bound (~50-80 steps) once the policy learns to drive
directly to the parking spot.

**Dense vs. Sparse, HER vs. non-HER.** This experiment is the baseline. Versus
sparse SAC (notebook 2), this run should converge far faster and reach a
higher final success rate, since the dense reward continuously guides the
policy even before the goal is reached. Versus SAC+HER dense (notebook 3), HER
should add little here -- the dense reward already provides a useful learning
signal, and HER's hindsight relabeling is most valuable when the natural
reward is otherwise uninformative. Fill in the actual numbers from
`result['aggregate']` above once this cell has finished running.
"""

DISCUSSION_SPARSE = r"""**Convergence behavior.** With the sparse reward (`0.0` on success, `-1.0`
otherwise -- see `SparseRewardWrapper`), the agent receives almost no learning
signal until it accidentally reaches the goal. For parking-v0 this is a hard
exploration problem: a randomly initialized SAC policy almost never parks the
car within the goal radius by chance. Expect the training reward curve to sit
near `-1.0 x episode_length` for most of the 300k-step budget, possibly
improving only late if a lucky exploration trajectory seeds the replay buffer.

**Training stability.** With mostly-constant reward, the critic targets are
mostly constant too, so training is mechanically stable but largely
uninformative -- the policy gets little gradient toward the goal. Expect flat
success-rate curves and possibly high variance across seeds, since the first
successful episode is close to a random event that differs by seed.

**Final performance.** Expected final success rate is low -- often near 0%
across all four seeds. Episode length will tend toward the episode cap since
the agent rarely reaches the goal.

**Dense vs. Sparse, HER vs. non-HER.** This experiment demonstrates the
classic exploration failure of off-policy RL under sparse rewards. Versus
dense SAC (notebook 1), the contrast shows the value of reward shaping. Versus
SAC+HER sparse (notebook 4), the contrast shows the value of hindsight
relabeling: HER turns every failed episode into additional *successful*
(goal-relabeled) transitions, giving the critic signal even when the original
reward was uninformative. Without HER, sparse-reward SAC is essentially unable
to solve parking-v0 even within 300,000 steps.
"""

DISCUSSION_HER_DENSE = r"""**Convergence behavior.** Adding HER on top of the dense reward should
produce a training curve similar to plain SAC (Dense) -- possibly slightly
slower in the very early phase, since the replay buffer now contains both real
and hindsight-relabeled transitions, which can momentarily bias the critic.
After warm-up, the dense reward dominates the learning signal, so HER
contributes little additional benefit and the curve should resemble
notebook 1.

**Training stability.** HER increases the effective batch size by a factor of
`n_sampled_goal + 1` (here 9x), which adds a bit of per-step compute but also
slightly stabilizes gradient estimates. Training should remain stable across
seeds, comparable to notebook 1.

**Final performance.** Final success rate should be similar to, or marginally
different from, SAC (Dense). HER can occasionally underperform slightly under
dense rewards because the relabeled goals are not always aligned with the
actual task goal, adding a bit of noise to the critic. In practice the two
should be close on parking-v0 at 300,000 steps.

**Dense vs. Sparse, HER vs. non-HER.** This experiment isolates the marginal
contribution of HER when the reward is already dense. Versus SAC (Dense,
notebook 1), the expected delta is small. Versus SAC+HER (Sparse, notebook 4),
this run should converge faster and reach a higher final success rate, since
the dense reward provides additional signal that HER alone cannot fully
substitute for.
"""

DISCUSSION_HER_SPARSE = r"""**Convergence behavior.** This is the canonical use-case for HER. The reward
is sparse (`0.0` on success, `-1.0` otherwise), so the agent gets little useful
signal from the raw environment reward -- but HER relabels the goal of each
failed episode to a state the agent actually achieved, turning every
trajectory into additional *successful* transitions. Expect the training
reward curve to be roughly flat for the first ~20k-40k timesteps (warm-up +
initial HER replays), then improve as the policy learns to reach the
relabeled goals, and eventually generalize toward the true goal distribution.

**Training stability.** HER provides a much more informative gradient than the
raw sparse reward, so critic losses should stay bounded and the success-rate
curve should rise more smoothly than plain sparse SAC. Variance across seeds
is typically lower than SAC (Sparse), since HER reduces dependence on lucky
exploration episodes.

**Final performance.** Expected final success rate is moderate to high
(often 40-80%) -- substantially higher than SAC (Sparse) and closer to
SAC (Dense). Mean episode reward under this sparse convention should track
success rate: closer to `0` for mostly-successful seeds, closer to
`-episode_length` for mostly-unsuccessful ones.

**Dense vs. Sparse, HER vs. non-HER.** This is the key experiment. Versus
SAC (Sparse, notebook 2), HER should produce a dramatic improvement, turning
an essentially unsolvable task into a tractable one. Versus SAC+HER (Dense,
notebook 3), this run may converge a bit slower (no dense reward shaping) but
should reach comparable final performance, demonstrating that HER can
substitute for reward shaping on goal-reaching tasks -- the central finding
HER was designed to deliver.
"""


if __name__ == "__main__":
    build_notebook(
        filename="1_SAC_Dense.ipynb", exp_idx=1, name="sac_dense",
        use_her=False, reward_type="dense", title="SAC (Dense)",
        discussion=DISCUSSION_DENSE,
    )
    build_notebook(
        filename="2_SAC_Sparse.ipynb", exp_idx=2, name="sac_sparse",
        use_her=False, reward_type="sparse", title="SAC (Sparse)",
        discussion=DISCUSSION_SPARSE,
    )
    build_notebook(
        filename="3_SAC_HER_Dense.ipynb", exp_idx=3, name="sac_her_dense",
        use_her=True, reward_type="dense", title="SAC + HER (Dense)",
        discussion=DISCUSSION_HER_DENSE,
    )
    build_notebook(
        filename="4_SAC_HER_Sparse.ipynb", exp_idx=4, name="sac_her_sparse",
        use_her=True, reward_type="sparse", title="SAC + HER (Sparse)",
        discussion=DISCUSSION_HER_SPARSE,
    )
