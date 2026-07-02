"""
Unified SAC + HER experiment runner for the parking-v0 (highway-env) task.

One implementation supports four experiments via a single ExperimentConfig:

    1. SAC            (dense  reward)
    2. SAC            (sparse reward)
    3. SAC + HER      (dense  reward)
    4. SAC + HER      (sparse reward)

All four experiments share the *same* training budget, evaluation protocol,
plotting code and success-rate calculation. Only the configuration knobs
``use_her`` and ``reward_type`` (and the experiment name) change between runs.

Public API
----------
- ``ExperimentConfig``         : dataclass holding every tunable knob
- ``run_experiment(cfg)``      : train + evaluate + plot + dump JSON for one cfg
- ``plot_training_reward_curve``, ``plot_success_rate_curve``,
  ``plot_final_eval_results`` : individual plot helpers
- ``aggregate_eval``           : mean +/- std across seeds
- ``compare_experiments``      : build a comparison table from several results
- ``format_comparison_table``  : pretty-print the comparison table
- ``build_default_configs()``  : returns the four canonical ExperimentConfig objects
- ``run_all_experiments()``    : runs all four experiments end-to-end and prints
                                  the comparison table

CLI
---
Run a single experiment from the shell:

    python -m parking_sac_experiment --name sac_dense --total-timesteps 300000

Or run all four experiments and produce the comparison table:

    python -m parking_sac_experiment --all --output-root ./experiments

Author: Mariam (refactor)
"""

from __future__ import annotations

import json
import os
import random
import warnings
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

warnings.filterwarnings("ignore")

import gymnasium as gym
import highway_env  # noqa: F401  (registers parking-v0)
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


# =====================================================================
# Reproducibility helpers
# =====================================================================
def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_env(env, seed: int):
    """Reset and seed a Gymnasium env (including its action / observation spaces)."""
    env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(env, "observation_space"):
        env.observation_space.seed(seed)
    return env


# =====================================================================
# Sparse reward wrapper
# =====================================================================
class SparseRewardWrapper(gym.Wrapper):
    """Turns ParkingEnv's dense distance-based reward into a sparse,
    goal-conditioned {-1, 0} reward.

    IMPORTANT BUG FIX: ``highway-env``'s ``Configurable.configure()`` merges
    whatever config dict you pass into ``gym.make(..., config=...)`` with
    ``default_config()`` via a plain ``dict.update()`` -- it does **not**
    validate keys. ``ParkingEnv.default_config()`` has no ``"reward_type"``
    key at all, and neither ``ParkingEnv._reward`` nor ``compute_reward``
    ever reads ``self.config["reward_type"]``. So passing
    ``config={"reward_type": "sparse"}`` to ``gym.make("parking-v0", ...)``
    is silently accepted, stored in ``self.config``, and then completely
    ignored -- every run (dense *and* "sparse") trained on the same dense,
    weighted-p-norm distance reward. This is why the sparse-reward SAC and
    SAC+HER runs looked identical to their dense counterparts.

    This wrapper is the actual mechanism for sparse rewards: it reuses the
    environment's own ``compute_reward`` (dense distance) purely to decide
    success/failure with the *same* threshold the env already uses in
    ``_is_success`` (``success_goal_reward``), and returns ``0.0`` on
    success / ``-1.0`` otherwise. It also overrides ``compute_reward`` so
    that ``HerReplayBuffer`` (which calls ``env.compute_reward`` directly
    to relabel goals) recomputes the *sparse* reward for relabeled goals
    too, keeping HER consistent with the sparse training signal.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)

    def compute_reward(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: Any, p: float = 0.5
    ):
        base_env = self.env.unwrapped
        dense = base_env.compute_reward(achieved_goal, desired_goal, info, p)
        success_threshold = -base_env.config["success_goal_reward"]
        dense = np.asarray(dense)
        sparse = np.where(dense > success_threshold, 0.0, -1.0)
        return float(sparse) if sparse.ndim == 0 else sparse

    def step(self, action):
        obs, _reward, terminated, truncated, info = self.env.step(action)
        reward = self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info)
        return obs, reward, terminated, truncated, info


# =====================================================================
# Configuration
# =====================================================================
@dataclass
class ExperimentConfig:
    """All knobs for one experiment. Editing this dataclass is the ONLY way
    to change experiment behavior -- everything else in the module is shared.
    """

    # ── Experiment identity ──────────────────────────────────────────
    name: str = "sac_dense"
    use_her: bool = False
    reward_type: str = "dense"        # "dense" | "sparse"

    # ── Training budget (identical across all four experiments) ─────
    total_timesteps: int = 300_000
    seeds: tuple = (0, 42, 123, 456)

    # ── SAC hyperparameters (identical for every experiment) ────────
    learning_rate: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 100_000
    gamma: float = 0.99
    tau: float = 0.005
    learning_starts: int = 10_000
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: Any = "auto"            # SB3 default: auto-tuned temperature
    policy_kwargs: dict = field(
        default_factory=lambda: dict(net_arch=[256, 256])
    )

    # ── HER (only used when use_her=True) ───────────────────────────
    her_n_sampled_goal: int = 8
    her_goal_selection_strategy: str = "future"   # "future" | "final" | "episode"

    # ── Evaluation ──────────────────────────────────────────────────
    eval_freq: int = 10_000
    checkpoint_freq: int = 10_000
    n_eval_episodes_callback: int = 5
    n_eval_episodes_final: int = 20

    # ── I/O ─────────────────────────────────────────────────────────
    output_root: str = "./experiments"

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------
    @property
    def experiment_dir(self) -> str:
        return os.path.join(self.output_root, self.name)

    @property
    def plots_dir(self) -> str:
        return os.path.join(self.experiment_dir, "plots")

    @property
    def env_config(self) -> dict:
        """highway-env native config dict passed to gym.make('parking-v0', ...).

        NOTE: ``ParkingEnv`` has no ``"reward_type"`` config key -- see the
        big comment on ``SparseRewardWrapper`` above. Sparse vs. dense is
        therefore NOT selected via this config dict; it is selected in
        ``make_env()`` by conditionally applying ``SparseRewardWrapper``.
        This property is kept for any other future env-level overrides.
        """
        return {}

    @property
    def her_kwargs(self) -> Optional[dict]:
        if not self.use_her:
            return None
        return dict(
            n_sampled_goal=self.her_n_sampled_goal,
            goal_selection_strategy=self.her_goal_selection_strategy,
        )

    def label(self) -> str:
        algo = "SAC+HER" if self.use_her else "SAC"
        return f"{algo} ({self.reward_type.capitalize()})"

    def __post_init__(self) -> None:
        # Normalize seeds to a tuple so the dataclass is hashable
        if isinstance(self.seeds, list):
            self.seeds = tuple(self.seeds)
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)


# =====================================================================
# Directory factory
# =====================================================================
def make_seed_dirs(experiment_dir: str, seed: int) -> dict:
    """Create per-seed sub-directories for logs / eval / models / checkpoints.

    Layout:
        <experiment_dir>/seed_<seed>/
            logs/         (Monitor CSV -- episode rewards / lengths)
            eval_logs/    (EvalCallback evaluations.npz + best_model.zip)
            models/       (final + best model .zip)
            checkpoints/  (CheckpointCallback .zip files)
    """
    base = os.path.join(experiment_dir, f"seed_{seed}")
    sub = {
        "base": base,
        "log_dir": os.path.join(base, "logs"),
        "eval_log_dir": os.path.join(base, "eval_logs"),
        "model_dir": os.path.join(base, "models"),
        "checkpoint_dir": os.path.join(base, "checkpoints"),
    }
    for d in sub.values():
        os.makedirs(d, exist_ok=True)
    return sub


# =====================================================================
# Environment factory
# =====================================================================
def make_env(
    cfg: ExperimentConfig,
    seed: int,
    monitor_path: Optional[str] = None,
) -> gym.Env:
    """Create a (optionally Monitor-wrapped) parking-v0 env, seeded.

    ``SparseRewardWrapper`` is applied here -- and only here -- for
    ``reward_type == "sparse"``. This is the fix for the silently-ignored
    ``config={"reward_type": "sparse"}`` bug (see ``SparseRewardWrapper``
    docstring). It must wrap the raw env *before* ``Monitor`` so Monitor
    logs the sparse rewards actually used for training.
    """
    env = gym.make("parking-v0", config=cfg.env_config, render_mode=None)
    if cfg.reward_type == "sparse":
        env = SparseRewardWrapper(env)
    if monitor_path is not None:
        env = Monitor(env, filename=monitor_path)
    env = seed_env(env, seed)
    return env


# =====================================================================
# Success-rate collection (manual rollouts -- EvalCallback does not track it)
# =====================================================================
def collect_success_rate_curve(
    cfg: ExperimentConfig,
    seed: int,
    timesteps: list[int],
    model_path: str,
) -> dict:
    """For each evaluation timestep, run ``n_eval_episodes_callback`` deterministic
    rollouts on a fresh raw env and record the success rate (%).

    EvalCallback persists mean/std *reward* in ``evaluations.npz`` but does
    NOT track ``info["is_success"]``. We therefore re-run rollouts here using
    the final trained policy. This mirrors the protocol used in the original
    four notebooks.
    """
    # BUG FIX: models trained with HerReplayBuffer fail to load without an
    # `env` -- SAC._setup_model() asserts `self.env is not None` when the
    # replay buffer class is HerReplayBuffer, since it needs an env to
    # rebuild the buffer's goal-relabeling machinery. Passing env=raw_env
    # fixes SAC.load() for both HER and non-HER runs (harmless either way).
    raw_env = gym.make("parking-v0", config=cfg.env_config, render_mode=None)
    if cfg.reward_type == "sparse":
        raw_env = SparseRewardWrapper(raw_env)
    model = SAC.load(model_path, env=raw_env)
    out: dict[str, list] = {"timesteps": [], "success_rates": []}
    for step_t in timesteps:
        successes = 0
        for ep_i in range(cfg.n_eval_episodes_callback):
            obs, _ = raw_env.reset(seed=seed + int(step_t) + ep_i)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = raw_env.step(action)
                done = term or trunc
                if info.get("is_success", False):
                    successes += 1
        out["timesteps"].append(int(step_t))
        out["success_rates"].append(successes / cfg.n_eval_episodes_callback * 100.0)
    raw_env.close()
    return out


# =====================================================================
# Training (one seed)
# =====================================================================
def train_one_seed(cfg: ExperimentConfig, seed: int) -> dict:
    """Run one seed. If a trained model already exists, skip training."""

    set_global_seed(seed)
    dirs = make_seed_dirs(cfg.experiment_dir, seed)

    # ---------------------------------------------------------
    # Skip training if the final model already exists
    # ---------------------------------------------------------
    final_zip = os.path.join(dirs["model_dir"], f"{cfg.name}_final.zip")

    if (
    os.path.exists(final_zip)
    and os.path.exists(os.path.join(dirs["eval_log_dir"], "evaluations.npz"))
):
        print(f"Seed {seed}: Training already completed, loading existing model...")

        eval_npz = np.load(
            os.path.join(dirs["eval_log_dir"], "evaluations.npz")
        )

        success_data = collect_success_rate_curve(
            cfg=cfg,
            seed=seed,
            timesteps=eval_npz["timesteps"].tolist(),
            model_path=final_zip,
        )

        return dict(
            seed=seed,
            dirs=dirs,
            final_model_path=final_zip,
            best_model_path=os.path.join(dirs["model_dir"], "best_model.zip"),
            success_rate_data=success_data,
            log_dir=dirs["log_dir"],
            eval_log_dir=dirs["eval_log_dir"],
        )

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------
    train_env = make_env(cfg, seed, monitor_path=dirs["log_dir"])
    eval_env = make_env(cfg, seed + 1_000_000, monitor_path=dirs["eval_log_dir"])

    checkpoint_callback = CheckpointCallback(
        save_freq=cfg.checkpoint_freq,
        save_path=dirs["checkpoint_dir"],
        name_prefix=f"{cfg.name}_ckpt",
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=0,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=dirs["model_dir"],
        log_path=dirs["eval_log_dir"],
        eval_freq=cfg.eval_freq,
        n_eval_episodes=cfg.n_eval_episodes_callback,
        deterministic=True,
        render=False,
        verbose=0,
    )

    callback_list = CallbackList([checkpoint_callback, eval_callback])

    sac_kwargs: dict[str, Any] = dict(
        policy="MultiInputPolicy",
        env=train_env,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        buffer_size=cfg.buffer_size,
        gamma=cfg.gamma,
        tau=cfg.tau,
        learning_starts=cfg.learning_starts,
        train_freq=cfg.train_freq,
        gradient_steps=cfg.gradient_steps,
        ent_coef=cfg.ent_coef,
        policy_kwargs=cfg.policy_kwargs,
        verbose=0,
        seed=seed,
    )

    if cfg.use_her:
        sac_kwargs["replay_buffer_class"] = HerReplayBuffer
        sac_kwargs["replay_buffer_kwargs"] = cfg.her_kwargs

    model = SAC(**sac_kwargs)

    model.learn(
        total_timesteps=cfg.total_timesteps,
        callback=callback_list,
        log_interval=10,
        reset_num_timesteps=True,
        progress_bar=False,
    )

    final_path = os.path.join(dirs["model_dir"], f"{cfg.name}_final")
    model.save(final_path)
    final_zip = final_path + ".zip"

    eval_npz = np.load(
        os.path.join(dirs["eval_log_dir"], "evaluations.npz")
    )

    success_data = collect_success_rate_curve(
        cfg=cfg,
        seed=seed,
        timesteps=eval_npz["timesteps"].tolist(),
        model_path=final_zip,
    )

    train_env.close()
    eval_env.close()

    return dict(
        seed=seed,
        dirs=dirs,
        final_model_path=final_zip,
        best_model_path=os.path.join(dirs["model_dir"], "best_model.zip"),
        success_rate_data=success_data,
        log_dir=dirs["log_dir"],
        eval_log_dir=dirs["eval_log_dir"],
    )

# =====================================================================
# Final evaluation (per-seed, deterministic, 20 episodes)
# =====================================================================
def run_final_evaluation(
    cfg: ExperimentConfig, seed_results: dict[int, dict]
) -> dict[int, dict]:
    """For each seed, run ``n_eval_episodes_final`` deterministic episodes on a
    fresh raw env. Record per-episode reward, length, success.

    Returns a dict keyed by seed containing aggregates plus raw per-episode lists.
    """
    summary: dict[int, dict] = {}
    for seed in cfg.seeds:
        # Renamed from `info` to `seed_info` -- the original code reused
        # `info` for both this dict AND the per-step gym `info` dict below,
        # which happened to be harmless (seed_info is only read before the
        # loop starts) but was a landmine for future edits.
        seed_info = seed_results.get(seed)
        if seed_info is None:
            print(f"[WARN] Missing seed {seed}, skipping")
            continue
        # BUG FIX: see collect_success_rate_curve -- HER-trained models need
        # an `env` passed to SAC.load(), or _setup_model() raises an
        # AssertionError. Build the env first, then load with env=raw_env.
        raw_env = gym.make("parking-v0", config=cfg.env_config, render_mode=None)
        if cfg.reward_type == "sparse":
            raw_env = SparseRewardWrapper(raw_env)
        try:
            model = SAC.load(seed_info["best_model_path"], env=raw_env)
        except FileNotFoundError:
            model = SAC.load(seed_info["final_model_path"], env=raw_env)
        episode_rewards, episode_successes, episode_lengths = [], [], []
        for ep in range(cfg.n_eval_episodes_final):
            obs, _ = raw_env.reset(seed=seed * 1000 + ep)
            ep_reward, ep_len, success, done = 0.0, 0, False, False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = raw_env.step(action)
                ep_reward += reward
                ep_len += 1
                done = term or trunc
                if info.get("is_success", False):
                    success = True
            episode_rewards.append(ep_reward)
            episode_successes.append(success)
            episode_lengths.append(ep_len)
        raw_env.close()

        summary[seed] = dict(
            mean_reward=float(np.mean(episode_rewards)),
            std_reward=float(np.std(episode_rewards)),
            success_rate=float(np.mean(episode_successes) * 100.0),
            mean_episode_length=float(np.mean(episode_lengths)),
            std_episode_length=float(np.std(episode_lengths)),
            episode_rewards=episode_rewards,
            episode_successes=episode_successes,
            episode_lengths=episode_lengths,
        )
    return summary


# =====================================================================
# Plotting helpers (used identically for every experiment)
# =====================================================================
PALETTE = [
    "royalblue",
    "crimson",
    "seagreen",
    "darkorange"
]


def smooth(values, window: int = 20) -> np.ndarray:
    """Rolling mean with symmetric edge padding (same length as input)."""
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_training_reward_curve(
    cfg: ExperimentConfig, seed_results: dict[int, dict], save: bool = True
):
    """Training reward (smoothed) per seed over timesteps, from Monitor CSV."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for i, seed in enumerate(cfg.seeds):
        x, y = ts2xy(load_results(seed_results[seed]["log_dir"]), "timesteps")
        if len(y) == 0:
            continue
        y_smooth = smooth(y, window=20)
        ax.plot(x, y_smooth, color=PALETTE[i % len(PALETTE)], linestyle="-",
                label=f"Seed {seed} (smoothed)")
        ax.plot(x, y, color=PALETTE[i % len(PALETTE)], linestyle=":", alpha=0.25)
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title(f"Training Reward Curve -- {cfg.label()}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    if save:
        path = os.path.join(cfg.plots_dir, "training_reward_curve.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
    return fig


def plot_success_rate_curve(
    cfg: ExperimentConfig, seed_results: dict[int, dict], save: bool = True
):
    """Success rate (%) at each evaluation checkpoint, per seed."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for i, seed in enumerate(cfg.seeds):
        sr_data = seed_results[seed]["success_rate_data"]
        ax.plot(sr_data["timesteps"], sr_data["success_rates"],
                color=PALETTE[i % len(PALETTE)], marker="o", label=f"Seed {seed}")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title(f"Success Rate Curve -- {cfg.label()}")
    ax.set_ylim(-2, 102)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    if save:
        path = os.path.join(cfg.plots_dir, "success_rate_curve.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
    return fig


def plot_final_eval_results(
    cfg: ExperimentConfig, eval_summary: dict[int, dict], save: bool = True
):
    """Per-seed final-eval reward (left) and success rate (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    seeds = list(cfg.seeds)

    # Left: mean episode reward +/- std
    means = [eval_summary[s]["mean_reward"] for s in seeds]
    stds = [eval_summary[s]["std_reward"] for s in seeds]
    axes[0].bar([str(s) for s in seeds], means, yerr=stds, capsize=6,
                color=PALETTE[:len(seeds)], alpha=0.85)
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Mean Episode Reward")
    axes[0].set_title(f"Final Eval Reward -- {cfg.label()}")
    axes[0].grid(True, alpha=0.3, axis="y")

    # Right: success rate
    srs = [eval_summary[s]["success_rate"] for s in seeds]
    axes[1].bar([str(s) for s in seeds], srs,
                color=PALETTE[:len(seeds)], alpha=0.85)
    axes[1].set_xlabel("Seed")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_title(f"Final Eval Success Rate -- {cfg.label()}")
    axes[1].set_ylim(-2, 102)
    axes[1].grid(True, alpha=0.3, axis="y")

    if save:
        path = os.path.join(cfg.plots_dir, "final_eval_results.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
    return fig


# =====================================================================
# Aggregation + comparison
# =====================================================================
def aggregate_eval(eval_summary: dict[int, dict]) -> dict:
    """Aggregate per-seed metrics into mean +/- std across seeds."""
    rewards = [v["mean_reward"] for v in eval_summary.values()]
    srs = [v["success_rate"] for v in eval_summary.values()]
    lens = [v["mean_episode_length"] for v in eval_summary.values()]
    return dict(
        mean_success_rate=float(np.mean(srs)),
        std_success_rate=float(np.std(srs)),
        mean_episode_reward=float(np.mean(rewards)),
        std_episode_reward=float(np.std(rewards)),
        mean_episode_length=float(np.mean(lens)),
        std_episode_length=float(np.std(lens)),
    )


def compare_experiments(results: dict[str, dict]) -> "list[dict]":
    """Build a comparison table from a dict of {experiment_name: run_experiment result}.

    Returns a list of dicts (one per experiment) with columns:
        experiment | mean_success_rate (+/- std) | mean_episode_reward (+/- std)
        | mean_episode_length (+/- std)
    """
    rows = []
    for name, res in results.items():
        agg = res["aggregate"]
        rows.append({
            "experiment": name,
            "mean_success_rate": agg["mean_success_rate"],
            "std_success_rate": agg["std_success_rate"],
            "mean_episode_reward": agg["mean_episode_reward"],
            "std_episode_reward": agg["std_episode_reward"],
            "mean_episode_length": agg["mean_episode_length"],
            "std_episode_length": agg["std_episode_length"],
        })
    return rows


def format_comparison_table(rows: list[dict]) -> str:
    """Pretty-print the comparison table produced by ``compare_experiments``."""
    header = (
        f"| {'Experiment':<22} | {'Success Rate (%)':<22} | "
        f"{'Episode Reward':<22} | {'Episode Length':<22} |"
    )
    sep = "|" + "-" * 24 + "|" + "-" * 24 + "|" + "-" * 24 + "|" + "-" * 24 + "|"
    lines = [header, sep]
    for r in rows:
        sr = f"{r['mean_success_rate']:.2f} +/- {r['std_success_rate']:.2f}"
        rw = f"{r['mean_episode_reward']:.2f} +/- {r['std_episode_reward']:.2f}"
        ln = f"{r['mean_episode_length']:.2f} +/- {r['std_episode_length']:.2f}"
        lines.append(
            f"| {r['experiment']:<22} | {sr:<22} | {rw:<22} | {ln:<22} |"
        )
    return "\n".join(lines)


# =====================================================================
# JSON serialization helper
# =====================================================================
def make_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy / tuples / dataclasses to JSON-safe types."""
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, ExperimentConfig):
        return make_json_serializable(asdict(obj))
    return obj


# =====================================================================
# Top-level runner
# =====================================================================
def run_experiment(cfg: ExperimentConfig) -> dict:
    """Train + evaluate + plot + dump JSON for one ExperimentConfig.

    Returns a dict with keys: ``config``, ``seed_results``, ``eval_summary``,
    ``aggregate``, ``summary_path``.
    """
    print(f"\n{'=' * 70}\n  EXPERIMENT: {cfg.label()}\n{'=' * 70}")
    print(f"  use_her         = {cfg.use_her}")
    print(f"  reward_type     = {cfg.reward_type}")
    print(f"  total_timesteps = {cfg.total_timesteps}")
    print(f"  seeds           = {list(cfg.seeds)}")
    print(f"  output_dir      = {cfg.experiment_dir}\n")

    # ── Training (multi-seed) ───────────────────────────────────────
    seed_results: dict[int, dict] = {}

    for seed in cfg.seeds:
        print(f"\n--- Training seed {seed} ---")
        seed_results[seed] = train_one_seed(cfg, seed)

    # ── Final evaluation ────────────────────────────────────────────
    print("\n--- Running final evaluation ---")
    eval_summary = run_final_evaluation(cfg, seed_results)

    # ── Plots (identical for every experiment) ──────────────────────
    plot_training_reward_curve(cfg, seed_results)
    plot_success_rate_curve(cfg, seed_results)
    plot_final_eval_results(cfg, eval_summary)

    # ── Aggregate across seeds ──────────────────────────────────────
    agg = aggregate_eval(eval_summary)
    print("\n  Aggregate:")
    print(f"    mean_success_rate     = {agg['mean_success_rate']:.2f} +/- "
          f"{agg['std_success_rate']:.2f} %")
    print(f"    mean_episode_reward   = {agg['mean_episode_reward']:.4f} +/- "
          f"{agg['std_episode_reward']:.4f}")
    print(f"    mean_episode_length   = {agg['mean_episode_length']:.2f} +/- "
          f"{agg['std_episode_length']:.2f}")

    # ── Persist JSON summary ────────────────────────────────────────
    result = dict(
        config=asdict(cfg),
        seed_results=seed_results,
        eval_summary=eval_summary,
        aggregate=agg,
    )

    summary_path = os.path.join(cfg.experiment_dir, "summary.json")

    with open(summary_path, "w") as f:
        json.dump(make_json_serializable(result), f, indent=2)

    print(f"\n  Summary saved -> {summary_path}")

    result["summary_path"] = summary_path
    return result

# =====================================================================
# Default configs + end-to-end runner
# =====================================================================
def build_default_configs(output_root: str = "./experiments") -> dict[str, ExperimentConfig]:
    """Return the four canonical experiment configurations as a dict keyed by
    human-readable experiment name.
    """
    common = dict(
        total_timesteps=300_000,
        seeds=(0, 42, 123, 456),
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=100_000,
        gamma=0.99,
        tau=0.005,
        learning_starts=10_000,
        train_freq=1,
        gradient_steps=1,
        policy_kwargs=dict(net_arch=[256, 256]),
        her_n_sampled_goal=8,
        her_goal_selection_strategy="future",
        eval_freq=10_000,
        checkpoint_freq=10_000,
        n_eval_episodes_callback=5,
        n_eval_episodes_final=20,
        output_root=output_root,
    )
    return {
        "SAC (Dense)":      ExperimentConfig(name="sac_dense",     use_her=False, reward_type="dense",  **common),
        "SAC (Sparse)":     ExperimentConfig(name="sac_sparse",    use_her=False, reward_type="sparse", **common),
        "SAC+HER (Dense)":  ExperimentConfig(name="sac_her_dense", use_her=True,  reward_type="dense",  **common),
        "SAC+HER (Sparse)": ExperimentConfig(name="sac_her_sparse",use_her=True,  reward_type="sparse", **common),
    }


def run_all_experiments(output_root: str = "./experiments",
                        skip_existing: bool = True) -> dict[str, dict]:
    """Run all four canonical experiments end-to-end and print the comparison
    table. Returns a dict of {experiment_name: run_experiment result}.

    If ``skip_existing`` is True, any experiment whose ``summary.json``
    already exists is loaded from disk instead of being retrained.
    """
    configs = build_default_configs(output_root=output_root)
    results: dict[str, dict] = {}

    for name, cfg in configs.items():
        summary_path = os.path.join(cfg.experiment_dir, "summary.json")
        if skip_existing and os.path.exists(summary_path):
            print(f"\n[SKIP] {name} -- found {summary_path}, loading existing results")
            with open(summary_path) as f:
                results[name] = json.load(f)
            continue
        results[name] = run_experiment(cfg)

    # Build and print the comparison table
    rows = compare_experiments(results)
    table = format_comparison_table(rows)
    print(f"\n{'=' * 70}\n  COMPARISON TABLE (mean +/- std across {len(configs['SAC (Dense)'].seeds)} seeds)\n{'=' * 70}")
    print(table)

    # Persist the comparison table to CSV
    import csv
    csv_path = os.path.join(output_root, "comparison_table.csv")
    os.makedirs(output_root, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "mean_success_rate", "std_success_rate",
                    "mean_episode_reward", "std_episode_reward",
                    "mean_episode_length", "std_episode_length"])
        for r in rows:
            w.writerow([r["experiment"], r["mean_success_rate"], r["std_success_rate"],
                        r["mean_episode_reward"], r["std_episode_reward"],
                        r["mean_episode_length"], r["std_episode_length"]])
    print(f"\nComparison table CSV saved -> {csv_path}")

    # Side-by-side bar chart
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        names = [r["experiment"] for r in rows]
        x = np.arange(len(names))
        COLORS = ["royalblue", "lightcoral", "seagreen", "darkorange"]

        sr_means = [r["mean_success_rate"] for r in rows]
        sr_stds  = [r["std_success_rate"]  for r in rows]
        axes[0].bar(x, sr_means, yerr=sr_stds, capsize=6, color=COLORS, alpha=0.85)
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=20, ha="right")
        axes[0].set_ylabel("Success Rate (%)")
        axes[0].set_title("Mean Success Rate (+/- Std)")
        axes[0].set_ylim(-2, 102); axes[0].grid(True, alpha=0.3, axis="y")

        rw_means = [r["mean_episode_reward"] for r in rows]
        rw_stds  = [r["std_episode_reward"]  for r in rows]
        axes[1].bar(x, rw_means, yerr=rw_stds, capsize=6, color=COLORS, alpha=0.85)
        axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=20, ha="right")
        axes[1].set_ylabel("Mean Episode Reward")
        axes[1].set_title("Mean Episode Reward (+/- Std)")
        axes[1].grid(True, alpha=0.3, axis="y")

        ln_means = [r["mean_episode_length"] for r in rows]
        ln_stds  = [r["std_episode_length"]  for r in rows]
        axes[2].bar(x, ln_means, yerr=ln_stds, capsize=6, color=COLORS, alpha=0.85)
        axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=20, ha="right")
        axes[2].set_ylabel("Mean Episode Length")
        axes[2].set_title("Mean Episode Length (+/- Std)")
        axes[2].grid(True, alpha=0.3, axis="y")

        comparison_path = os.path.join(output_root, "comparison_overview.png")
        fig.savefig(comparison_path, dpi=150)
        plt.close(fig)
        print(f"Comparison overview PNG saved -> {comparison_path}")
    except Exception as e:
        print(f"[WARN] Could not generate comparison overview plot: {e}")

    return results


# =====================================================================
# CLI entry point
# =====================================================================
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Run SAC/HER parking-v0 experiments. Either run a single "
                    "experiment (--name) or all four (--all).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:

  # Run all four experiments end-to-end (writes ./experiments/* + comparison table)
  python parking_sac_experiment.py --all

  # Run only one experiment (e.g. SAC+HER with sparse reward)
  python parking_sac_experiment.py \\
      --name sac_her_sparse --use-her --reward-type sparse \\
      --total-timesteps 300000 --seeds 0 42 123 456

  # Reuse existing results, only regenerate the comparison table
  python parking_sac_experiment.py --all --no-skip-existing
""",
    )
    p.add_argument("--all", action="store_true",
                   help="Run all four canonical experiments end-to-end.")
    p.add_argument("--name", type=str, default=None,
                   help="Single experiment name (output sub-dir). Required if --all is not set.")
    p.add_argument("--use-her", action="store_true",
                   help="Enable HER replay buffer (single-experiment mode).")
    p.add_argument("--reward-type", choices=["dense", "sparse"], default="dense",
                   help="Reward type (single-experiment mode). Default: dense.")
    p.add_argument("--total-timesteps", type=int, default=300_000,
                   help="Training timesteps per seed. Default: 300000.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 123, 456],
                   help="Random seeds. Default: 0 42 123 456.")
    p.add_argument("--output-root", default="./experiments",
                   help="Where to write experiment outputs. Default: ./experiments")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                   help="Re-run experiments even if summary.json already exists.")
    args = p.parse_args()

    if args.all:
        run_all_experiments(output_root=args.output_root,
                            skip_existing=args.skip_existing)
    elif args.name:
        cfg = ExperimentConfig(
            name=args.name,
            use_her=args.use_her,
            reward_type=args.reward_type,
            total_timesteps=args.total_timesteps,
            seeds=tuple(args.seeds),
            output_root=args.output_root,
        )
        run_experiment(cfg)
    else:
        p.error("Either --all or --name must be provided.")
