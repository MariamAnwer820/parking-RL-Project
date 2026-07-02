"""Run-only entry point: trains all four SAC/HER parking-v0 experiments
end-to-end and writes the comparison table + plots.

This is a thin wrapper around ``parking_sac_experiment.run_all_experiments``.
It exists so the project has a single canonical "run everything" command:

    python run_all_experiments.py

Common options:

    python run_all_experiments.py --output-root ./experiments --no-skip-existing
    python run_all_experiments.py --total-timesteps 50000 --seeds 0 1 2

Any unknown args are forwarded to the underlying runner.
"""
from __future__ import annotations

import argparse
import os
import sys

# Make sure the project root is on sys.path so the module is importable
# whether we run as `python run_all_experiments.py` or
# `python -m run_all_experiments`.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from parking_sac_experiment import (  # noqa: E402
    ExperimentConfig,
    build_default_configs,
    run_all_experiments,
    run_experiment,
)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run all four SAC/HER parking-v0 experiments end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
After training, the following artefacts are written under --output-root:

    experiments/
      sac_dense/        seed_*/{logs,eval_logs,models,checkpoints}/  + plots/ + summary.json
      sac_sparse/       ...
      sac_her_dense/    ...
      sac_her_sparse/   ...
      comparison_table.csv
      comparison_overview.png
""",
    )
    p.add_argument("--output-root", default=os.path.join(PROJECT_ROOT, "experiments"),
                   help="Where to write experiment outputs. "
                        "Default: <project_root>/experiments")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                   help="Re-train experiments even if summary.json already exists.")
    p.add_argument("--total-timesteps", type=int, default=None,
                   help="Override total_timesteps for all four experiments. "
                        "Default: 300000 (from ExperimentConfig defaults).")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="Override the seed list for all four experiments. "
                        "Default: [0, 42, 123, 456].")
    args = p.parse_args()

    # If the user overrode timesteps / seeds, we need to build custom configs
    # and call run_experiment() one-by-one (instead of run_all_experiments()).
    if args.total_timesteps is not None or args.seeds is not None:
        configs = build_default_configs(output_root=args.output_root)
        if args.total_timesteps is not None:
            for cfg in configs.values():
                cfg.total_timesteps = args.total_timesteps
        if args.seeds is not None:
            for cfg in configs.values():
                cfg.seeds = tuple(args.seeds)
        # Make sure directories exist after the overrides
        for cfg in configs.values():
            os.makedirs(cfg.experiment_dir, exist_ok=True)
            os.makedirs(cfg.plots_dir, exist_ok=True)

        results: dict[str, dict] = {}
        import json
        from parking_sac_experiment import (compare_experiments,
                                            format_comparison_table,
                                            make_json_serializable)
        for name, cfg in configs.items():
            summary_path = os.path.join(cfg.experiment_dir, "summary.json")
            if args.skip_existing and os.path.exists(summary_path):
                print(f"\n[SKIP] {name} -- found {summary_path}")
                with open(summary_path) as f:
                    results[name] = json.load(f)
                continue
            results[name] = run_experiment(cfg)

        rows = compare_experiments(results)
        print(f"\n{'=' * 70}\n  COMPARISON TABLE\n{'=' * 70}")
        print(format_comparison_table(rows))
    else:
        run_all_experiments(output_root=args.output_root,
                            skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
