"""Entrypoints for overfitting sanity checks, nested CV benchmark runs, and figure generation."""

from __future__ import annotations

from src.config import load_all_configs


def main() -> None:
    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()
    print(f"Loaded project: {experiment_cfg['project_name']}")
    print(f"Active classifiers ({len(experiment_cfg['active_classifiers'])}): {experiment_cfg['active_classifiers']}")
    print(f"Active datasets ({len(experiment_cfg['active_datasets'])}): {experiment_cfg['active_datasets']}")
    print(f"Partitions: {experiment_cfg['train_partitions']} | Seeds: {experiment_cfg['trial_seeds']}")
    print(f"Runtime N_JOBS={env.n_jobs} | Results dir: {env.results_dir}")
    print("Ready for implementation of outer partition loop + inner StratifiedKFold GridSearchCV.")


if __name__ == "__main__":
    main()
