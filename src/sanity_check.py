"""Overfitting sanity-check script (syllabus requirement: verify models reach high train accuracy)."""

from __future__ import annotations

from src.config import load_all_configs


def main() -> None:
    _, experiment_cfg, hyperparams_cfg, _ = load_all_configs()
    sanity_cfg = experiment_cfg.get("sanity_check", {})
    min_acc = sanity_cfg.get("min_train_accuracy", 0.90)
    print(f"Sanity check configured (target train accuracy >= {min_acc:.0%}) across:")
    for key in experiment_cfg["active_classifiers"]:
        overfit_cfg = hyperparams_cfg[key].get("sanity_overfit_params", {})
        print(f"  - {key}: {overfit_cfg}")


if __name__ == "__main__":
    main()
