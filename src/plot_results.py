"""Plotting module stub for classifier rank orders, partition learning curves, and CV sensitivity curves."""

from __future__ import annotations

from src.config import load_all_configs


def main() -> None:
    env, _, _, _ = load_all_configs()
    print(f"Figures output directory: {env.paper_figures_dir}")


if __name__ == "__main__":
    main()
