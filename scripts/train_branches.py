"""Run one development-only branch-pretraining / learning-rate comparison."""

import hydra
from hydra.core.hydra_config import HydraConfig

from scripts.train import absolute_paths
from src.branch_training import run_branch_experiment


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="branch_experiment"
)
def main(config):
    run_branch_experiment(absolute_paths(config), HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
