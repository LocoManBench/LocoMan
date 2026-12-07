"""Run G1 SONIC post-training or restore a complete checkpoint."""

import argparse
from pathlib import Path

from hydra import compose, initialize_config_dir
from wbwam.sonic_training import load_resume_config, run_training
from wbwam.utils.config_resolvers import register_default_resolvers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    register_default_resolvers()
    if args.resume:
        if args.set:
            parser.error("Resume restores saved settings; --set is not allowed")
        cfg = load_resume_config(args.resume)
    else:
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
        ):
            cfg = compose(config_name="train", overrides=["wb_task=posttrain/sonic_mujoco", *args.set])
    expected_dim = 66
    expected_dataset = "wbwam.datasets.sonic_mujoco.SonicMujocoDataset"
    if (cfg.model.action_dit_config.action_dim != expected_dim
            or cfg.model.video_dit_config.action_dim != expected_dim
            or cfg.data._target_ != expected_dataset):
        parser.error("Checkpoint/config does not match the SONIC dataset and 66D action space")
    run_training(cfg)


if __name__ == "__main__":
    main()
