"""Exercise the public launchers without model weights, GPUs or a tracker login."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


TRAIN = Path(__file__).resolve().parents[1]
GR00T = TRAIN / "launcher_gr00t_n17_dlc.sh"
WBWAM = TRAIN / "launcher_wbwam_mujoco.sh"


def launch(script, *args, **settings):
    env = {"PATH": os.defpath, "HOME": str(Path.home()), **settings}
    return subprocess.run(["bash", str(script), *args], cwd="/", env=env,
                          capture_output=True, text=True, check=True).stdout


class LauncherTests(unittest.TestCase):
    def test_default_training_data_and_mujoco_override(self):
        for dataset in ("sonic_six_isaacsim_left", "sonic_six_mujoco_left"):
            with self.subTest(dataset=dataset):
                path = TRAIN.parent / "data" / dataset
                output = TRAIN.parent / "results/training"
                use_mujoco = dataset == "sonic_six_mujoco_left"
                options = ["--dataset-path", f"data/{dataset}"] if use_mujoco else []
                groot = launch(GR00T, *options, GROOT_TRAIN_MODE="dry-run", CUDA_VISIBLE_DEVICES="0")
                args = shlex.split(groot.splitlines()[-1])
                self.assertEqual(args[args.index("--dataset-path") + 1], str(path))
                self.assertEqual(args[args.index("--output-dir") + 1], str(output / f"gr00t_n17_g1_{dataset}"))
                settings = {"DATASET_PATH": f"data/{dataset}"} if use_mujoco else {}
                wbwam = launch(WBWAM, "--dry-run", CUDA_VISIBLE_DEVICES="0", **settings)
                args = shlex.split(wbwam.splitlines()[-1])
                self.assertIn(f'data.root="{path}"', args)
                self.assertIn(f'output_dir="{output}/wbwam_{dataset}"', args)

    def test_gr00t_public_options_and_per_gpu_batch(self):
        help_line = launch(GR00T, "--help").splitlines()[0]
        self.assertEqual(help_line.split(" [")[1:], [
            "--dataset-path PATH]", "--output-dir PATH]", "--batch-size N]"])
        output = launch(GR00T, "--dataset-path", "my data", "--output-dir", "my results",
                        "--batch-size", "3", GROOT_TRAIN_MODE="dry-run", CUDA_VISIBLE_DEVICES="0,2")
        args = shlex.split(output.splitlines()[-1])
        for flag, wanted in [("--dataset-path", str(TRAIN.parent / "my data")),
                             ("--output-dir", str(TRAIN.parent / "my results")),
                             ("--global-batch-size", "6"), ("--nproc_per_node", "2")]:
            self.assertEqual(args[args.index(flag) + 1], wanted)

    def test_slurm_starts_one_launcher_per_node(self):
        # A batch step can export SLURM_PROCID=0 before srun starts the node workers.
        with tempfile.TemporaryDirectory() as tmp:
            srun = Path(tmp) / "srun"
            srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            srun.chmod(0o755)
            for script in (GR00T, WBWAM):
                with self.subTest(script=script.name):
                    args = launch(script, PATH=f"{tmp}:{os.defpath}", SLURM_JOB_NUM_NODES="3",
                                  SLURM_STEP_ID="batch", SLURM_PROCID="0").splitlines()
                    self.assertIn("--ntasks=3", args)
                    self.assertIn("--ntasks-per-node=1", args)
                    self.assertEqual(args[-2:], ["bash", str(script)])
