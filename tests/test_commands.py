"""Compose official Hydra configs on CPU. No simulator, GPU or training process."""

import subprocess
import shlex
import unittest
from pathlib import Path
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]


class Launch(unittest.TestCase):
    def compose(self, args, kind):
        proc = subprocess.run(
            [*args, "--dry-run"], cwd=ROOT, text=True, capture_output=True, check=True
        )
        marker = f"gear_sonic.{kind}_agent_trl"
        words = shlex.split(next(x for x in proc.stdout.splitlines() if marker in x))
        with initialize_config_dir(
            config_dir=str(ROOT / "engine/gear_sonic/config"), version_base="1.1"
        ):
            cfg = compose(
                config_name="base" if kind == "train" else "base_eval",
                overrides=words[words.index(marker) + 1 :],
            )
        return cfg, words

    def test_train(self):
        for devices in ["0", "0,1", "4,5,6", "0,1,2,3"]:
            cfg, words = self.compose(
                [
                    "./train.sh",
                    "--name",
                    "test_config",
                    "--gpus",
                    devices,
                    "--envs",
                    "2048",
                ],
                "train",
            )
            n = len(devices.split(","))
            self.assertIn(f"--nproc_per_node={n}", words)
            self.assertEqual(cfg.num_gpus, n)
            self.assertEqual(cfg.multi_gpu, n > 1)
            self.assertEqual(cfg.num_envs, 2048)
            self.assertFalse(cfg.resume)
            self.assertEqual(cfg.manager_env._target_, "training.smooth.SmoothT1")
            self.assertEqual(cfg.callbacks.stage._target_, "training.stage3.Stage")

    def test_duplicate(self):
        p = subprocess.run(
            ["./train.sh", "--gpus", "0,0", "--dry-run"], cwd=ROOT, capture_output=True
        )
        self.assertNotEqual(p.returncode, 0)

    @unittest.skipUnless(
        (ROOT / "datasets/retargeted/pairs.tsv").exists(),
        "requires paired training data",
    )
    def test_eval(self):
        cfg, _ = self.compose(
            ["./sonic", "eval", "--split", "train", "--batch", "32"], "eval"
        )
        self.assertEqual(cfg.manager_env._target_, "evaluation.scan.Fixed")
        self.assertTrue(0 < cfg.num_envs <= 32)


if __name__ == "__main__":
    unittest.main()
