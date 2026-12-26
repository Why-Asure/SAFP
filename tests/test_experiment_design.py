"""检查实验条件分组和配置生成，不运行真实科研训练。"""
import copy
import unittest

from compare_runs import condition_fingerprint
from make_experiments import experiment_variants
from safp.config import load_config


class ExperimentDesignTest(unittest.TestCase):
    def test_shared_baseline_deduplicated_and_projection_controlled(self):
        paths = {key: key for key in ["esm8", "esm35", "protbert", "prott5"]}
        first = experiment_variants(["lora", "features"], paths)
        self.assertEqual(len(first), 5)
        self.assertEqual(len({entry["name"] for entry in first}), 5)
        all_variants = experiment_variants(["lora", "backbones", "features"], paths)
        self.assertEqual(len(all_variants), 9)
        for entry in all_variants:
            if "backbones" in entry["suites"]:
                self.assertEqual(entry["projection"], 320)
                self.assertEqual(entry["tuning"], "frozen")

    def test_grouping_ignores_seed_but_respects_training_conditions(self):
        cfg = load_config()
        baseline = condition_fingerprint(cfg)
        other = copy.deepcopy(cfg)
        other.update(seed=987, run_name="elsewhere", output_root="another_directory")
        self.assertEqual(baseline, condition_fingerprint(other))
        for section, key, value in [("training", "warmup_ratio", 0.2), ("model", "revision", "another_commit"),
                                    ("loss", "edl_anneal_epochs", 99)]:
            other = copy.deepcopy(cfg)
            other[section][key] = value
            self.assertNotEqual(baseline, condition_fingerprint(other))

    def test_structure_snapshot_and_source_changes_separate_groups(self):
        cfg = load_config()
        cfg["features"].update(mode="phys5_external_ss3", external_ss_csv="a.csv", external_ss_source="predictor-v1")
        first = condition_fingerprint(cfg, {"snapshot_sha256": "first"})
        self.assertNotEqual(first, condition_fingerprint(cfg, {"snapshot_sha256": "second"}))
        moved = copy.deepcopy(cfg)
        moved["features"]["external_ss_csv"] = "/moved/a.csv"
        self.assertEqual(first, condition_fingerprint(moved, {"snapshot_sha256": "first"}))
        with self.assertRaises(ValueError):
            condition_fingerprint(cfg)


if __name__ == "__main__":
    unittest.main()
