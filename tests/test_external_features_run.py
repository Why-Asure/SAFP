"""外部 SS3 的训练/迁移/新查询覆盖验证；全部输入均为临时合成测试数据。"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from safp.features import compute_features
from safp.runner import load_run, predict_dataframe, run_training
from test_integration import make_tiny_esm, prepare_artificial_data, tiny_config


class ExternalFeatureRunTest(unittest.TestCase):
    def test_external_ss3_snapshot_migration_and_query_override(self):
        with tempfile.TemporaryDirectory(prefix="safp_external_roundtrip_") as temp:
            root = Path(temp)
            model_dir = make_tiny_esm(root / "model")
            splits, _ = prepare_artificial_data(root / "data")
            sequences = pd.concat(splits.values()).sequence.tolist()
            source = root / "synthetic_ss.csv"
            helix = np.asarray([0.1 + (index % 5) * 0.1 for index in range(len(sequences))])
            pd.DataFrame({"sequence": sequences, "ss_h": helix, "ss_e": 0.2,
                          "ss_c": 0.8 - helix}).to_csv(source, index=False)
            cfg = tiny_config(model_dir, "multitask")
            cfg.update({"data_dir": str(root / "data"), "output_root": str(root / "runs"),
                        "run_name": "external"})
            cfg["features"].update({"mode": "phys5_external_ss3", "external_ss_csv": str(source),
                                    "external_ss_source": "synthetic-test-predictor-v1"})
            cfg["training"]["epochs"] = 1
            expected_features = compute_features(splits["train"].sequence, cfg)
            run = run_training(cfg)
            expected = pd.read_csv(run / "test_predictions.csv")
            saved = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["features"]["external_ss_csv"], "features/external_ss3.csv")
            scaler = json.loads((run / "scalers.json").read_text(encoding="utf-8"))
            self.assertEqual(len(scaler["feature_order"]), 8)
            self.assertEqual(scaler["physchem"]["n_samples_seen"], len(splits["train"]))
            np.testing.assert_allclose(scaler["physchem"]["mean"],
                                       expected_features.mean(axis=0, dtype=np.float64))

            # 删除原始表和预训练模型目录，验证整个 run 的迁移不依赖旧绝对路径。
            moved = root / "moved_run"
            shutil.move(str(run), str(moved))
            source.unlink()
            shutil.rmtree(model_dir)
            actual, _ = predict_dataframe(moved, splits["test"], batch_size=2)
            np.testing.assert_allclose(expected["prob_safp"], actual["prob_safp"], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(expected["predicted_ap"], actual["predicted_ap"], rtol=1e-5, atol=1e-6)

            # 已有快照不覆盖新肽时必须报错；提供同一来源的新查询概率表后方可推理。
            replacement = root / "new_queries_ss.csv"
            pd.DataFrame({"sequence": ["AAAAAW"], "ss_h": [0.1], "ss_e": [0.4],
                          "ss_c": [0.5]}).to_csv(replacement, index=False)
            query = pd.DataFrame({"sequence": ["AAAAAW"]})
            with self.assertRaises(ValueError):
                predict_dataframe(moved, query)
            answer, _ = predict_dataframe(moved, query, external_ss_csv=replacement,
                                          external_ss_source="synthetic-test-predictor-v1")
            self.assertEqual(len(answer), 1)
            with self.assertRaises(ValueError):
                predict_dataframe(moved, query, external_ss_csv=replacement,
                                  external_ss_source="wrong-predictor")

            # 即使只多一个换行，结构快照字节改变也应触发哈希校验。
            snapshot = moved / "features" / "external_ss3.csv"
            snapshot.write_text(snapshot.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_run(moved)


if __name__ == "__main__":
    unittest.main()
