"""显式特征工程测试；CSV 数值仅是校验夹具，不是结构预测或实验结果。"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safp.data import PHYS_FEATURE_NAMES, compute_physchem
from safp.features import AAC_ORDER, compute_features, external_feature_metadata, feature_names


class ExplicitFeatureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="safp_feature_test_")
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def external_config(self, content):
        path = self.directory / "synthetic_ss3_fixture.csv"
        path.write_text(content, encoding="utf-8")
        return {"features": {"mode": "phys5_external_ss3", "external_ss_csv": str(path),
                             "external_ss_source": "unit-test synthetic fixture; not a scientific prediction"}}

    def test_phys5_preserves_original_values_and_feature_order(self):
        sequences = ["FAWGL", "NA"]
        np.testing.assert_array_equal(compute_features(sequences, {}), compute_physchem(sequences))
        self.assertEqual(feature_names({}), PHYS_FEATURE_NAMES)
        self.assertEqual(external_feature_metadata({}), {})

    def test_propensities_overlap_and_do_not_claim_ss3_probabilities(self):
        cfg = {"features": {"mode": "phys5_ssprop3"}}
        output = compute_features(["LLLLL", "AFWGN", "NGWFA"], cfg)
        self.assertEqual(output.shape, (3, 8))
        np.testing.assert_array_equal(output[0, 5:], [1.0, 0.0, 1.0])
        np.testing.assert_allclose(output[1, 5:], [0.2, 0.4, 0.4])
        np.testing.assert_array_equal(output[1, 5:], output[2, 5:])
        np.testing.assert_array_equal(output[:, :5], compute_physchem(["LLLLL", "AFWGN", "NGWFA"]))

    def test_aac_uses_fixed_twenty_residue_order(self):
        cfg = {"features": {"mode": "phys5_aac20"}}
        output = compute_features(["AAWY", "NA"], cfg)
        self.assertEqual(output.shape, (2, 25))
        self.assertEqual(feature_names(cfg)[5:], [f"aac_{aa}" for aa in AAC_ORDER])
        self.assertAlmostEqual(float(output[0, 5 + AAC_ORDER.index("A")]), 0.5)
        self.assertAlmostEqual(float(output[0, 5 + AAC_ORDER.index("W")]), 0.25)
        np.testing.assert_allclose(output[:, 5:].sum(axis=1), 1.0)

    def test_external_preserves_requested_order_and_validates_provenance(self):
        cfg = self.external_config("sequence,ss_h,ss_e,ss_c\nNA,0.2,0.3,0.5\nFAWGL,0.1,0.7,0.2\nNA,0.2,0.3,0.5\n")
        output = compute_features(["FAWGL", "NA", "NA"], cfg)
        np.testing.assert_allclose(output[:, 5:], [[0.1, 0.7, 0.2], [0.2, 0.3, 0.5], [0.2, 0.3, 0.5]])
        metadata = external_feature_metadata(cfg)
        self.assertEqual(metadata["unique_sequences"], 2)
        self.assertEqual(metadata["identical_duplicate_rows_ignored"], 1)
        self.assertEqual(metadata["sha256"], hashlib.sha256(Path(cfg["features"]["external_ss_csv"]).read_bytes()).hexdigest())
        self.assertEqual(metadata["columns"], ["ss_h", "ss_e", "ss_c"])

    def test_external_rejects_missing_sequence_or_conflicting_duplicate(self):
        cfg = self.external_config("sequence,ss_h,ss_e,ss_c\nFAWGL,0.1,0.7,0.2\n")
        with self.assertRaisesRegex(ValueError, "缺少"):
            compute_features(["NA"], cfg)
        cfg = self.external_config("sequence,ss_h,ss_e,ss_c\nFAWGL,0.1,0.7,0.2\nfawgl,0.2,0.7,0.1\n")
        with self.assertRaisesRegex(ValueError, "冲突"):
            compute_features(["FAWGL"], cfg)

    def test_external_rejects_invalid_probability_values(self):
        for values in ("nan,0.4,0.6", "inf,0,0", "-0.1,0.5,0.6", "1.1,0,0", "0.1,0.1,0.1", ",0.3,0.7"):
            with self.subTest(values=values):
                cfg = self.external_config(f"sequence,ss_h,ss_e,ss_c\nFAWGL,{values}\n")
                with self.assertRaises(ValueError):
                    compute_features(["FAWGL"], cfg)

    def test_external_rejects_labels_duplicate_headers_and_invalid_sequence(self):
        invalid_files = [
            "sequence,ss_h,ss_e,ss_c,AP\nFAWGL,0.1,0.7,0.2,2\n",
            "sequence,ss_h,ss_e,ss_c,label\nFAWGL,0.1,0.7,0.2,1\n",
            "sequence,ss_h,ss_h,ss_c\nFAWGL,0.1,0.7,0.2\n",
            "sequence,ss_h,ss_e\nFAWGL,0.1,0.7\n",
            "sequence,ss_h,ss_e,ss_c\nFXXGL,0.1,0.7,0.2\n",
        ]
        for content in invalid_files:
            with self.subTest(content=content):
                cfg = self.external_config(content)
                with self.assertRaises(ValueError):
                    compute_features(["FAWGL"], cfg)

    def test_external_requires_path_and_source(self):
        for fields in ({}, {"external_ss_csv": "missing.csv"},
                       {"external_ss_csv": "missing.csv", "external_ss_source": " "}):
            cfg = {"features": {"mode": "phys5_external_ss3", **fields}}
            with self.assertRaises(ValueError):
                compute_features(["FAWGL"], cfg)

    def test_empty_inputs_keep_defined_column_dimensions(self):
        for mode, size in (("phys5", 5), ("phys5_ssprop3", 8), ("phys5_aac20", 25)):
            with self.subTest(mode=mode):
                output = compute_features([], {"features": {"mode": mode}})
                self.assertEqual(output.shape, (0, size))
                self.assertEqual(output.dtype, np.float32)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            feature_names({"features": {"mode": "pretend_structure"}})


if __name__ == "__main__":
    unittest.main()
