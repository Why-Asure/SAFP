"""Offline validation for coordinated CLI and provenance checks."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import study
from safp.design import check_comparison_sources, validate_pairs

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def plan(self, args):
        text = StringIO()
        with redirect_stdout(text):
            study.execute(study.parser().parse_args(args + ["--dry-run"]))
        return text.getvalue()

    def test_independent_training_order(self):
        text = self.plan(["train", "--base", "offline"])
        self.assertLess(text.index("train_classification"), text.index("train_regression"))
        self.assertIn("--max-length 32", text)
        self.assertIn("verify_reload.py", text)
        self.assertNotIn("train_multitask.py", text)

    def test_screen_guard(self):
        path = self.root / "not_created"
        opt = ["screen", "--out", str(path)]
        self.assertIn("--max_sequences 1000", self.plan(opt))
        self.assertIn("--max_sequences 0", self.plan(opt + ["--full"]))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.plan(opt + ["--limit", "0"])
        with self.assertRaises(ValueError):
            self.plan(opt + ["--reference", "one.csv"])
        self.assertFalse(path.exists())

    def test_quick_mutation_still_checks_provenance(self):
        text = self.plan(["mutate", "--quick", "--pairs", "p", "--dataset", "d", "--out", "o"])
        self.assertIn("--require-matched-inputs", text)
        self.assertIn("--ks 1 2", text)
        self.assertIn("--generations 3", text)
        self.assertIn("04_epistasis_analysis", text)

    def test_pair_ids(self):
        path = self.root / "pairs.csv"
        for pid in ["001", "NA"]:
            path.write_text(f"pair_id,role,sequence,true_ap\n{pid},A,ACD,2\n{pid},B,ACE,1\n")
            self.assertEqual(validate_pairs(path).pair_id.tolist(), [pid, pid])

    def test_reference_ap_conflict(self):
        dataset = self.root / "reference.csv"
        dataset.write_text("sequence,AP\nARHWTV,1.7\nAEHVYG,1.2\nARHWTV,2\n")
        script = ROOT / "workflows/ab/00_validate_pairs.py"
        with patch("sys.argv", [str(script), "--pairs", str(ROOT/"examples/pairs.csv"),
                                "--dataset", str(dataset), "--out_dir", str(self.root)]):
            with self.assertRaisesRegex(ValueError, "conflicting"):
                runpy.run_path(str(script), run_name="__main__")
        self.assertFalse((self.root / "pair_sequence_audit.csv").exists())

    def test_matching_sources(self):
        x, g = self.root / "exact", self.root / "ga"
        original = {"model": {"weights": "abc"}, "pairs_sha256": "test", "saturation_verified": True,
                    "parameters": {"p_threshold": .90, "ap_threshold": 1.5}}
        for path in (x, g):
            path.mkdir()
            (path / "design_manifest.json").write_text(json.dumps(original))
        check_comparison_sources(x, g)
        for change in ({"model": {"weights": "changed"}}, {"pairs_sha256": "different"},
                       {"parameters": {"p_threshold": .8, "ap_threshold": 1.5}},
                       {"saturation_verified": False}):
            (g / "design_manifest.json").write_text(json.dumps({**original, **change}))
            with self.assertRaises(ValueError):
                check_comparison_sources(x, g)

    def test_nonstandard_reference_stops(self):
        namespace = runpy.run_path(str(ROOT / "workflows/search/02_filter_composition_and_similarity.py"))
        with self.assertRaises(ValueError):
            namespace["clean_seq"]("AC-D")
        self.assertEqual(namespace["clean_seq"](" acd "), "ACD")
