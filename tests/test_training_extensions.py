"""微型随机模型的训练/重载测试；全部序列、AP和模型仅为软件夹具。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from transformers import BertConfig, BertModel, BertTokenizer, T5Config, T5EncoderModel, T5Tokenizer

from test_integration import make_tiny_esm, prepare_artificial_data, tiny_config
from safp.features import compute_features, feature_names
from safp.runner import predict_dataframe, run_training
from safp.tokenization import encode_residue_batch


AA = "ACDEFGHIKLMNPQRSTVWY"


def make_tiny_bert(directory):
    directory.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(AA)
    (directory / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizer(vocab_file=str(directory / "vocab.txt"), do_lower_case=False)
    tokenizer.save_pretrained(directory)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=4, intermediate_size=64, max_position_embeddings=128,
                        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, pad_token_id=0)
    BertModel(config, add_pooling_layer=False).save_pretrained(directory)
    return directory, tokenizer


def make_tiny_t5(directory):
    directory.mkdir()
    corpus = directory / "synthetic_corpus.txt"
    corpus.write_text((" ".join(AA) + "\n") * 20)
    # 使用真正SentencePiece/T5Tokenizer，但词表只服务于本地测试，不是ProtT5权重。
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(directory / "spiece"),
                                  model_type="word", vocab_size=23, hard_vocab_limit=False,
                                  bos_id=-1, pad_id=0, eos_id=1, unk_id=2, minloglevel=2)
    tokenizer = T5Tokenizer(vocab_file=str(directory / "spiece.model"), extra_ids=0, legacy=True)
    tokenizer.save_pretrained(directory)
    config = T5Config(vocab_size=len(tokenizer), d_model=32, d_kv=8, d_ff=64,
                      num_layers=2, num_heads=4, dropout_rate=0.0, pad_token_id=0,
                      eos_token_id=1, decoder_start_token_id=0)
    T5EncoderModel(config).save_pretrained(directory)
    return directory, tokenizer


class TrainingExtensionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix="safp_extended_TEST_ONLY_")
        cls.root = Path(cls.temp.name)
        cls.esm = make_tiny_esm(cls.root / "esm")
        cls.bert, cls.bert_tokenizer = make_tiny_bert(cls.root / "bert")
        cls.t5, cls.t5_tokenizer = make_tiny_t5(cls.root / "t5")
        cls.data = cls.root / "data"
        cls.splits, _ = prepare_artificial_data(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_tokenizer_residue_alignment_and_no_truncation(self):
        for family, tokenizer, specials in [("protbert", self.bert_tokenizer, 2), ("prott5", self.t5_tokenizer, 1)]:
            with self.subTest(family=family):
                encoded = encode_residue_batch(tokenizer, [AA, "AFW"], 22, family)
                self.assertEqual(encoded["residue_mask"].sum(1).tolist(), [20, 3])
                self.assertEqual(encoded["attention_mask"][0].sum().item(), 20 + specials)
                with self.assertRaises(ValueError):
                    encode_residue_batch(tokenizer, [AA], 20, family)

    def test_all_families_train_save_reload_and_scaler(self):
        # 代表性路径覆盖实际训练器，而不重复model单元测试的所有笛卡尔积。
        cases = [("esm", self.esm, "frozen", "phys5_ssprop3"),
                 ("protbert", self.bert, "full", "phys5_aac20"),
                 ("prott5", self.t5, "lora", "phys5")]
        for family, model_dir, tuning, feature_mode in cases:
            with self.subTest(family=family):
                cfg = tiny_config(model_dir)
                cfg.update(data_dir=str(self.data), output_root=str(self.root / "runs"), run_name=family)
                cfg["model"].update(backbone_family=family, tuning_mode=tuning, representation_dim=24)
                cfg["features"]["mode"] = feature_mode
                cfg["training"].update(epochs=1, backbone_learning_rate=0.0002)
                run = Path(run_training(cfg))
                saved = pd.read_csv(run / "test_predictions.csv")
                predicted, _ = predict_dataframe(run, self.splits["test"], device="cpu", batch_size=4)
                for column in ["predicted_ap", "prob_safp"]:
                    np.testing.assert_allclose(saved[column], predicted[column], atol=1e-6, rtol=1e-6)
                scalers = json.loads((run / "scalers.json").read_text())
                self.assertEqual(scalers["feature_order"], feature_names(cfg))
                np.testing.assert_allclose(scalers["physchem"]["mean"],
                                           compute_features(self.splits["train"].sequence, cfg).mean(0),
                                           rtol=1e-5, atol=1e-6)
                resources = json.loads((run / "resource_metrics.json").read_text())
                self.assertIsNone(resources["peak_cuda_allocated_bytes"])
                self.assertGreater(resources["training_seconds"], 0)
                self.assertFalse(resources["resumed"])


if __name__ == "__main__":
    unittest.main()
