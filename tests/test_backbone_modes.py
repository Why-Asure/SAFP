"""三类骨干和三种训练策略的离线行为测试；微型随机权重不代表正式实验效果。"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import BertConfig, EsmConfig, T5Config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safp.config import DEFAULT_CONFIG
from safp.features import feature_names
from safp.model import PeptideModel


FAMILIES = ("esm", "protbert", "prott5")
TUNING_MODES = ("frozen", "lora", "full")


def small_config(family, tuning="lora", task="multitask", feature_mode="phys5", representation_dim=12):
    """用官方模型配置构造本地随机网络，绝不读取在线预训练权重。"""
    if family == "esm":
        backbone_config = EsmConfig(
            vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=64, pad_token_id=1,
            mask_token_id=32, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
            position_embedding_type="rotary", token_dropout=True,
        )
    elif family == "protbert":
        backbone_config = BertConfig(
            vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=64, pad_token_id=0,
            hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
        )
    else:
        backbone_config = T5Config(
            vocab_size=33, d_model=32, d_kv=8, d_ff=64, num_layers=2,
            num_decoder_layers=2, num_heads=4, dropout_rate=0.2,
            pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
        )
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update({"task": task, "seed": 73})
    cfg["model"].update({
        "backbone_family": family, "tuning_mode": tuning,
        "pretrained_model_name_or_path": "unused-offline-test-model",
        "backbone_config": backbone_config.to_dict(), "esm_config": None,
        "local_files_only": True, "layer_index": -1,
        "ablation_mode": "Full+Phys", "representation_dim": representation_dim,
        "cnn_channels": 4, "head_hidden_dim": 8, "head_dropout": 0.0,
        "lora_r": 2, "lora_alpha": 4, "lora_dropout": 0.0, "max_length": 16,
    })
    cfg["features"] = {"mode": feature_mode, "external_ss_csv": None, "external_ss_source": None}
    return cfg


def small_batch(family, feature_width):
    """模拟各分词器的特殊位置；所有模型只对真实残基池化。"""
    if family == "esm":
        ids = [[0, 4, 5, 6, 7, 8, 2, 1], [0, 9, 10, 11, 2, 1, 1, 1]]
        attention = [[1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0, 0, 0]]
        residues = [[0, 1, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0]]
    elif family == "protbert":
        ids = [[2, 4, 5, 6, 7, 8, 3, 0], [2, 9, 10, 11, 3, 0, 0, 0]]
        attention = [[1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0, 0, 0]]
        residues = [[0, 1, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0]]
    else:
        ids = [[4, 5, 6, 7, 8, 1, 0, 0], [9, 10, 11, 1, 0, 0, 0, 0]]
        attention = [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]]
        residues = [[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]]
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
        "residue_mask": torch.tensor(residues, dtype=torch.bool),
        "physchem": torch.linspace(-0.4, 0.6, steps=2 * feature_width).reshape(2, feature_width),
    }


def downstream_state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()
            if not name.startswith("esm.")}


class BackboneModesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_seed_keeps_downstream_initialization_paired_across_tuning_modes(self):
        for family in FAMILIES:
            reference = None
            for index, tuning in enumerate(TUNING_MODES):
                with self.subTest(family=family, tuning=tuning):
                    # 全局随机状态刻意不同，仍应按相同 cfg.seed 独立初始化下游部分。
                    torch.manual_seed(100 + index)
                    cfg = small_config(family, tuning=tuning)
                    model = PeptideModel(cfg, initialize_pretrained=False)
                    current = downstream_state(model)
                    self.assertTrue(current)
                    if reference is None:
                        reference = current
                    else:
                        self.assertEqual(current.keys(), reference.keys())
                        for name in current:
                            torch.testing.assert_close(current[name], reference[name], atol=0.0, rtol=0.0,
                                                       msg=f"{family}/{tuning} changed downstream initialization: {name}")

    def test_gradient_and_parameter_updates_match_each_tuning_strategy(self):
        for family in FAMILIES:
            for tuning in TUNING_MODES:
                with self.subTest(family=family, tuning=tuning):
                    torch.manual_seed(42)
                    cfg = small_config(family, tuning=tuning)
                    model = PeptideModel(cfg, initialize_pretrained=False)
                    model.train()
                    batch = small_batch(family, len(feature_names(cfg)))
                    backbone_before = {name: value.detach().clone() for name, value in model.esm.named_parameters()}
                    downstream_before = downstream_state(model)
                    if tuning == "frozen":
                        self.assertFalse(model.esm.training)
                        self.assertTrue(all(not p.requires_grad for p in model.esm.parameters()))
                        self.assertFalse(any(module.training for module in model.esm.modules()))
                    elif tuning == "lora":
                        trainable_names = [name for name, value in model.esm.named_parameters() if value.requires_grad]
                        self.assertTrue(trainable_names)
                        self.assertTrue(all("lora_" in name for name in trainable_names))
                    else:
                        self.assertTrue(all(p.requires_grad for p in model.esm.parameters()))
                        self.assertFalse(any("lora_" in name for name, _ in model.esm.named_parameters()))
                    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.02)
                    prediction = model(**batch)
                    loss = F.cross_entropy(prediction["class_logits"], torch.tensor([0, 1]))
                    loss = loss + F.mse_loss(prediction["regression"], torch.tensor([0.3, -0.2]))
                    loss.backward()
                    downstream_parameters = [value for name, value in model.named_parameters() if not name.startswith("esm.")]
                    self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in downstream_parameters))
                    if tuning == "frozen":
                        self.assertTrue(all(p.grad is None for p in model.esm.parameters()))
                    elif tuning == "lora":
                        self.assertTrue(all(p.grad is None for name, p in model.esm.named_parameters() if "lora_" not in name))
                        # LoRA A 的首步梯度可能为零；零初始化 B 仍应至少有一项获得非零梯度。
                        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad).item()
                                            for name, p in model.esm.named_parameters() if "lora_" in name))
                    else:
                        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad).item()
                                            for p in model.esm.parameters()))
                    optimizer.step()
                    changed = [name for name, value in model.esm.named_parameters()
                               if not torch.equal(value.detach(), backbone_before[name])]
                    if tuning == "frozen":
                        self.assertFalse(changed)
                    elif tuning == "lora":
                        self.assertTrue(changed)
                        self.assertTrue(all("lora_" in name for name in changed))
                    else:
                        self.assertTrue(changed)
                    after = downstream_state(model)
                    self.assertTrue(any(not torch.equal(after[name], downstream_before[name]) for name in after))

    def test_all_families_and_tasks_reload_with_dynamic_explicit_features(self):
        cases = (("classification", "phys5", "frozen"),
                 ("regression", "phys5_ssprop3", "full"),
                 ("multitask", "phys5_aac20", "lora"))
        for family in FAMILIES:
            for task, mode, tuning in cases:
                with self.subTest(family=family, task=task, features=mode, tuning=tuning):
                    cfg = small_config(family, task=task, feature_mode=mode, tuning=tuning)
                    width = len(feature_names(cfg))
                    model = PeptideModel(cfg, initialize_pretrained=False).eval()
                    batch = small_batch(family, width)
                    with torch.no_grad():
                        original = model(**batch)
                    expected_width = 12 + 3 * 4 + width
                    self.assertEqual(tuple(original["features"].shape), (2, expected_width))
                    self.assertEqual(model.feature_dim, expected_width)
                    self.assertEqual(tuple(original["attention"].shape), (2, 8))
                    torch.testing.assert_close(original["attention"].sum(dim=1), torch.ones(2))
                    self.assertTrue(torch.equal(original["attention"][~batch["residue_mask"]],
                                                torch.zeros_like(original["attention"][~batch["residue_mask"]])))
                    if task == "classification":
                        self.assertEqual(tuple(original["class_logits"].shape), (2, 2))
                        self.assertIsNone(original["regression"])
                    elif task == "regression":
                        self.assertIsNone(original["class_logits"])
                        self.assertEqual(tuple(original["regression"].shape), (2,))
                    else:
                        self.assertEqual(tuple(original["class_logits"].shape), (2, 2))
                        self.assertEqual(tuple(original["regression"].shape), (2,))
                    restored_cfg = copy.deepcopy(cfg)
                    restored_cfg["model"]["backbone_config"] = model.export_backbone_config()
                    restored = PeptideModel(restored_cfg, initialize_pretrained=False)
                    restored.load_state_dict(model.state_dict(), strict=True)
                    restored.eval()
                    with torch.no_grad():
                        reloaded = restored(**batch)
                    for key, values in original.items():
                        if values is None:
                            self.assertIsNone(reloaded[key])
                        else:
                            torch.testing.assert_close(values, reloaded[key], atol=0.0, rtol=0.0)

    def test_representation_dimension_is_configurable_for_each_backbone(self):
        for family in FAMILIES:
            for dimension in (None, 7):
                with self.subTest(family=family, dimension=dimension):
                    cfg = small_config(family, representation_dim=dimension)
                    model = PeptideModel(cfg, initialize_pretrained=False).eval()
                    with torch.no_grad():
                        result = model(**small_batch(family, 5))
                    expected = (32 if dimension is None else dimension) + 3 * 4 + 5
                    self.assertEqual(tuple(result["features"].shape), (2, expected))
                    self.assertEqual(model.feature_dim, expected)


if __name__ == "__main__":
    unittest.main()
