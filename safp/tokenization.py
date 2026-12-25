"""统一蛋白质模型的分词与残基对齐；不假设所有模型都有两个特殊 token。"""
from __future__ import annotations

from pathlib import Path

import torch
from transformers import BertTokenizer, EsmTokenizer, T5Tokenizer


def load_tokenizer(cfg, source=None, local_files_only=None):
    """训练读取所选模型的分词器，离线推理读取 run 中保存的同一分词器。"""
    model = cfg["model"]
    family = model.get("backbone_family", "esm")
    classes = {"esm": EsmTokenizer, "protbert": BertTokenizer, "prott5": T5Tokenizer}
    if family not in classes:
        raise ValueError(f"不支持的蛋白模型 family={family!r}。")
    requested_source = model["pretrained_model_name_or_path"] if source is None else source
    options = {"local_files_only": bool(model.get("local_files_only", False))
               if local_files_only is None else bool(local_files_only)}
    if source is None and model.get("revision"):
        options["revision"] = str(model["revision"])
    if family in {"protbert", "prott5"}:
        options["do_lower_case"] = False
    if family == "prott5":
        # 固定原 ProtT5 示例所用的 SentencePiece 行为，避免 tokenizer 默认版本改变。
        options["legacy"] = True
    tokenizer = classes[family].from_pretrained(str(requested_source), **options)
    if tokenizer.pad_token_id is None:
        raise ValueError("分词器没有 padding token，无法进行可靠的批量残基编码。")
    return tokenizer


def encode_residue_batch(tokenizer, sequences, max_length, backbone_family="esm"):
    """得到 token 张量与真实残基掩码，同时检查残基数量、顺序和实际编码长度。"""
    if backbone_family not in {"esm", "protbert", "prott5"}:
        raise ValueError(f"未知 backbone_family={backbone_family!r}。")
    sequences = list(sequences)
    if not sequences:
        raise ValueError("不能编码空批次。")
    # 三种官方 tokenizer 都支持逐个大写残基；ProtBert/ProtT5 必须有空格分隔。
    encoded = tokenizer([" ".join(sequence) for sequence in sequences],
                        padding=True, truncation=False, return_tensors="pt",
                        return_special_tokens_mask=True, add_special_tokens=True)
    if encoded["input_ids"].shape[1] > int(max_length):
        raise ValueError(f"实际分词长度超过 max_length={max_length}（包含该分词器的特殊 token）；"
                         "请显式提高配置上限，程序不会截断肽。")
    residue_mask = encoded["attention_mask"].bool() & ~encoded["special_tokens_mask"].bool()
    if residue_mask.sum(dim=1).tolist() != [len(sequence) for sequence in sequences]:
        raise ValueError("分词结果与真实残基数不一致，请核对 backbone_family 和配套词表。")
    if tokenizer.unk_token_id is not None and (encoded["input_ids"] == tokenizer.unk_token_id).any():
        raise ValueError("分词器生成未知标记，请检查标准氨基酸输入及配套词表。")
    for row, sequence in enumerate(sequences):
        ids = encoded["input_ids"][row][residue_mask[row]].tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)
        # SentencePiece 的 ▁ 仅表示词首空格；删除它后每个 token 应对应一个氨基酸。
        residues = [token.lstrip("▁") for token in tokens]
        if residues != list(sequence):
            raise ValueError("分词器的残基 token 顺序与输入序列不一致，不能把其输出用于残基卷积或注意力。")
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
            "residue_mask": residue_mask}


def validate_sequence_tokenization(tokenizer, sequences, max_length, backbone_family="esm", batch_size=256):
    """训练前验证所有划分的可编码性；只检查输入，不读取或利用测试标签。"""
    sequences = list(sequences)
    for start in range(0, len(sequences), batch_size):
        encode_residue_batch(tokenizer, sequences[start:start + batch_size], max_length, backbone_family)
