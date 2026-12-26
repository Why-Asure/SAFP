# 模块说明开头：这些是小型离线工程测试，人工肽和AP仅用于验证程序行为。
# 给出从项目目录发现并运行全部unittest测试的命令。
# 说明采用随机初始化的微型ESM检查真实前向、梯度和保存恢复，不能证明正式预测性能。
"""小型离线工程测试；所有肽序列/AP均为人工测试夹具，不是实验结果。

运行：python -m unittest discover -s tests -v
测试创建随机初始化的小型 ESM，仅用于检查代码、梯度、保存与重载。
"""  # 结束测试模块说明字符串。
from __future__ import annotations  # 延迟类型注解求值，便于使用Path、dict等注解描述测试夹具接口。

import copy  # 导入深拷贝，构造错误数据或中断配置时不修改正常参照对象。
import json  # 导入JSON解析，用于检查训练输出的指标文件能够被读取。
import sys  # 导入sys，必要时把项目根目录加入Python模块搜索路径。
import tempfile  # 导入临时目录工具，测试模型和数据会与正式实验隔离并在结束后清理。
import unittest  # 导入Python标准unittest测试框架，提供测试用例与断言。
from pathlib import Path  # 导入Path，以可移植的方式构造临时文件和项目路径。
from unittest.mock import patch  # 导入patch，用临时替换保存函数模拟中断，不真正杀死进程或损坏文件。

import numpy as np  # 导入NumPy，用于验证标准化参数和逐样本预测的数值一致性。
import pandas as pd  # 导入pandas，创建和读取人工CSV测试表。
import torch  # 导入PyTorch，创建小型网络、张量并检查自动微分状态。
from transformers import EsmConfig, EsmModel, EsmTokenizer  # 导入ESM结构、编码器和分词器，在本地构造无需下载的测试模型。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 从当前测试文件位置定位上一级项目根目录。
if str(PROJECT_ROOT) not in sys.path:  # 检查Python是否已能从项目根目录导入safp包。
    sys.path.insert(0, str(PROJECT_ROOT))  # 若没有则将项目目录加到搜索路径最前面，支持从tests目录直接启动测试。

from safp.config import load_config  # 导入默认配置加载函数，让测试从正式配置结构出发，仅缩小模型与训练规模。
from safp.model import PeptideModel  # 导入正式PeptideModel，测试的是交付实现而不是另写一份假模型。
from safp.losses import TaskObjective, classification_probabilities, evidential_classification_loss  # 导入正式损失模块、概率转换和EDL函数，分别验证组合损失与证据数学。
from safp.data import (compute_physchem, load_prepared_splits, normalize_sequence,  # 开始导入数据处理函数，覆盖理化计算、划分读取和序列规范化。
                       read_peptide_table, save_prepared_splits, validate_splits)  # 继续导入原始数据读取、标准划分保存及跨集合核查函数。


def make_tiny_esm(directory: Path) -> Path:  # 定义本地微型ESM夹具创建函数，返回模型目录路径。
    """在临时目录创建有真实 ESM 前向过程的微型模型，不访问网络。"""  # 说明该模型使用真正ESM前向计算，但规模很小且不会联网。
    directory.mkdir(parents=True, exist_ok=True)  # 建立临时模型目录及缺失父目录；允许同一夹具目录已存在。
    vocab = [  # 开始列出与ESM分词器兼容的词表顺序。
        "<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V",  # 列出前四个特殊token和部分氨基酸，索引决定后续pad/mask设置。
        "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y",  # 继续加入标准氨基酸token，保证测试肽可逐残基编码。
        "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-",  # 补充余下氨基酸与扩展字符；正式数据入口仍会拒绝非标准残基。
        "<null_1>", "<mask>",  # 加入ESM保留token和mask token，mask的索引为32。
    ]  # 结束词表列表，共33个token。
    (directory / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")  # 将词表逐行写成vocab.txt，作为本地EsmTokenizer的输入文件。
    tokenizer = EsmTokenizer(vocab_file=str(directory / "vocab.txt"))  # 从刚写出的词表初始化ESM分词器，不使用远程缓存。
    tokenizer.save_pretrained(directory)  # 把分词器及其配置保存到模型目录，模拟正式模型目录的加载方式。
    config = EsmConfig(  # 开始配置用于测试的微型ESM结构。
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,  # 设置33个词表项、32维隐藏表示、2个Transformer层，显著缩小计算量。
        num_attention_heads=4, intermediate_size=64, max_position_embeddings=128,  # 设置4个注意力头、64维前馈层和128位置上限，仍执行完整ESM结构。
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,  # 关闭ESM内部两种dropout，使基础前向比较更容易严格复现。
        pad_token_id=1, mask_token_id=32, position_embedding_type="rotary",  # 指定pad索引1、mask索引32，并使用与ESM2一致的rotary位置编码类型。
        token_dropout=True, emb_layer_norm_before=False,  # 保留ESM的token_dropout机制，关闭嵌入前LayerNorm，覆盖实际编码器的相应路径。
    )  # 结束微型ESM配置对象的创建。
    torch.manual_seed(17)  # 固定微型骨干初始化随机种子，确保不同测试复建的初始权重可重复。
    EsmModel(config, add_pooling_layer=False).save_pretrained(directory)  # 随机初始化微型EsmModel并保存完整权重；关闭未使用的pooler，这不是预训练科研模型。
    return directory  # 返回本地目录，供后续模型和分词器从该位置加载。


def tiny_config(model_dir: Path, task: str = "multitask") -> dict:  # 定义缩小版配置生成函数，支持三种任务且默认联合任务。
    cfg = load_config(None, task=task)  # 从正式默认配置读取指定任务，保留配置项结构及默认训练逻辑。
    cfg["model"].update({  # 开始覆盖模型规模和本地模型来源，缩短工程测试时间。
        "pretrained_model_name_or_path": str(model_dir), "layer_index": -1,  # 改用临时微型ESM目录并选末层表示。
        "ablation_mode": "Full+Phys", "lora_r": 2, "lora_alpha": 4,  # 保持Full+Phys特征组合，但把LoRA秩/缩放缩小到2和4。
        "lora_dropout": 0.0, "cnn_channels": 8, "head_hidden_dim": 16,  # 关闭LoRA dropout，把每支CNN缩到8通道、预测头隐藏层缩到16维。
        "head_dropout": 0.0, "local_files_only": True, "max_length": 32,  # 关闭预测头dropout、禁止联网、限制最大编码长度32，适配人工短肽。
    })  # 结束模型子配置更新。
    cfg["training"].update({  # 开始覆盖训练设置，使每个往返测试只运行两轮。
        "epochs": 2, "train_batch_size": 3, "eval_batch_size": 4,  # 设2个epoch，训练batch3、评估batch4，便于制造不整除批次的边界情况。
        "gradient_accumulation_steps": 2, "learning_rate": 0.001,  # 每2个微批次累积一次梯度，测试末尾不足累积组；学习率0.001用于短程流程检查。
        "weight_decay": 0.0, "warmup_ratio": 0.0, "patience": 3,  # 关闭weight decay和warmup，把早停patience设3以保证两轮都能执行。
        "num_workers": 0, "device": "cpu", "mixed_precision": "no",  # 使用单进程数据加载、CPU和全精度，避免测试依赖GPU硬件。
        "cpu_threads": 1,  # CPU只开1个线程，减少小型测试的线程开销和数值差异。
    })  # 结束训练子配置更新。
    cfg["output"].update({"plots": False, "save_attention": False})  # 关闭绘图和默认attention文件输出；预测往返测试会单独请求attention记录。
    return cfg  # 返回已经缩小、可快速训练的测试配置。


def make_tensor_batch(tokenizer: EsmTokenizer, sequences: list[str]) -> dict:  # 定义把一组测试肽转成正式模型输入张量的辅助函数。
    encoded = tokenizer(  # 调用ESM分词器，为不同长度序列生成批次token。
        sequences, padding=True, return_tensors="pt", return_special_tokens_mask=True,  # 启用批内padding、返回PyTorch张量和special_tokens_mask，以构造真实残基mask。
    )  # 结束分词器调用。
    residue_mask = encoded["attention_mask"].bool() & ~encoded["special_tokens_mask"].bool()  # 将非padding位置与非特殊token位置取交集，只有氨基酸位置为True。
    return {  # 开始组装直接传给PeptideModel的输入字典。
        "input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],  # 传入token编号与ESM编码时使用的padding掩码。
        "residue_mask": residue_mask, "physchem": torch.zeros(len(sequences), 5),  # 传入残基掩码和[B,5]零理化特征；此处只测模型结构，不评估物理意义。
    }  # 结束测试输入字典。


def artificial_splits() -> dict[str, pd.DataFrame]:  # 定义人工数据划分夹具，返回train/val/test三个DataFrame。
    """AP 是人工构造的测试数值，不能用于论文或真实性能展示。"""  # 再次声明AP仅为人工测试数值，不可当作论文指标来源。
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"  # 列出20种标准氨基酸，后续每个残基生成一条不同序列。
    frame = pd.DataFrame({  # 开始创建20条人工样本的数据表。
        "sample_id": [f"synthetic_{i:03d}" for i in range(20)],  # 创建带synthetic前缀的唯一编号，明确这些样本的测试身份。
        "sequence": ["AFW" + aa for aa in amino_acids],  # 将固定AFW前缀与不同氨基酸拼接，得到20条不同的合法短肽。
        "ap": [1.0 + 0.02 * (i % 5) if i % 2 == 0 else 1.8 + 0.03 * (i % 7) for i in range(20)],  # 交替生成低于与高于1.5的人工AP，以便各划分具有两类标签。
    })  # 结束人工数据表创建。
    # 测试集极端 AP 用于确认 target scaler 绝不见到测试集。  # 原注释解释极端AP的用途：检查目标标准化器是否错误读取测试集。
    frame.loc[19, "ap"] = 100.0  # 只把最后一条、属于测试集的AP设为100；这不是物理实验值。
    frame["label"] = (frame.ap > 1.5).astype(int)  # 按AP严格大于1.5构造0/1类别，沿用正式数据标签规则。
    return {"train": frame.iloc[:11].copy().reset_index(drop=True),  # 前11条复制为训练集，并重置索引避免切片索引影响后续逐行访问。
            "val": frame.iloc[11:15].copy().reset_index(drop=True),  # 接下来的4条作为验证集，保持独立副本与连续索引。
            "test": frame.iloc[15:].copy().reset_index(drop=True)}  # 最后5条作为测试集，其中包含极端AP100用于泄漏检查。


def prepare_artificial_data(directory: Path) -> tuple[dict, dict]:  # 定义将人工划分保存成正式manifest格式的辅助函数。
    splits = artificial_splits()  # 先生成内存中的人工train/val/test数据表。
    manifest = save_prepared_splits(  # 调用正式保存函数，测试实际CSV与manifest输出流程。
        splits, directory, threshold=1.5, protocol="synthetic_smoke_test",  # 传入人工划分、输出目录和1.5阈值，协议明确命名synthetic_smoke_test。
        source_files=[], preparation_options={"artificial_test_fixture": True},  # 无真实源数据文件，准备选项明确标记artificial_test_fixture=True。
    )  # 结束标准划分与manifest保存调用。
    return splits, manifest  # 返回内存划分及manifest，供断言比较磁盘内容和原始夹具。


class ModelPropertiesTest(unittest.TestCase):  # 定义模型性质测试类，所有test_方法由unittest自动发现。
    @classmethod  # 把初始化方法设为类方法，使多个模型测试共用一份临时骨干。
    def setUpClass(cls):  # 定义此测试类开始前执行一次的准备步骤。
        torch.set_num_threads(1)  # 限制PyTorch使用1个CPU线程，提高小型测试稳定性与速度。
        cls.temp = tempfile.TemporaryDirectory(prefix="safp_model_test_")  # 创建独立临时目录，名字前缀标识模型测试资源。
        cls.model_dir = make_tiny_esm(Path(cls.temp.name) / "tiny_esm")  # 在该目录建立并保存微型ESM骨干。
        cls.tokenizer = EsmTokenizer.from_pretrained(cls.model_dir, local_files_only=True)  # 从本地微型目录加载分词器，并显式禁止联网。

    @classmethod  # 把清理方法设为类方法，与setUpClass的共享资源对应。
    def tearDownClass(cls):  # 定义全部模型性质测试结束后执行的清理步骤。
        cls.temp.cleanup()  # 删除本类临时模型与输出，避免测试权重混入正式实验目录。

    def test_padding_invariance_and_residue_attention(self):  # 测试同一肽在不同batch长度下预测一致，且池化权重只覆盖真实残基。
        model = PeptideModel(tiny_config(self.model_dir)).eval()  # 创建正式PeptideModel的微型版本并切到eval，关闭训练dropout。
        small = make_tensor_batch(self.tokenizer, ["ACDFW"])  # 构造只包含ACDFW的单样本批次，padding长度较短。
        mixed = make_tensor_batch(self.tokenizer, ["ACDFW", "MKTLLPQRWWY"])  # 把同一ACDFW与更长肽放在同一批次，制造更多padding位置。
        with torch.no_grad():  # 本测试仅比较前向结果，关闭梯度记录降低开销。
            single = model(**small)  # 计算短肽单独输入时的模型输出。
            batch = model(**mixed)  # 计算短肽与长肽混合输入时的模型输出。
        for key in ("class_logits", "regression", "features"):  # 依次检查分类分数、回归值和融合特征三类输出。
            torch.testing.assert_close(single[key][0], batch[key][0], atol=3e-6, rtol=3e-5)  # 比较两个批次中同一短肽的结果，允许很小浮点误差，检验padding不改变有效表示。
        attention = batch["attention"]  # 取混合批次的可学习残基注意力权重。
        if attention.ndim == 3:  # 兼容可能带尾部单维的注意力输出形式。
            attention = attention.squeeze(-1)  # 若为[B,L,1]则压成[B,L]，不改变权重数值。
        self.assertEqual(tuple(attention.shape), tuple(mixed["residue_mask"].shape))  # 要求注意力形状与残基mask完全一致，保证每个权重有对应位置。
        torch.testing.assert_close(attention.sum(dim=1), torch.ones(2), atol=1e-6, rtol=1e-6)  # 检查两条肽各自沿位置求和均为1，即Softmax按单条序列归一化。
        self.assertTrue(torch.equal(attention[~mixed["residue_mask"]], torch.zeros_like(attention[~mixed["residue_mask"]])))  # 检查所有非残基位置权重严格为0，覆盖BOS/EOS/PAD排除逻辑。

    def test_trainable_lora_and_frozen_backbone(self):  # 测试LoRA确实得到梯度，同时冻结的预训练骨干不被更新。
        model = PeptideModel(tiny_config(self.model_dir)).train()  # 创建微型模型并切换训练模式，允许各训练分支计算梯度。
        batch = make_tensor_batch(self.tokenizer, ["ACDFW", "KWLRGP"])  # 构造两条不同长度肽的模型输入。
        frozen = {name: tensor.detach().clone() for name, tensor in model.named_parameters() if not tensor.requires_grad}  # 为所有冻结参数保存数值副本，用于优化前后逐位比较。
        self.assertTrue(frozen)  # 断言冻结参数集合非空，防止测试因全部参数都可训练而失去意义。
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)  # 只把requires_grad=True的参数交给AdamW；关闭weight decay便于检查更新来源。
        lora_gradient_total = 0.0  # 初始化LoRA梯度总量统计，判断适配器是否实际参与学习。
        for _ in range(2):  # 执行两次更新，覆盖LoRA零初始化一侧首步梯度可能特殊的情况。
            optimizer.zero_grad(set_to_none=True)  # 每步前清空已有梯度，避免上一轮累积影响断言。
            output = model(**batch)  # 执行带LoRA和两个任务头的前向传播。
            loss = torch.nn.functional.cross_entropy(output["class_logits"], torch.tensor([0, 1]))  # 用人工0/1标签计算分类交叉熵。
            loss = loss + torch.nn.functional.mse_loss(output["regression"].reshape(-1), torch.tensor([-0.5, 0.8]))  # 再加入人工连续目标的MSE，使分类与回归两条路径同时参与反向传播。
            loss.backward()  # 对联合目标反向传播，生成各可训练参数梯度。
            lora_gradient_total += sum(  # 开始累加所有LoRA参数梯度的绝对值总和。
                float(p.grad.abs().sum()) for name, p in model.named_parameters()  # 遍历带名字的参数，并对有效梯度取绝对值求和转成普通数。
                if "lora_" in name and p.grad is not None  # 只纳入名字含lora_且梯度非None的参数，排除无梯度或其他分支。
            )  # 结束本步LoRA梯度总量累加。
            optimizer.step()  # 执行AdamW更新，随后继续下一步。
        self.assertGreater(lora_gradient_total, 0.0)  # 要求两步累计LoRA梯度大于0，证明适配器未被意外冻结或绕过。
        for name, tensor in model.named_parameters():  # 遍历所有模型参数，准备检查原骨干冻结部分。
            if name in frozen:  # 只对优化前记录过的冻结参数做不变性断言。
                self.assertFalse(tensor.requires_grad)  # 要求其requires_grad仍为False，未被训练流程意外解除冻结。
                self.assertIsNone(tensor.grad)  # 要求冻结参数没有梯度张量。
                self.assertTrue(torch.equal(tensor, frozen[name]), msg=f"frozen parameter changed: {name}")  # 要求冻结参数数值与更新前逐位一致，失败信息指出具体参数名。

    def test_three_tasks_and_optional_ablation_shapes(self):  # 测试三项任务与五种消融模式的输出结构和特征维度。
        batch = make_tensor_batch(self.tokenizer, ["ACDFW", "KWLRGP"])  # 构造两条肽的共同输入，用于15种任务/模式组合。
        for task in ("classification", "regression", "multitask"):  # 逐一测试分类、回归、联合任务。
            for mode, width in (("A", 32), ("B", 56), ("C", 32), ("Full", 56), ("Full+Phys", 61)):  # 给出微型结构对应维度：D=32、三支CNN共24维，带理化特征再加5维。
                with self.subTest(task=task, mode=mode):  # 把每个任务/模式组合标为子测试，失败时能定位具体组合。
                    cfg = tiny_config(self.model_dir, task)  # 生成该任务的微型配置。
                    cfg["model"]["ablation_mode"] = mode  # 将消融模式覆盖为本轮待测试模式。
                    output = PeptideModel(cfg).eval()(**batch)  # 建模、切eval并立即执行前向，使用正式结构选择分支。
                    self.assertEqual(tuple(output["features"].shape), (2, width))  # 断言输出features形状等于batch2和该消融模式的预期维度。
                    self.assertEqual(output["class_logits"] is None, task == "regression")  # 只有纯回归应没有分类头输出；其余任务必须有分类分数。
                    self.assertEqual(output["regression"] is None, task == "classification")  # 只有纯分类应没有回归输出；其余任务必须有连续值。
                    self.assertEqual(output["attention"] is None, mode in {"A", "B"})  # A/B为均值池化，应返回attention=None；其他模式应有可学习权重。

    def test_offline_full_checkpoint_rebuild(self):  # 测试完整checkpoint与保存结构能在骨干原路径不存在时离线重建。
        cfg = tiny_config(self.model_dir)  # 生成联合任务的微型配置。
        model = PeptideModel(cfg).eval()  # 创建原模型并切到评估模式，使保存前后结果可直接比较。
        batch = make_tensor_batch(self.tokenizer, ["ACDFW", "WWYKP"])  # 构造两条肽的固定输入。
        with torch.no_grad():  # 关闭梯度，只记录原模型的基准前向结果。
            before = model(**batch)  # 保存前向结果字典作为重建后比较参照。
        checkpoint = Path(self.temp.name) / "full_state.pt"  # 在临时目录指定完整state_dict文件位置。
        torch.save(model.state_dict(), checkpoint)  # 保存模型所有参数状态，而不是只保存LoRA或某个任务头。
        cfg["model"]["esm_config"] = model.export_esm_config()  # 将原模型ESM结构字典加入配置，离线重建不再依赖远程配置。
        # 故意指向不存在的骨干路径：只允许凭 config+完整 state_dict 重建。  # 原注释说明下一步故意破坏骨干来源路径，以验证完整保存足够恢复。
        cfg["model"]["pretrained_model_name_or_path"] = str(Path(self.temp.name) / "missing_backbone")  # 将预训练来源改成不存在的目录，排除测试暗中重读原骨干的可能。
        restored = PeptideModel(cfg, initialize_pretrained=False).eval()  # 按保存结构初始化同形网络，显式关闭预训练加载并切到eval。
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)  # 以weights_only加载完整参数，strict=True要求所有键和形状匹配。
        with torch.no_grad():  # 关闭梯度准备计算重建模型的输出。
            after = restored(**batch)  # 用与保存前完全相同的输入得到恢复后输出。
        for key in ("class_logits", "regression", "features", "attention"):  # 依次比较分类、回归、融合特征和注意力四类结果。
            torch.testing.assert_close(before[key], after[key], atol=0.0, rtol=0.0)  # 绝对/相对容差均设0，要求完整加载前后逐位相同。


class ObjectivePropertiesTest(unittest.TestCase):  # 定义损失函数与任务权重的性质测试类。
    def test_all_multitask_frameworks_have_finite_gradients(self):  # 测试四种联合框架均产生有限损失，并能向共享特征和任务头传播梯度。
        for framework in ("WeightedSum", "EqualWeight", "Uncertainty", "GradNorm"):  # 循环测试固定加权、等权、Uncertainty和GradNorm。
            with self.subTest(framework=framework):  # 为每个框架建立子测试，方便定位失败框架。
                torch.manual_seed(29)  # 每个框架重置同一随机种子，保证输入和线性头初始化一致。
                cfg = load_config(None, task="multitask")  # 加载联合任务的默认配置。
                cfg["loss"]["framework"] = framework  # 把当前联合框架设成循环中的待测试项。
                objective = TaskObjective(cfg).train()  # 创建正式TaskObjective并置训练模式，启用需要训练图的GradNorm分支。
                features = torch.randn(4, 7, requires_grad=True)  # 人工构造4条样本、7维共享特征，并启用梯度，隔离测试损失逻辑。
                classification_head = torch.nn.Linear(7, 2)  # 创建7维到2类分数的简单分类头。
                regression_head = torch.nn.Linear(7, 1)  # 创建7维到1个数值的简单回归头。
                output = {  # 开始构造与正式模型一致的输出字典结构。
                    "class_logits": classification_head(features),  # 将共享特征通过分类头，得到[4,2]分数。
                    "regression": regression_head(features).squeeze(-1),  # 将共享特征通过回归头，并压成[4]连续预测。
                    "features": features,  # 保留共享特征本体，供GradNorm对该表示求梯度。
                }  # 结束人工模型输出字典。
                total, details = objective(output, torch.tensor([0, 1, 0, 1]), torch.tensor([-1.0, 0.5, -0.2, 1.1]))  # 用人工类别和连续目标调用正式联合损失，不依赖真实肽数据。
                self.assertTrue(torch.isfinite(total))  # 断言总损失为有限数，不含NaN或无穷。
                self.assertTrue(torch.isfinite(details["monitor_loss"]))  # 断言日志中的未动态加权损失和也为有限数。
                total.backward()  # 对总损失反向传播，实际检验自动微分链路。
                for tensor in (features, classification_head.weight, regression_head.weight):  # 依次检查共享特征、分类头权重和回归头权重。
                    self.assertIsNotNone(tensor.grad)  # 每个检查对象都必须获得梯度，避免某任务分支被意外断开。
                    self.assertTrue(torch.isfinite(tensor.grad).all())  # 检查梯度所有元素有限，发现数值异常即失败。
                    self.assertGreater(float(tensor.grad.abs().sum()), 0.0)  # 检查梯度绝对值和大于0，避免虽有梯度张量但整条路径恒为0。
                if framework == "Uncertainty":  # 仅对Uncertainty框架检查其特定可学习参数。
                    self.assertIsNotNone(objective.log_variances.grad)  # 要求两个log variance获得梯度，证明权重参数已加入总损失图。
                if framework == "GradNorm":  # 仅对GradNorm框架检查其动态权重状态。
                    self.assertIsNotNone(objective.gradnorm_raw_weights.grad)  # 要求GradNorm原始权重获得梯度，证明平衡罚项能训练这些参数。
                    torch.testing.assert_close(objective.task_weights().sum(), torch.tensor(2.0))  # 要求实际任务权重之和为2，验证Softplus后的归一化约束。
                    self.assertTrue(bool(objective.has_initial_losses))  # 要求首次任务损失已保存，验证相对训练速度的参照建立成功。
                # 验证时不应需要 features 的 autograd 图。  # 原注释指出验证阶段不应该依赖共享特征autograd图。
                objective.eval()  # 将objective切换到eval，关闭训练专用的GradNorm梯度求导。
                with torch.no_grad():  # 完全关闭梯度记录，模拟验证/推理环境。
                    eval_total, _ = objective(output, torch.tensor([0, 1, 0, 1]), torch.tensor([-1.0, 0.5, -0.2, 1.1]))  # 在同一人工输出上再次计算评估损失，检查无梯度时不会错误调用autograd.grad。
                self.assertTrue(torch.isfinite(eval_total))  # 要求评估总损失仍有限，确认四个框架的eval路径可用。

    def test_edl_probabilities_and_evidence_direction(self):  # 测试EDL概率归一化、不确定性范围和错误证据的损失方向。
        raw = torch.tensor([[0.0, 0.0], [1000.0, -1000.0], [-1000.0, 1000.0]], requires_grad=True)  # 构造零分数与极端正负分数三条样本，检查证据计算的数值稳定性。
        probability, uncertainty = classification_probabilities(raw, "edl")  # 使用正式EDL概率转换函数得到概率和u。
        self.assertTrue(torch.isfinite(probability).all())  # 要求所有类别概率都为有限值。
        self.assertTrue(torch.isfinite(uncertainty).all())  # 要求所有EDL不确定性都为有限值。
        torch.testing.assert_close(probability.sum(dim=1), torch.ones(3))  # 要求每条样本两类概率之和为1。
        self.assertTrue(((uncertainty > 0) & (uncertainty <= 1)).all())  # 要求u处于(0,1]，与alpha≥1的二分类定义一致。
        self.assertGreater(float(uncertainty[0]), float(uncertainty[1]))  # 要求零证据附近样本的u大于高证据样本，检验总证据增加时不确定性下降。
        good = evidential_classification_loss(torch.tensor([[5.0, -5.0]]), torch.tensor([0]), 1.0)  # 为真实类别0构造有利证据，计算EDL损失作为正确方向参照。
        bad = evidential_classification_loss(torch.tensor([[-5.0, 5.0]]), torch.tensor([0]), 1.0)  # 在同一真实类别下把证据反向给错误类别，计算错误方向损失。
        self.assertLess(float(good), float(bad))  # 要求支持真实类别的证据损失更小，验证标签和证据方向未写反。
        cfg = load_config(None, task="classification")  # 加载单分类配置以检查EDL作为实际训练objective的接口。
        cfg["loss"]["classification_loss"] = "edl"  # 把分类损失类型切换为edl。
        objective = TaskObjective(cfg)  # 创建EDL分类损失模块。
        total, _ = objective({"class_logits": raw}, torch.tensor([0, 0, 1]), epoch=1)  # 用三条分数与对应人工标签、epoch1计算完整分类训练目标。
        total.backward()  # 对EDL目标执行反向传播。
        self.assertTrue(torch.isfinite(raw.grad).all())  # 要求原始分类分数的梯度全部有限，覆盖极端分数下的可训练性。


class DataContractTest(unittest.TestCase):  # 定义数据契约测试类，检查预处理是否拒绝不适合实验的输入。
    def test_unknown_residues_and_conflicting_ap_are_rejected(self):  # 测试空白规范化、未知残基、冲突AP以及误用二分类label的处理。
        self.assertEqual(normalize_sequence(" ac d\nf "), "ACDF")  # 要求大小写、空格和换行清理得到ACDF，不删除任何真实氨基酸。
        with self.assertRaises(ValueError):  # 声明下一步应抛出ValueError，若未抛出则测试失败。
            normalize_sequence("ACXWF")  # 输入含非标准X的序列，验证程序不会直接删除X后改变肽。
        with tempfile.TemporaryDirectory(prefix="safp_data_test_") as tmp:  # 建立自动清理的临时目录，容纳各类错误CSV。
            path = Path(tmp) / "conflict.csv"  # 指定冲突AP测试CSV路径。
            pd.DataFrame({"Feature": ["ACDF", "ACDF"], "Label": [1.2, 2.1]}).to_csv(path, index=False)  # 写入两条完全相同序列但AP分别为1.2/2.1的数据，制造标签冲突。
            with self.assertRaises(ValueError):  # 声明默认数据读取应拒绝这种冲突。
                read_peptide_table(path)  # 调用正式读取函数，确认需要显式处理冲突而不任意保留一个值。
            path = Path(tmp) / "binary_only.csv"  # 切换到只有0/1类别标签的测试CSV。
            pd.DataFrame({"sequence": ["ACDF", "WWYW"], "label": [0, 1]}).to_csv(path, index=False)  # 写入合法序列与二元label，缺少真实连续AP。
            with self.assertRaises(ValueError):  # 声明把二元label当AP的情况必须被拒绝。
                read_peptide_table(path)  # 调用正式读取函数，验证回归目标识别不会误用分类标签。
            path = Path(tmp) / "valid_na_peptide.csv"  # 指定合法二肽NA的测试文件。
            pd.DataFrame({"sequence": ["NA", "WWY"], "AP": [1.2, 2.1]}).to_csv(path, index=False)  # 写入NA和另一条合法肽，检验pandas常见缺失值标记不会吞掉NA序列。
            frame, _ = read_peptide_table(path)  # 读取该文件，得到规范数据表。
            self.assertEqual(frame.sequence.iloc[0], "NA")  # 要求第一条序列仍为字符串NA，证明合法肽未被识别成空值。

    def test_overlap_cluster_leakage_and_file_tamper_are_rejected(self):  # 测试跨集合重复、簇泄漏和CSV被修改后的哈希验证。
        splits = artificial_splits()  # 生成一套正常、互不重复的人工划分。
        bad = copy.deepcopy(splits)  # 深拷贝一份错误用例，避免污染正常参照划分。
        bad["test"].loc[0, "sequence"] = bad["train"].loc[0, "sequence"]  # 把测试集第一条序列替换成训练集第一条，故意制造泄漏。
        with self.assertRaises(ValueError):  # 声明划分检查应报错。
            validate_splits(bad)  # 运行正式验证函数，确认跨集合完全相同序列会被拒绝。
        for frame in splits.values():  # 遍历三个正常划分，准备构造簇泄漏情形。
            frame["cluster_id"] = "shared_cluster"  # 把所有样本设为同一cluster_id，故意让同一簇跨越train/val/test。
        with self.assertRaises(ValueError):  # 声明强制簇独立时必须报错。
            validate_splits(splits, enforce_cluster_disjoint=True)  # 打开enforce_cluster_disjoint验证，确认组独立检查生效。
        with tempfile.TemporaryDirectory(prefix="safp_hash_test_") as tmp:  # 建立临时目录测试持久化划分的SHA256契约。
            directory = Path(tmp) / "prepared"  # 指定准备好的数据目录。
            prepare_artificial_data(directory)  # 生成并保存带manifest的人工划分。
            restored, _ = load_prepared_splits(directory)  # 按正式加载路径恢复数据，先确认未篡改时可以读取。
            self.assertEqual(len(restored["train"]), 11)  # 要求恢复出的训练集仍有11条，验证CSV内容基本完整。
            with (directory / "test.csv").open("a", encoding="utf-8") as handle:  # 以追加模式打开测试CSV，不改manifest记录的哈希。
                handle.write("\n")  # 追加一个换行，故意改变文件实际字节，即便表格语义可能不变。
            with self.assertRaises(ValueError):  # 声明重新加载应因哈希不一致而失败。
                load_prepared_splits(directory)  # 调用加载函数，确认可以发现未登记的数据文件修改。


class TrainingRoundTripTest(unittest.TestCase):  # 定义训练—保存—加载—预测的端到端测试类。
    @classmethod  # 使用类方法准备共享临时模型和数据，减少重复初始化开销。
    def setUpClass(cls):  # 定义此测试类开始前的资源准备过程。
        torch.set_num_threads(1)  # 将CPU线程固定为1，便于快速且确定地比较训练结果。
        cls.temp = tempfile.TemporaryDirectory(prefix="safp_training_test_")  # 创建独立临时训练根目录，所有run都不会写入正式输出位置。
        cls.root = Path(cls.temp.name)  # 把临时目录名称转成Path，方便构造子路径。
        cls.model_dir = make_tiny_esm(cls.root / "tiny_esm")  # 建立本地微型ESM并保留路径。
        cls.data_dir = cls.root / "prepared"  # 指定人工prepared数据目录。
        cls.splits, cls.manifest = prepare_artificial_data(cls.data_dir)  # 生成规范人工划分与manifest，同时保存内存参照以检查scaler。

    @classmethod  # 将清理方法设为类方法，对应共享临时资源。
    def tearDownClass(cls):  # 定义整个训练往返测试类结束后的清理步骤。
        cls.temp.cleanup()  # 清理人工数据、小模型、训练checkpoint和指标，避免误作真实实验产物。

    def _train_and_verify(self, task: str, classification_loss: str = "ce"):  # 定义共用训练验证辅助函数，参数决定任务和分类损失类型。
        from safp.runner import load_run, predict_dataframe, run_training  # 延迟导入正式训练、加载、预测接口，端到端测试直接调用实际实现。
        cfg = tiny_config(self.model_dir, task)  # 生成指定任务的两轮微型训练配置。
        cfg["data_dir"] = str(self.data_dir)  # 指定已经保存的人工prepared数据，不在各任务里重新随机划分。
        cfg["output_root"] = str(self.root / "runs")  # 把运行输出指向临时根目录下的runs。
        cfg["run_name"] = f"test_{task}_{classification_loss}"  # 按任务和分类损失命名run，避免四种往返测试互相覆盖。
        cfg["loss"]["classification_loss"] = classification_loss  # 设置本次CE或EDL分类目标；纯回归时该项不会生成分类头。
        run_dir = Path(run_training(cfg))  # 调用正式run_training完成训练、验证选模和测试，再取得实际输出目录。
        self.assertTrue(run_dir.is_dir())  # 确认训练返回的输出目录真实存在。
        for name in ("test_predictions.csv", "final_metrics.json", "software.log"):  # 依次检查逐样本测试预测、最终指标和日志三种必要输出。
            self.assertTrue((run_dir / name).is_file(), msg=f"missing {name}")  # 每个预期文件都必须存在，失败信息指出缺失文件名。
        model, tokenizer, phys_scaler, target_scaler, restored_cfg = load_run(run_dir, device="cpu")  # 从完整run离线恢复模型、分词器、两种scaler与配置，验证保存契约。
        self.assertEqual(restored_cfg["task"], task)  # 要求恢复配置中的任务与发起训练时一致。
        self.assertEqual(model.task, task)  # 要求恢复模型自身的任务也一致，防止加载成另一种头结构。
        self.assertEqual(tokenizer.pad_token_id, 1)  # 要求分词器pad索引仍为1，确认词表/特殊token随run正确保存。
        np.testing.assert_allclose(phys_scaler.mean_, compute_physchem(self.splits["train"].sequence).mean(axis=0), atol=1e-6)  # 把保存的phys scaler均值与仅从训练肽计算的五项特征均值比较，检查验证/测试未参与拟合。
        if task in {"regression", "multitask"}:  # 只有回归与联合任务需要AP目标标准化器。
            self.assertAlmostEqual(float(target_scaler.mean_[0]), float(self.splits["train"].ap.mean()), places=6)  # 要求target scaler均值等于训练AP均值，而不是全体AP均值。
            self.assertLess(float(target_scaler.mean_[0]), 3.0)  # 进一步要求该均值小于3；若错误纳入测试AP100则会明显偏大。
        test = self.splits["test"].copy()  # 复制测试DataFrame作为重新预测输入，保留原始顺序作参照。
        predicted, records = predict_dataframe(run_dir, test, device="cpu", batch_size=2, export_attention=True)  # 加载保存run，以不同batch大小2重新预测，并请求残基注意力记录。
        saved = pd.read_csv(run_dir / "test_predictions.csv")  # 读取训练完成时保存的test_predictions.csv，作为重载预测参照。
        self.assertEqual(len(predicted), len(test))  # 要求每条输入都有对应输出，没有丢样本或多出样本。
        self.assertEqual(predicted.sequence.tolist(), test.sequence.tolist())  # 要求输出序列顺序保持与输入一致，保证逐样本对齐可靠。
        if task in {"classification", "multitask"}:  # 分类或联合任务应返回分类概率。
            self.assertIn("prob_safp", predicted)  # 检查预测表中确实存在prob_safp列。
            np.testing.assert_allclose(predicted.prob_safp, saved.prob_safp, rtol=2e-5, atol=2e-6)  # 比较重新加载且改变batch后的概率与原保存值，允许很小浮点误差。
            self.assertTrue(predicted.prob_safp.between(0, 1).all())  # 要求每个SAFP概率都在0到1之间。
        else:  # 其余情况为纯回归，不能伪造分类头概率。
            self.assertNotIn("prob_safp", predicted)  # 断言纯回归输出不含prob_safp列。
        if task in {"regression", "multitask"}:  # 回归或联合任务应返回原始量纲的AP预测。
            self.assertIn("predicted_ap", predicted)  # 检查predicted_ap列存在。
            np.testing.assert_allclose(predicted.predicted_ap, saved.predicted_ap, rtol=2e-5, atol=2e-6)  # 比较保存前后AP预测一致，覆盖完整权重加载及反标准化正确性。
        else:  # 其余情况为纯分类，不应生成未经训练的AP结果。
            self.assertNotIn("predicted_ap", predicted)  # 断言纯分类表没有predicted_ap列。
        self.assertEqual(len(records), len(test))  # 要求attention记录条数与测试样本数一致。
        self.assertTrue(all(isinstance(row, dict) for row in records))  # 要求每条attention记录是字典，符合后续JSON保存结构。
        self.assertTrue(json.loads((run_dir / "final_metrics.json").read_text()))  # 确认final_metrics.json可被JSON解析且内容非空；此处仅检查测试产物格式。

    def test_classification_training_and_reload(self):  # 定义普通CE分类的完整训练和重新加载测试。
        self._train_and_verify("classification")  # 调用共用辅助函数，运行分类任务的两轮小型流程。

    def test_regression_training_and_reload(self):  # 定义连续AP回归的完整训练和重新加载测试。
        self._train_and_verify("regression")  # 调用共用辅助函数，运行回归任务的两轮小型流程。

    def test_multitask_training_and_reload(self):  # 定义默认联合框架的完整训练和重新加载测试。
        self._train_and_verify("multitask")  # 调用共用辅助函数，运行Uncertainty联合任务两轮流程。

    def test_edl_training_and_reload(self):  # 定义EDL分类的完整训练和重新加载测试。
        self._train_and_verify("classification", "edl")  # 把分类损失设为EDL，确认训练、保存和Dirichlet概率推理配套。

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):  # 测试epoch边界中断恢复能否与从未中断的训练逐位一致。
        from safp import runner  # 导入runner模块对象，后续临时patch其中的保存函数。

        cfg = tiny_config(self.model_dir, "multitask")  # 生成联合任务的两轮微型配置作为两个对照run的共同起点。
        cfg["data_dir"] = str(self.data_dir)  # 两个run使用同一人工数据目录。
        cfg["output_root"] = str(self.root / "resume_runs")  # 指定临时resume_runs目录，隔离于其他测试运行。
        cfg["run_name"] = "uninterrupted"  # 把第一组运行命名为uninterrupted，作为连续训练参照。
        cfg["model"]["head_dropout"] = 0.3  # 打开预测头dropout0.3，确保测试不仅比较确定性的网络运算，还考察随机状态恢复。
        cfg["model"]["lora_dropout"] = 0.1  # 打开LoRA dropout0.1，进一步覆盖骨干适配器中的随机性。
        full_run = Path(runner.run_training(cfg))  # 完整执行两轮不中断训练，保存最终模型、优化器和历史作为参照。
        interrupted_cfg = copy.deepcopy(cfg)  # 深拷贝配置创建中断对照，不改变原配置。
        interrupted_cfg["run_name"] = "interrupted_then_resumed"  # 为中断后恢复的run设独立名称，防止覆盖连续训练结果。
        real_save = runner.atomic_torch_save  # 保留真实保存函数引用，模拟中断时仍先完成合法checkpoint写入。

        def save_then_interrupt(value, path):  # 定义测试用替代保存函数：正常落盘后在last.pt边界主动抛异常。
            real_save(value, path)  # 先执行原atomic_torch_save，确保最后完整epoch的恢复文件真实存在。
            if Path(path).name == "last.pt":  # 只在保存last.pt时触发中断，不影响最佳模型等其他文件写入。
                raise RuntimeError("simulated interruption after durable epoch checkpoint")  # 抛出带固定标记的模拟中断异常；这不是正式训练中的真实故障。

        with patch("safp.runner.atomic_torch_save", side_effect=save_then_interrupt):  # 在with范围内临时替换runner保存函数，退出后自动恢复原函数。
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):  # 要求训练抛出包含指定文本的RuntimeError，验证模拟中断确实发生。
                runner.run_training(interrupted_cfg)  # 运行中断配置，预期在第一个完整epoch checkpoint保存后停止。
        interrupted_run = Path(interrupted_cfg["output_root"]) / interrupted_cfg["run_name"]  # 根据配置定位已部分写出的中断run目录。
        self.assertFalse((interrupted_run / "final_metrics.json").exists())  # 要求此时还没有final_metrics.json，说明未误把中断训练标记为完成。
        resumed_run = Path(runner.run_training(interrupted_cfg, resume_from=interrupted_run))  # 恢复原保存函数后，从同一run的last.pt继续正式run_training。
        self.assertEqual(resumed_run, interrupted_run)  # 要求续训沿用原run目录，不悄悄创建新实验或丢弃原状态。
        full = torch.load(full_run / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)  # 读取连续训练最终last.pt，使用CPU和weights_only模式。
        resumed = torch.load(resumed_run / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)  # 读取恢复训练最终last.pt，以同一方式进行比较。
        for section in ("model_state", "objective_state"):  # 先比较模型参数状态和objective任务权重状态两个部分。
            self.assertEqual(full[section].keys(), resumed[section].keys())  # 要求两份state_dict包含相同键，排除漏保存或结构变化。
            for name in full[section]:  # 逐个遍历该状态字典中的参数或buffer。
                torch.testing.assert_close(full[section][name], resumed[section][name], atol=0.0, rtol=0.0,  # 以零容差比较连续和恢复训练的每个张量，要求逐位相同。
                                           msg=f"resume changed {section}:{name}")  # 为失败断言提供具体状态分区和参数名，便于定位续训差异。
        self.assertEqual(full["history"], resumed["history"])  # 要求两条训练路径的完整history一致，涵盖每轮损失、验证和任务权重记录。
        self.assertEqual(full["global_step"], resumed["global_step"])  # 要求有效优化步数一致，避免恢复时重复或跳过更新。
        self.assertEqual(full["scheduler_state"], resumed["scheduler_state"])  # 要求学习率调度器状态完全一致，验证总调度进度正确恢复。
        self.assertEqual(full["optimizer_state"]["param_groups"], resumed["optimizer_state"]["param_groups"])  # 要求优化器参数组设置一致，包括学习率、weight decay和参数组织。
        for index, state in full["optimizer_state"]["state"].items():  # 逐个遍历连续训练保存的优化器参数状态。
            for name, value in state.items():  # 检查每个参数状态中的动量、二阶矩、步数等字段。
                other = resumed["optimizer_state"]["state"][index][name]  # 从恢复训练状态中取出相同参数、相同字段的对应值。
                if torch.is_tensor(value):  # 若字段是张量，采用张量数值精确比较。
                    torch.testing.assert_close(value, other, atol=0.0, rtol=0.0)  # 对优化器张量状态设置零容差，要求动量和步数等逐位一致。
                else:  # 若字段是普通Python值，则采用普通相等断言。
                    self.assertEqual(value, other)  # 要求非张量优化器状态也完全一致。
        # 已完成测试评估的 run 不得继续写入以免污染已有结果。  # 原注释说明已完成测试的run不能再继续覆写，防止混杂已有结果。
        with self.assertRaises(ValueError):  # 声明从已经完成的run再次续训应抛出ValueError。
            runner.run_training(interrupted_cfg, resume_from=resumed_run)  # 实际尝试对已完成恢复run再次续训，验证防覆盖机制。


if __name__ == "__main__":  # 只有直接执行本测试文件时才启动其内置测试入口，被导入时不自动运行。
    unittest.main()  # 调用unittest主程序发现当前模块的测试类并执行断言。
