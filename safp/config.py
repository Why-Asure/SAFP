"""显式配置：三任务只改变预测头和损失，共用数据协议与表示。"""  # 模块文档：说明三项任务使用共同数据协议和表示，差异主要在任务头与损失。
from __future__ import annotations  # 延迟求值类型标注，使较新的类型写法不在模块导入时立即解析。

import copy  # 导入 copy，后续深拷贝默认字典，避免一个实验改动另一个实验的默认配置。
import json  # 导入 JSON 解析器，用于读取用户提供的配置文件。
from pathlib import Path  # 导入 Path，以跨平台方式定位并打开配置文件。


DEFAULT_CONFIG = {  # 开始定义项目统一默认配置；未在 JSON 或命令行中给出的字段采用这里的值。
    "task": "multitask",  # 默认任务为联合训练；三个训练入口会显式指定各自的 task。
    "seed": 42,  # 随机种子设为42，交给运行器控制初始化、打乱等随机过程。
    "data_dir": "prepared_data",  # 无配置文件时默认从 prepared_data 读取已准备划分；不会在训练时重新划分。
    "output_root": "runs",  # 默认将各次实验目录保存在 runs 下。
    "run_name": None,  # 未指定运行名时由运行器生成含任务、时间和随机后缀的新目录名。
    "class_threshold": 1.5,  # 定义真实标签的 AP 阈值1.5；严格大于此值才属于 SAFP。
    "model": {  # 开始定义预训练骨干、LoRA、卷积和预测头的参数。
        "pretrained_model_name_or_path": "facebook/esm2_t6_8M_UR50D",  # 默认使用 ESM2 六层8M模型；可用 --model-path 覆盖为自己的本地模型目录。
        "backbone_family": "esm",  # esm/protbert/prott5，必须与模型权重和分词器一致。
        "tuning_mode": "lora",  # frozen 冻结骨干；lora 低秩微调；full 全参数微调。
        "representation_dim": None,  # 非空时所有骨干先经过线性投影，再接相同下游分支。
        "backbone_config": None,  # 保存通用骨干结构，供离线加载完整 checkpoint。
        "revision": None,  # 可固定远程权重的提交版本；本地权重优先。
        "layer_index": -1,  # 取 ESM 最后一层表示；设为2时使用 hidden_states[2]，0则对应嵌入输出。
        "ablation_mode": "Full+Phys",  # 启用完整结构及五项理化特征；A/B/C/Full用于消融实验。
        "lora_r": 16,  # LoRA低秩矩阵的秩设为16，控制适配器的参数规模。
        "lora_alpha": 32,  # LoRA缩放系数alpha为32；结合r决定低秩增量的缩放比例。
        "lora_dropout": 0.1,  # LoRA分支训练时以0.1概率进行dropout；推理时关闭。
        "cnn_channels": 128,  # 每个卷积核分支输出128通道，三个分支合计384维局部特征。
        "head_hidden_dim": 256,  # 预测头中间全连接层的宽度为256。
        "head_dropout": 0.5,  # 预测头训练时使用0.5的dropout概率。
        "local_files_only": False,  # 默认允许从模型仓库取得未缓存文件；设true则仅使用本地或缓存内容。
        "max_length": 64,  # 编码长度上限64包含BOS/EOS，超长输入会报错而非自动截断。
        "esm_config": None,  # 新训练时结构从预训练模型读取；保存run后填入完整ESM配置以便离线重建。
    },  # 结束 model 配置子字典。
    "features": {
        "mode": "phys5",  # phys5 / phys5_ssprop3 / phys5_aac20 / phys5_external_ss3。
        "external_ss_csv": None,  # 外部独立预测器提供的每序列 SS3 平均概率表。
        "external_ss_source": None,  # 记录该预测器的名称、版本和参数来源。
    },
    "loss": {  # 开始定义分类、回归和联合权重策略的设置。
        "classification_loss": "ce",  # 默认分类损失为交叉熵ce；可切换edl证据学习。
        "framework": "Uncertainty",  # 联合任务默认使用可学习的同方差不确定性权重。
        "cls_weight": 1.0,  # WeightedSum策略中的分类损失固定系数为1；其他策略不直接采用此值。
        "reg_weight": 0.5,  # WeightedSum策略中的回归损失固定系数为0.5。
        "standardize_target": True,  # 回归和联合任务默认在训练集拟合AP标准化器，推理再还原AP。
        "edl_kl_max": 1.0,  # EDL的KL正则最终最大系数为1；普通CE不使用此项。
        "edl_anneal_epochs": 10,  # EDL训练在前10个epoch按进度逐渐增大KL系数。
        "gradnorm_alpha": 1.5,  # GradNorm变体的相对训练速度指数为1.5。
        "gradnorm_lambda": 1.0,  # GradNorm特征梯度平衡项的整体系数为1。
        "uncertainty_init_log_var_cls": 0.0,  # 分类任务的初始log variance设为0。
        "uncertainty_init_log_var_reg": 0.0,  # 回归任务的初始log variance设为0。
        "uncertainty_log_var_min": -10.0,  # 限制可学习log variance不得低于-10，约束动态权重的数值范围。
        "uncertainty_log_var_max": 10.0,  # 限制可学习log variance不得高于10。
    },  # 结束 loss 配置子字典。
    "training": {  # 开始定义训练循环、设备和验证选模设置。
        "epochs": 40,  # 最多训练40轮；验证集早停可能让实际轮数更少。
        "train_batch_size": 16,  # 每个训练微批次包含16条肽。
        "eval_batch_size": 64,  # 验证和测试每批处理64条肽，不进行梯度更新。
        "gradient_accumulation_steps": 2,  # 累积两个微批次梯度再更新一次；满批情况下相当于32条样本的梯度平均。
        "backbone_learning_rate": None,  # None 沿用 learning_rate；可单独设置骨干/LoRA学习率。
        "learning_rate": 3e-5,  # AdamW的基础学习率为0.00003。
        "weight_decay": 0.1,  # 对选定的矩阵参数使用0.1的weight decay；bias、归一化和任务权重另行排除。
        "warmup_ratio": 0.1,  # 用计划优化步数的前10%进行学习率预热。
        "patience": 5,  # 验证指标连续5轮没有足够改善时触发早停。
        "min_delta": 0.0,  # 最佳指标至少需改善此差值；0表示只要严格变小就更新最佳模型。
        "max_grad_norm": 1.0,  # 将合并后的可训练参数梯度范数上限设为1。
        "num_workers": 0,  # 默认主进程加载数据，便于跨平台运行与调试。
        "device": "auto",  # 自动选择CUDA或CPU；也能显式指定cuda:0等设备。
        "mixed_precision": "no",  # 默认全精度训练；fp16/bf16需CUDA及相应硬件支持。
        "deterministic": True,  # 启用确定性算法设置，尽量使相同环境和随机种子的运行可复现。
        "monitor": "auto",  # 自动按任务选择验证指标：分类NLL、回归RMSE、联合固定组合指标。
        "cpu_threads": 4,  # 设置CPU计算线程数为4，避免小任务占用过多线程。
    },  # 结束 training 配置子字典。
    "output": {"save_attention": False, "plots": True},  # 默认不导出逐残基attention，默认生成评估图；两者可分别开关。
}  # 结束完整默认配置字典。


def _merge(base, patch, prefix=""):  # 定义递归合并函数；prefix仅用于把出错字段显示成完整路径。
    for key, value in patch.items():  # 逐项遍历用户覆盖配置中的键和值。
        if key not in base:  # 检查字段是否存在于默认配置，避免拼写错误被静默忽略。
            raise ValueError(f"未知配置项 {prefix}{key}；请检查拼写。")  # 遇到未知字段直接报错，并显示嵌套字段的完整名称。
        if isinstance(base[key], dict):  # 若原字段是子字典，必须按层级递归合并而非整体无校验替换。
            if not isinstance(value, dict):  # 检查用户对该子字典提供的值是否也是字典。
                raise ValueError(f"{prefix}{key} 必须是 JSON 对象。")  # 把应为JSON对象却写成字符串或数字的配置报告给用户。
            _merge(base[key], value, prefix + key + ".")  # 递归合并子字典，并为下一层累积 model. 等错误定位前缀。
        else:  # 进入普通标量、列表或None字段的覆盖分支。
            base[key] = value  # 以用户指定值替换对应默认值。


def load_config(path=None, task=None):  # 定义配置加载接口；path可省略，task由分类/回归/联合入口传入。
    """相对路径均相对于运行命令时的工作目录，非配置文件目录。"""  # 明确相对路径按当前运行目录解释，不会自动按配置文件所在位置解释。
    cfg = copy.deepcopy(DEFAULT_CONFIG)  # 完整复制默认配置，保证后续覆盖不会修改全局 DEFAULT_CONFIG。
    if path:  # 只有给出了配置路径时才从文件读取。
        with Path(path).open(encoding="utf-8") as handle:  # 用UTF-8打开JSON文件，兼容中文路径或文本设置。
            supplied = json.load(handle)  # 将JSON内容解析为Python字典。
        if task and supplied.get("task", task) != task:  # 若入口任务与JSON明确写出的任务不一致，视为误用配置。
            raise ValueError(f"配置 task={supplied['task']} 与训练入口 {task} 不一致。")  # 报告任务冲突，避免拿分类配置误跑联合任务。
        _merge(cfg, supplied)  # 把JSON设置递归合并进默认配置，并检查未知字段。
    if task:  # 如果调用入口明确指定了任务，则以该任务完成最终设置。
        cfg["task"] = task  # 将入口指定的task写入实际配置。
    validate_config(cfg)  # 在返回前检查任务名、训练参数范围、损失和模型模式等。
    return cfg  # 返回独立的、已完成合并和检查的配置字典。


def validate_config(cfg):  # 定义配置合法性检查函数；检查通过时返回原配置。
    if cfg["task"] not in {"classification", "regression", "multitask"}:  # 只允许三种已实现的任务类型。
        raise ValueError("task 必须是 classification/regression/multitask。")  # 对其他任务名称给出明确错误。
    train = cfg["training"]  # 取出 training 子字典，方便后续集中检查。
    for key in ("epochs", "train_batch_size", "eval_batch_size", "gradient_accumulation_steps", "cpu_threads"):  # 逐一检查训练轮数、批量大小、累积步数和线程数。
        if not isinstance(train[key], int) or isinstance(train[key], bool) or train[key] < 1:  # 要求这些字段是正整数，并排除Python中会被视为整数的布尔值。
            raise ValueError(f"training.{key} 必须是正整数。")  # 对不满足整数约束的字段报错。
    if train["patience"] < 1 or train["num_workers"] < 0:  # 检查早停耐心值至少1，数据加载工作进程数不得为负。
        raise ValueError("patience >= 1，num_workers >= 0。")  # 说明这两个训练参数的范围要求。
    if train["learning_rate"] <= 0 or train["weight_decay"] < 0 or train["max_grad_norm"] <= 0:  # 要求学习率和梯度裁剪阈值为正，权重衰减不得为负。
        raise ValueError("学习率/梯度裁剪阈值必须为正，weight_decay 不得为负。")  # 对不合法的优化器或裁剪设置报错。
    if not 0 <= train["warmup_ratio"] < 1:  # 检查学习率预热比例在0到1之间且不包括1。
        raise ValueError("warmup_ratio 必须位于 [0,1)。")  # 给出预热比例的合法区间。
    if train["mixed_precision"] not in {"no", "fp16", "bf16"}:  # 只允许全精度、FP16和BF16三个精度选项。
        raise ValueError("mixed_precision 只支持 no/fp16/bf16。")  # 拒绝未实现的混合精度名称。
    if train["monitor"] not in {"auto", "nll", "rmse", "joint_fixed"}:  # 检查验证选模指标是否属于已实现集合。
        raise ValueError("monitor 必须为 auto/nll/rmse/joint_fixed。")  # 列出允许的验证选模指标名称。
    allowed = {"classification": {"auto", "nll"}, "regression": {"auto", "rmse"},  # 定义分类和回归单任务分别可使用的验证指标。
               "multitask": {"auto", "nll", "rmse", "joint_fixed"}}  # 联合任务可以按分类、回归或固定组合指标选模；auto默认固定组合。
    if train["monitor"] not in allowed[cfg["task"]]:  # 进一步检查选择的指标是否适合当前任务。
        raise ValueError("monitor 与当前任务不匹配。")  # 例如分类任务选择回归RMSE时会报错。
    if cfg["loss"]["classification_loss"] not in {"ce", "edl"}:  # 分类目标只能选择交叉熵ce或证据学习edl。
        raise ValueError("classification_loss 必须为 ce/edl。")  # 对不支持的分类损失设置报错。
    if cfg["loss"]["framework"] not in {"Uncertainty", "WeightedSum", "EqualWeight", "GradNorm"}:  # 联合策略仅允许当前实现的四种框架。
        raise ValueError("联合框架必须为 Uncertainty/WeightedSum/EqualWeight/GradNorm。")  # 报告联合策略名拼写错误或未实现的策略。
    if not isinstance(cfg["model"]["max_length"], int) or cfg["model"]["max_length"] < 2:
        raise ValueError("max_length 包含分词器的特殊token，至少为2；实际残基数与长度另行严格检查。")
    if cfg["model"]["ablation_mode"] not in {"A", "B", "C", "Full", "Full+Phys"}:  # 模型模式只能是五种已实现消融结构之一。
        raise ValueError("不支持此消融模式。")  # 拒绝未知的消融模式名称。
    if cfg["model"]["backbone_family"] not in {"esm", "protbert", "prott5"}:
        raise ValueError("backbone_family 必须为 esm/protbert/prott5。")
    if cfg["model"]["tuning_mode"] not in {"frozen", "lora", "full"}:
        raise ValueError("tuning_mode 必须为 frozen/lora/full。")
    dimension = cfg["model"]["representation_dim"]
    if dimension is not None and (not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1):
        raise ValueError("representation_dim 必须为 null 或正整数。")
    if cfg["features"]["mode"] not in {"phys5", "phys5_ssprop3", "phys5_aac20", "phys5_external_ss3"}:
        raise ValueError("未知显式特征模式。")
    if cfg["features"]["mode"] != "phys5" and cfg["model"]["ablation_mode"] != "Full+Phys":
        raise ValueError("特征增强实验需要 ablation_mode=Full+Phys，避免新增特征未进入模型。")
    rate = cfg["training"]["backbone_learning_rate"]
    if rate is not None and rate <= 0:
        raise ValueError("backbone_learning_rate 必须为 null 或正数。")
    return cfg  # 返回通过当前检查的配置，供训练器使用。
