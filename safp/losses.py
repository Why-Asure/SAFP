# 模块文档开头：汇总分类、回归及联合训练损失的实现范围。
# 区分任务级Uncertainty权重和样本级EDL输出，避免把两种不确定性混用。
# 说明本项目GradNorm对共享特征求梯度范数，不是原论文对共享网络参数的完全同一实现。
"""CE/EDL 分类、AP 回归和四种联合权重策略。

Uncertainty 为任务层面的同方差权重，并非每条肽的 EDL 不确定性。
GradNorm 延续项目旧脚本：对共享融合表示求梯度范数，而非原论文的共享参数。
"""  # 结束模块说明文档字符串。
from __future__ import annotations  # 延迟类型注解求值，保持Tensor和可空类型注解易读。

import math  # 导入数学函数，用isfinite检查损失超参数是否为有限值。
from typing import Any, Mapping  # 导入通用配置的类型标记，不参与损失数值计算。

import torch  # 导入PyTorch张量及自动微分功能。
from torch import Tensor, nn  # 导入Tensor类型和nn.Module/Parameter，用于可学习任务权重。
import torch.nn.functional as F  # 导入函数式接口，用于Softmax、Softplus、交叉熵、MSE与one-hot。


def classification_probabilities(raw: Tensor, loss_type: str = "ce") -> tuple[Tensor, Tensor | None]:  # 定义分类概率转换函数：输入[B,2]原始分数，返回概率和可选的EDL不确定性。
    """CE 返回 Softmax；EDL 返回 Dirichlet 均值及 u=K/sum(alpha)。"""  # 说明CE使用Softmax；EDL使用Dirichlet均值及类别数除以总证据强度。
    raw = raw.float()  # 概率相关运算转为FP32，降低半精度Softmax/证据计算的数值风险。
    if raw.ndim != 2 or raw.shape[-1] != 2:  # 检查分数必须是二维且末维为两个类别。
        raise ValueError("分类头必须返回 [B,2] 的原始分数。")  # 输入形状不符合[B,2]时立即报错。
    if loss_type.lower() == "ce":  # 当分类训练方法为CE时选择普通Softmax推理。
        return F.softmax(raw, dim=-1), None  # 对每条样本的两个logits归一化为概率；CE没有EDL不确定性，返回None。
    if loss_type.lower() == "edl":  # 当分类训练方法为EDL时选择证据推理。
        alpha = F.softplus(raw) + 1.0  # Softplus将分数变为非负证据，再加1得到严格正的Dirichlet参数alpha[B,2]。
        strength = alpha.sum(dim=-1, keepdim=True)  # 沿类别维求和得到总强度S[B,1]，保留单维便于广播除法。
        return alpha / strength, (2.0 / strength).squeeze(-1)  # 返回Dirichlet均值alpha/S和二分类不确定性u=2/S；u压成[B]便于逐样本保存。
    raise ValueError("classification_loss 只能是 ce 或 edl。")  # 未知分类损失类型直接报错，防止使用与训练不相符的概率公式。


def dirichlet_kl_to_uniform(alpha: Tensor) -> Tensor:  # 定义每条样本Dirichlet分布相对于均匀Dirichlet先验的KL散度。
    """逐样本 KL[Dir(alpha)||Dir(1)]；数值计算固定使用 FP32。"""  # 说明输出为逐样本KL，公式使用FP32计算。
    alpha = alpha.float()  # 将Dirichlet参数统一转换为FP32。
    strength = alpha.sum(dim=-1, keepdim=True)  # 计算每条样本Dirichlet参数之和S，形状[B,1]。
    k = alpha.new_tensor(float(alpha.shape[-1]))  # 在alpha相同设备和dtype上创建类别数K，当前二分类K=2。
    return (  # 开始组合KL散度的解析公式，最终每条样本对应一个标量。
        torch.lgamma(strength).squeeze(-1)  # 计算log Γ(S)，移除尾部单维后形状为[B]。
        - torch.lgamma(alpha).sum(dim=-1)  # 减去各类别log Γ(alpha_k)之和，形成Dirichlet归一化项的一部分。
        - torch.lgamma(k)  # 减去log Γ(K)，对应均匀Dirichlet先验的归一化常数。
        + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(strength))).sum(dim=-1)  # 加上Σ(alpha_k−1)[ψ(alpha_k)−ψ(S)]，其中ψ为digamma，完成KL的期望项。
    )  # 结束KL解析公式的组合并返回[B]张量。


def evidential_classification_loss(  # 定义EDL分类训练损失，参数在下面多行列出。
    raw: Tensor,  # raw为分类头输出的[B,2]原始分数，尚未变成证据或概率。
    labels: Tensor,  # labels为真实0/1类别标签，形状[B]。
    kl_weight: float,  # kl_weight为本轮退火后的KL正则系数。
    class_weights: Tensor | None = None,  # class_weights为可选的两个类别权重；None表示不额外加权。
) -> Tensor:  # 函数返回当前批次的标量训练损失。
    """EDL 的平方误差+Dirichlet 方差+退火 KL，保留原项目公式。"""  # 说明EDL目标包含平方误差、Dirichlet方差及退火KL三项。
    alpha = F.softplus(raw.float()) + 1.0  # 把FP32原始分数经Softplus变为证据，再加1形成alpha。
    strength = alpha.sum(dim=-1, keepdim=True)  # 计算每条样本的总Dirichlet强度S，保留类别广播维度。
    target = F.one_hot(labels.long(), num_classes=2).to(alpha.dtype)  # 把0/1标签转为[B,2]的one-hot向量，并与alpha使用相同浮点类型。
    mean = alpha / strength  # 计算分类概率的Dirichlet均值alpha/S。
    error = (target - mean).square().sum(dim=-1)  # 将one-hot目标与概率均值的平方差沿类别相加，得到每个样本的拟合误差。
    variance = (alpha * (strength - alpha) / (strength.square() * (strength + 1.0))).sum(dim=-1)  # 计算两个类别概率的Dirichlet方差之和，约束高不确定证据下的预期平方误差。
    # 不惩罚真实类别的证据；只抑制与标签相冲突的错误类别证据。  # 原注释说明KL只惩罚错误类别的证据，不压低真实类别证据。
    adjusted_alpha = target + (1.0 - target) * alpha  # 真实类别的adjusted_alpha设为1，其余类别保留alpha，用于错误证据的KL惩罚。
    per_sample = error + variance + float(kl_weight) * dirichlet_kl_to_uniform(adjusted_alpha)  # 逐样本相加：拟合误差+概率方差+退火系数乘KL，得到[B]损失。
    if class_weights is not None and class_weights.numel():  # 仅在提供了非空类别权重时进入类别加权分支。
        per_sample = per_sample * class_weights[labels.long()]  # 依据每条样本的真实类别取对应权重，缩放该样本EDL损失。
    return per_sample.mean()  # 对所有样本的损失求均值，返回标量供反向传播。


class TaskObjective(nn.Module):  # 把损失和任务权重组织为nn.Module，以便可学习权重被优化并保存。
    # 类文档开头：强调objective自身的参数也要加入优化器和checkpoint。
    # 说明reg_targets在外部已按配置转换，本类不会从训练/验证/测试重新拟合标准化器。
    # 说明epoch参数从0开始且可含小数；评估时EDL的KL权重固定。
    # 解释固定评估KL权重的目的；实际模型选择仍由runner中的固定指标完成。
    """损失计算与可学习任务权重；参数应加入训练优化器和 checkpoint。

    输入 reg_targets 已由数据模块按训练集均值/标准差变换；本类不再拟合数据。
    ``epoch`` 是从 0 开始的已训练进度，可传小数。验证阶段 EDL 使用固定最大
    KL 系数，避免仅因退火系数变化而改变模型选择目标。
    """  # 结束TaskObjective类说明。

    VALID_FRAMEWORKS = {"WeightedSum", "EqualWeight", "Uncertainty", "GradNorm"}  # 列出支持的四种联合损失框架，后续检查和规范化名称使用该集合。

    def __init__(self, cfg: Mapping[str, Any]):  # 定义损失模块构造函数，读取任务与loss子配置。
        super().__init__()  # 初始化nn.Module，允许注册Parameter和buffer。
        lc = dict(cfg.get("loss", {}))  # 取出loss子配置，缺省使用后续显式默认值。
        self.task = str(cfg.get("task", "multitask"))  # 读取任务名称，默认联合任务。
        if self.task not in {"classification", "regression", "multitask"}:  # 检查任务只能是分类、回归或联合。
            raise ValueError(f"未知 task={self.task}")  # 任务名称不支持时明确报错。
        self.classification_loss = str(lc.get("classification_loss", "ce")).lower()  # 读取分类损失类型并转小写，统一ce/edl名称。
        if self.classification_loss not in {"ce", "edl"}:  # 检查分类损失是否为已实现的两种方法之一。
            raise ValueError("classification_loss 只能是 ce 或 edl。")  # 遇到未知分类损失时停止，避免训练与推理公式不一致。
        framework = str(lc.get("framework", "Uncertainty"))  # 读取联合框架名称，缺省为Uncertainty。
        names = {name.lower(): name for name in self.VALID_FRAMEWORKS}  # 建立小写名称到规范名称的映射，使输入大小写可被统一处理。
        if framework.lower() not in names:  # 检查指定联合框架是否存在。
            raise ValueError(f"未知联合损失 {framework}; 可选 {sorted(self.VALID_FRAMEWORKS)}")  # 不支持的框架会报错并列出允许名称。
        self.framework = names[framework.lower()]  # 存储规范化的联合框架名称，供后续分支判断。
        self.cls_weight = float(lc.get("cls_weight", 1.0))  # 读取固定加权和中的分类权重，默认1.0。
        self.reg_weight = float(lc.get("reg_weight", 0.5))  # 读取固定加权和中的回归权重，默认0.5。
        self.edl_kl_max = float(lc.get("edl_kl_max", 1.0))  # 读取EDL退火最终达到的KL系数，默认1.0。
        self.edl_anneal_epochs = float(lc.get("edl_anneal_epochs", 10.0))  # 读取EDL的KL线性退火时长，默认10个epoch。
        self.gradnorm_alpha = float(lc.get("gradnorm_alpha", 1.5))  # 读取GradNorm中的训练速度调节指数，默认1.5。
        self.gradnorm_lambda = float(lc.get("gradnorm_lambda", 1.0))  # 读取GradNorm平衡罚项在总损失中的系数，默认1.0。
        numeric = (self.cls_weight, self.reg_weight, self.edl_kl_max, self.edl_anneal_epochs, self.gradnorm_alpha, self.gradnorm_lambda)  # 将需要数值检查的超参数收集在一个元组中。
        if not all(math.isfinite(x) for x in numeric):  # 逐一检查这些超参数，拒绝NaN或正负无穷。
            raise ValueError("损失超参数必须为有限数值。")  # 发现非有限超参数时抛出清晰错误。
        if self.cls_weight <= 0 or self.reg_weight <= 0:  # 检查固定分类/回归权重都为正，避免某任务被反向优化或完全忽略。
            raise ValueError("WeightedSum 权重必须为正。")  # 不合法的WeightedSum权重会明确报错。
        if self.edl_kl_max < 0 or self.edl_anneal_epochs <= 0 or self.gradnorm_alpha < 0 or self.gradnorm_lambda < 0:  # 检查KL、GradNorm系数非负且退火时长为正，避免除零和反向正则化。
            raise ValueError("EDL 退火时长须为正，KL/GradNorm 系数须非负。")  # 上述损失系数约束不满足时停止初始化。

        class_weights = lc.get("class_weights")  # 读取可选类别权重；正常默认配置没有额外类别重加权。
        weights = torch.empty(0) if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)  # 没有类别权重时创建空buffer；有权重时构造FP32的两元素张量。
        if weights.numel() and (weights.shape != (2,) or not torch.all(torch.isfinite(weights) & (weights > 0))):  # 非空权重必须恰含两个有限正数，分别对应负类与正类。
            raise ValueError("class_weights 必须为空或由两个有限正数组成。")  # 类别权重维度或数值错误时明确报错。
        self.register_buffer("class_weights", weights)  # 把类别权重注册为buffer：随模型迁移和保存，但不作为可学习参数更新。
        self.register_buffer("initial_losses", torch.zeros(2, dtype=torch.float32))  # 注册两任务初始损失buffer，供GradNorm比较后续相对训练速度。
        self.register_buffer("has_initial_losses", torch.tensor(False))  # 注册布尔buffer，标记是否已记录过第一批任务损失。

        initial_log_vars = [  # 开始读取同方差不确定性的两个初始log variance。
            float(lc.get("uncertainty_init_log_var_cls", 0.0)),  # 读取分类任务s_cls的初值，默认0，此时分类损失系数exp(0)=1。
            float(lc.get("uncertainty_init_log_var_reg", 0.0)),  # 读取回归任务s_reg的初值，默认0，此时回归损失系数0.5exp(0)=0.5。
        ]  # 结束两个初始log variance列表。
        self.log_variances = nn.Parameter(  # 将两个log variance注册为模型参数，后续可随objective一起保存。
            torch.tensor(initial_log_vars, dtype=torch.float32),  # 按配置初值创建FP32参数张量，保证初始化可复现。
            requires_grad=self.task == "multitask" and self.framework == "Uncertainty",  # 只有联合任务且框架为Uncertainty时，才允许优化这两个log variance。
        )  # 结束log variance参数构造。
        self.gradnorm_raw_weights = nn.Parameter(  # 建立GradNorm的原始任务权重参数，之后经Softplus保证正值。
            torch.zeros(2, dtype=torch.float32),  # 两个原始权重初始为0，变换并归一化后对应等权。
            requires_grad=self.task == "multitask" and self.framework == "GradNorm",  # 只有联合任务且框架为GradNorm时，才训练这两个原始权重。
        )  # 结束GradNorm参数构造。
        self.log_var_min = float(lc.get("uncertainty_log_var_min", -10.0))  # 读取允许的log variance下界，默认−10，限制极端任务权重。
        self.log_var_max = float(lc.get("uncertainty_log_var_max", 10.0))  # 读取允许的log variance上界，默认10。
        if not math.isfinite(self.log_var_min) or not math.isfinite(self.log_var_max) or self.log_var_min >= self.log_var_max:  # 检查上下界为有限数且下界严格小于上界。
            raise ValueError("uncertainty_log_var_min/max 必须是有序的有限边界。")  # 边界无效时给出对应配置项名称并报错。
        if not all(math.isfinite(s) and self.log_var_min <= s <= self.log_var_max for s in initial_log_vars):  # 检查初始log variance为有限数且处于指定边界内。
            raise ValueError("Uncertainty 初始 log variance 必须是范围内的有限数。")  # 初始值越界或非有限时拒绝训练，避免一开始就产生极端权重。

    def edl_weight(self, epoch: float) -> float:  # 定义根据训练进度计算EDL KL系数的函数。
        if not self.training:  # 检查objective是否处于eval模式，eval不做训练期退火。
            return self.edl_kl_max  # 评估时使用最大KL系数，保持同一评估损失定义。
        return self.edl_kl_max * min(1.0, max(0.0, float(epoch) / self.edl_anneal_epochs))  # 训练时按epoch/退火时长线性增加KL系数，并截在0到最大值之间。

    @torch.no_grad()  # 关闭本方法的梯度记录，因为参数截断是优化后的约束操作。
    def constrain_parameters(self) -> None:  # 定义优化器更新后调用的任务参数约束方法。
        """在 optimizer.step() 后调用，防止 log variance 越界后梯度被硬截断。"""  # 说明此方法放在optimizer.step之后，避免参数长期停留在前向clamp的死区外。
        self.log_variances.clamp_(self.log_var_min, self.log_var_max)  # 原地把log variance限制在配置范围内；不改变其他网络参数。

    def task_weights(self) -> Tensor:  # 定义将当前框架参数转换成实际分类/回归损失系数的方法。
        if self.framework == "Uncertainty":  # Uncertainty框架使用可学习log variance确定系数。
            s = self.log_variances.clamp(self.log_var_min, self.log_var_max)  # 计算权重前把s限制在范围内，避免指数权重极端溢出。
            return torch.stack([torch.exp(-s[0]), 0.5 * torch.exp(-s[1])])  # 返回两个实际系数：分类exp(−s_cls)，回归0.5exp(−s_reg)。
        if self.framework == "GradNorm":  # GradNorm框架使用其单独的原始权重参数。
            positive = F.softplus(self.gradnorm_raw_weights) + 1e-8  # 通过Softplus加小正数把两个原始权重变为严格正数。
            return 2.0 * positive / positive.sum()  # 将两权重归一化，使其和固定为2，仅调整任务间相对分配。
        if self.framework == "WeightedSum":  # 固定加权框架直接采用配置权重，不学习动态参数。
            return self.log_variances.new_tensor([self.cls_weight, self.reg_weight])  # 在objective同设备和dtype上创建分类与回归固定权重张量。
        return self.log_variances.new_ones(2)  # 剩余EqualWeight分支返回两个1，即分类损失与回归损失直接相加。

    @torch.no_grad()  # 导出日志权重时关闭自动微分，避免日志保留计算图。
    def get_weight_state(self) -> dict[str, float | str]:  # 定义将当前任务权重转成普通Python数值的记录函数。
        """训练日志中的任务权重；GradNorm 明确标记为共享表示范数变体。"""  # 说明日志中将GradNorm命名为GradNormFeature，明确其共享特征变体身份。
        if self.task != "multitask":  # 单任务没有两个任务之间的加权，先处理此情况。
            return {"framework": "single_task"}  # 返回single_task标记，不虚构单任务的联合权重。
        weights = self.task_weights().detach().cpu().tolist()  # 取实际权重，脱离计算图、移到CPU并变为列表，便于JSON序列化。
        state: dict[str, float | str] = {  # 开始构造日志字典，值为普通字符串或浮点数。
            "framework": "GradNormFeature" if self.framework == "GradNorm" else self.framework,  # 写入框架名称；GradNorm专门记为GradNormFeature避免与原算法混淆。
            "classification_weight": float(weights[0]),  # 保存当前分类损失的实际系数。
            "regression_weight": float(weights[1]),  # 保存当前回归损失的实际系数。
        }  # 结束基本任务权重日志字典。
        if self.framework == "Uncertainty":  # Uncertainty还需要保存两个log variance，以完整解释其权重来源。
            s = self.log_variances.clamp(self.log_var_min, self.log_var_max).detach().cpu().tolist()  # 获取受边界约束后的log variance，并转换成CPU普通列表。
            state["log_var_classification"] = float(s[0])  # 将分类任务log variance加入日志。
            state["log_var_regression"] = float(s[1])  # 将回归任务log variance加入日志。
        return state  # 返回可直接写入JSON的任务权重状态。

    def forward(  # 定义损失模块前向：接收模型输出、标签和训练进度，返回总损失与日志明细。
        self,  # self指当前损失模块，包含框架设置及可学习任务权重。
        outputs: Mapping[str, Tensor | None],  # outputs是PeptideModel返回的字典，含分类分数、回归值和共享特征。
        class_labels: Tensor | None = None,  # class_labels为可选0/1类别标签；分类或联合任务必须提供。
        reg_targets: Tensor | None = None,  # reg_targets为可选连续回归目标；回归或联合任务必须提供，量纲已由runner决定。
        epoch: float = 0.0,  # epoch为从0开始的训练进度，可用小数精细更新EDL退火。
    ) -> tuple[Tensor, dict[str, Tensor]]:  # 声明返回二元组：可反向传播的总损失与用于记录的明细张量字典。
        details: dict[str, Tensor] = {}  # 初始化明细字典，后续记录各项损失和任务权重。
        cls_loss = reg_loss = None  # 先把两项任务损失设为None，未使用的任务不参与计算。
        if self.task in {"classification", "multitask"}:  # 分类或联合任务需要计算分类损失。
            logits = outputs.get("class_logits")  # 从模型输出中取出[B,2]原始分类分数。
            if logits is None or class_labels is None:  # 检查当前分类任务是否同时具备预测分数与真实类别。
                raise ValueError("分类任务需要 class_logits 和 class_labels。")  # 分类输入不足时明确报错，不能把缺失标签当作负类。
            if self.classification_loss == "ce":  # CE配置分支采用交叉熵训练。
                cls_loss = F.cross_entropy(logits.float(), class_labels.long(), weight=self.class_weights if self.class_weights.numel() else None)  # 对FP32 logits与整型标签计算交叉熵；可选类别权重为空时不重加权，内部会处理log-softmax。
            else:  # 其他已允许情况为EDL，进入对应证据学习目标。
                kl = self.edl_weight(epoch)  # 根据当前epoch和train/eval模式求本次KL权重。
                cls_loss = evidential_classification_loss(logits, class_labels, kl, self.class_weights)  # 使用证据误差、Dirichlet方差及退火KL计算EDL分类损失。
                details["edl_kl_weight"] = cls_loss.new_tensor(kl)  # 把本批KL系数加入日志，便于核对退火过程。
            details["classification_loss"] = cls_loss.detach()  # 记录脱离计算图的分类损失；训练仍使用未detach的cls_loss。
        if self.task in {"regression", "multitask"}:  # 回归或联合任务需要计算AP回归损失。
            predicted = outputs.get("regression")  # 取出回归头输出，通常形状为[B]。
            if predicted is None or reg_targets is None:  # 检查回归预测和连续目标是否同时存在。
                raise ValueError("回归任务需要 regression 和 reg_targets。")  # 缺少回归预测或真实连续目标时直接报错。
            predicted = predicted.float().reshape(-1)  # 把预测转为FP32一维[B]，避免[B,1]与[B]广播形成错误损失矩阵。
            target = reg_targets.float().reshape(-1)  # 把真实目标同样转为FP32一维[B]，与预测严格对齐。
            if predicted.shape != target.shape:  # 核对预测和目标的样本数量/形状相同。
                raise ValueError("回归预测与目标的形状不一致。")  # 形状不匹配时拒绝计算MSE，防止广播掩盖错误。
            reg_loss = F.mse_loss(predicted, target)  # 计算当前训练量纲下的平均平方误差；默认是train-only标准化AP，不在此反标准化。
            details["regression_loss"] = reg_loss.detach()  # 把回归损失脱离计算图后加入日志。
        if self.task == "classification":  # 处理纯分类任务的总损失。
            total = cls_loss  # 单分类总目标直接等于分类损失，不加入回归项。
        elif self.task == "regression":  # 处理纯回归任务的总损失。
            total = reg_loss  # 单回归总目标直接等于MSE。
        else:  # 剩余情况为联合任务，需要组合两项损失。
            losses = torch.stack([cls_loss, reg_loss])  # 把分类和回归标量堆叠成长度2的张量，保持梯度连接。
            weights = self.task_weights()  # 依据当前框架获取实际任务系数，可能是固定值或可学习值。
            details["classification_weight"] = weights[0].detach()  # 记录分类权重的脱离计算图副本。
            details["regression_weight"] = weights[1].detach()  # 记录回归权重的脱离计算图副本。
            if self.framework == "Uncertainty":  # Uncertainty框架采用带log variance正则项的联合目标。
                s = self.log_variances.clamp(self.log_var_min, self.log_var_max)  # 取得受边界约束的两个log variance。
                total = (weights * losses).sum() + s[0] + 0.5 * s[1]  # 计算 exp(−s_cls)L_cls+s_cls+0.5exp(−s_reg)L_reg+0.5s_reg；两个任务和权重共同学习。
                details["log_var_classification"] = s[0].detach()  # 把分类log variance加入本批日志。
                details["log_var_regression"] = s[1].detach()  # 把回归log variance加入本批日志。
            elif self.framework == "GradNorm":  # 进入项目采用的共享特征GradNorm分支。
                # 网络权重只由任务损失更新；动态任务权重只由平衡项更新。  # 原注释说明梯度路由：网络从任务损失学习，任务权重从平衡罚项学习。
                total = (weights.detach() * losses).sum()  # 组合任务损失时detach权重，让该项更新网络但不直接推动GradNorm权重参数。
                if self.training and torch.is_grad_enabled():  # 只有训练且启用梯度时才求共享特征梯度范数；验证阶段无需此操作。
                    features = outputs.get("features")  # 取出两个任务头共同使用的融合features[B,D_fused]。
                    if features is None or not features.requires_grad:  # 核对共享特征存在且保留自动微分图。
                        raise ValueError("GradNorm 训练需要带计算图的共享 features。")  # 没有共享计算图就无法计算GradNorm，报错而不忽略权重优化。
                    if not bool(self.has_initial_losses):  # 检查是否首次进入GradNorm训练，需要记录初始任务损失。
                        with torch.no_grad():  # 保存初始参照值时关闭梯度，因为参照不能被训练更新。
                            self.initial_losses.copy_(losses.detach().clamp_min(1e-8))  # 将第一批两个任务损失脱离图后保存，并设最小正值避免后续除零。
                            self.has_initial_losses.fill_(True)  # 标记初始损失已记录，后续批次继续使用同一参照。
                    base_norms = torch.stack([  # 开始计算两个任务分别对共享特征的梯度范数。
                        torch.linalg.vector_norm(torch.autograd.grad(loss, features, retain_graph=True, create_graph=False)[0].detach().float())  # 对一个任务损失求features梯度并取整个张量的L2范数；保留主图供最终backward，但不构造二阶ESM梯度图。
                        for loss in (cls_loss, reg_loss)  # 分别对分类和回归两个损失执行上述求导。
                    ]).clamp_min(1e-8)  # 把两项范数堆成长度2向量并下限截断，避免零范数导致不稳定比例。
                    current_norms = weights * base_norms  # 将基础梯度范数乘实际任务权重，得到当前加权梯度强度。
                    with torch.no_grad():  # 目标梯度范数作为固定参照计算，不从目标值反向更新网络或权重。
                        ratios = losses.detach() / self.initial_losses.clamp_min(1e-8)  # 用当前损失除初始损失得到任务相对下降速度，分母设下限防除零。
                        inverse_rates = ratios / ratios.mean().clamp_min(1e-8)  # 再除以两个任务的平均比例，得到相对逆训练速度；值越大代表下降相对更慢。
                        target_norms = current_norms.detach().mean() * inverse_rates.pow(self.gradnorm_alpha)  # 用平均当前范数乘逆速度的alpha次幂，构造希望各任务达到的目标梯度强度。
                    penalty = (current_norms - target_norms).abs().sum()  # 以当前加权范数和目标范数的绝对差之和作为平衡罚项。
                    total = total + self.gradnorm_lambda * penalty  # 把GradNorm系数乘平衡罚项加入网络任务损失，任务权重从该罚项获得梯度。
                    details["gradnorm_feature_penalty"] = penalty.detach()  # 记录脱离图的GradNorm特征平衡罚项，便于检查权重训练。
            else:  # 其余联合框架是EqualWeight或WeightedSum。
                total = (weights * losses).sum()  # 按固定权重直接求两项损失的加权和。
        if total is None or not torch.isfinite(total):  # 在返回前检查总损失存在且为有限数，及时发现NaN或无穷训练。
            raise FloatingPointError("损失为非有限数，请检查输入、特征和学习率。")  # 总损失异常时抛出数值错误，提示检查输入、特征与学习率。
        # 模型选择可使用该固定权重指标，避免动态任务权重改变联合目标尺度。  # 原注释指下面记录未加动态权重的任务损失和；实际选模由runner使用固定NLL/RMSE指标，EDL此值仍可能含退火KL。
        details["monitor_loss"] = sum(v for v in (cls_loss, reg_loss) if v is not None).detach()  # 把已存在的分类/回归损失求和并detach，作为日志中的monitor_loss；不用于本项目runner默认早停。
        details["total_loss"] = total.detach()  # 记录总训练损失的detach副本，避免日志保存整个反向图。
        return total, details  # 返回可训练总损失和仅供记录的明细，runner随后执行backward和优化器更新。
