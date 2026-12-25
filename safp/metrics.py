"""指标均从逐样本预测重算；回归使用反标准化后的原始 AP。"""  # 说明本模块从逐样本预测重算指标，回归指标使用原始AP量纲。
from __future__ import annotations  # 推迟类型标注求值，保持模块导入兼容。

from pathlib import Path  # 导入Path，用于评估图输出目录。

import numpy as np  # 导入NumPy，进行概率数组、误差和数值运算。
from scipy.stats import pearsonr, spearmanr  # 导入Pearson与Spearman相关系数函数，分别衡量线性与秩相关。
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,  # 开始导入准确率、平均精确率和混淆矩阵等分类指标。
                             f1_score, matthews_corrcoef, mean_absolute_error,  # 继续导入F1、MCC和回归平均绝对误差。
                             mean_squared_error, precision_score, r2_score,  # 继续导入MSE、分类精确率和回归决定系数。
                             recall_score, roc_auc_score, precision_recall_curve,  # 继续导入召回率、ROC AUC以及PR曲线计算函数。
                             roc_curve, auc)  # 导入ROC曲线和通用梯形面积函数，结束多行导入。


def classification_metrics(y_true, probability):  # 定义分类评估接口，输入真实0/1标签和正类SAFP概率。
    y = np.asarray(y_true, dtype=int)  # 将真实标签统一为整数NumPy数组。
    p = np.asarray(probability, dtype=float)  # 将模型正类概率统一为浮点NumPy数组。
    predicted = (p > 0.5).astype(int)  # p==0.5 与两类 argmax 一致：负类。  # 以正类概率严格大于0.5判正；精确等于0.5时判负。
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()  # 按固定类别顺序计算混淆矩阵，并展开为TN、FP、FN、TP。
    two_classes = len(np.unique(y)) == 2  # 判断真实标签是否同时包含两类，决定AUC是否可报告。
    # 平均精确率 AP 与梯形 PR 面积分开，避免旧文件 AUPRC 定义混淆。  # 说明平均精确率与梯形PR面积采用不同定义，分别保存。
    pr_area = None  # 默认PR面积为空，避免对缺少一类的数据赋予假数值。
    if two_classes:  # 只有正负两类均存在时才计算PR面积。
        precision, recall, _ = precision_recall_curve(y, p)  # 计算不同分类概率阈值下的精确率和召回率序列。
        pr_area = float(auc(recall, precision))  # 沿召回率轴对精确率做梯形积分，得到pr_auc_trapezoid。
    clipped = np.clip(p, 1e-12, 1 - 1e-12)  # 仅为计算对数损失把概率限制在开区间内，防止log(0)。
    return {  # 开始返回分类指标字典。
        "n": len(y), "n_positive": int(y.sum()), "accuracy": accuracy_score(y, predicted),  # 记录样本数、真实正类数和总体分类准确率。
        "precision": precision_score(y, predicted, zero_division=0),  # 计算TP/(TP+FP)；没有预测正例时按zero_division规则返回0。
        "recall": recall_score(y, predicted, zero_division=0),  # 计算TP/(TP+FN)；分母为0时按此函数规则返回0。
        "sensitivity": tp / (tp + fn) if tp + fn else None,  # 另以显式公式记录敏感性；没有真实正例时标为None。
        "specificity": tn / (tn + fp) if tn + fp else None,  # 计算TN/(TN+FP)；没有真实负例时标为None。
        "f1": f1_score(y, predicted, zero_division=0),  # 计算精确率与召回率的调和平均F1。
        "mcc": matthews_corrcoef(y, predicted),  # 计算利用四格混淆矩阵信息的Matthews相关系数。
        "roc_auc": roc_auc_score(y, p) if two_classes else None,  # 两类齐全时计算ROC AUC，否则保留None。
        "average_precision": average_precision_score(y, p) if two_classes else None,  # 计算分类的Average Precision，缺少一类时保留None。
        "pr_auc_trapezoid": pr_area,  # 保存前面计算的梯形PR面积，避免与Average Precision混用。
        "nll": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),  # 计算二分类平均负对数似然NLL，分类验证选模使用该值。
        "brier_score": float(np.mean((p - y) ** 2)),  # 计算预测概率与真实0/1标签的均方差，即Brier score。
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),  # 将四种混淆矩阵计数保存为普通整数，便于JSON输出。
        "decision_rule": "P(SAFP) > 0.5; exact ties are Non-SAFP",  # 记录概率转类别的具体阈值规则，便于以后核对。
        "auc_note": None if two_classes else "单一真实类别，ROC AUC 和 PR 面积不定义。",  # 对单一真实类别的数据说明为何AUC字段为空。
    }  # 结束分类指标字典并返回。


def regression_metrics(y_true, prediction):  # 定义连续AP回归评估函数。
    y = np.asarray(y_true, dtype=float)  # 把真实原始AP转换为浮点数组。
    p = np.asarray(prediction, dtype=float)  # 把反标准化后的预测AP转换为浮点数组。
    corr_ok = len(y) >= 2 and np.ptp(y) > 0 and np.ptp(p) > 0  # 至少有两个样本且真实值/预测值均非恒定时，才计算相关系数。
    mse = mean_squared_error(y, p)  # 计算原AP量纲下的均方误差。
    return {"n": len(y), "mae": mean_absolute_error(y, p), "mse": mse, "rmse": np.sqrt(mse),  # 返回样本数、MAE、MSE以及MSE平方根RMSE。
            "r2": r2_score(y, p) if len(y) >= 2 and np.ptp(y) > 0 else None,  # 真实AP有变化且样本足够时计算R²，否则标为空。
            "pearson_r": float(pearsonr(y, p).statistic) if corr_ok else None,  # 在满足条件时返回Pearson线性相关系数，否则为空。
            "spearman_r": float(spearmanr(y, p).statistic) if corr_ok else None,  # 在满足条件时返回Spearman秩相关系数，否则为空。
            "units": "original AP scale"}  # 标明回归指标使用原始AP量纲并结束返回字典。


def evaluate_predictions(frame):  # 根据预测表实际存在的列，自动评估已启用的任务。
    result = {}  # 初始化结果字典，未训练的任务不会强行生成指标。
    if "prob_safp" in frame:  # 表中有SAFP概率时，说明存在分类头输出。
        result["classification"] = classification_metrics(frame["label"], frame["prob_safp"])  # 使用真实label与prob_safp计算分类指标。
    if "predicted_ap" in frame:  # 表中有predicted_ap时，说明存在回归头输出。
        result["regression"] = regression_metrics(frame["ap"], frame["predicted_ap"])  # 使用真实ap与predicted_ap计算回归指标。
    if "head_disagreement" in frame:  # 联合任务输出含两个头的一致性标记时，额外计算不一致比例。
        result["head_disagreement_rate"] = float(frame["head_disagreement"].mean())  # 布尔列的均值就是两个头判断不同的样本比例。
    return result  # 返回按任务组织的指标字典。


def save_figures(frame, directory, history=None):  # 定义评估图输出接口；history可省略，省略时不画验证历史。
    """白底简洁图形，PNG 300dpi 与 PDF；只绘制实际获得的预测。"""  # 说明输出PNG 300dpi和PDF，图中使用真实预测而非预填示例分数。
    import matplotlib  # 按需导入Matplotlib，避免未绘图时加载额外模块。
    matplotlib.use("Agg")  # 使用无图形界面的Agg后端，适合服务器运行。
    import matplotlib.pyplot as plt  # 导入pyplot，以创建和保存图形。

    out = Path(directory)  # 把输出目录参数转为Path。
    out.mkdir(parents=True, exist_ok=True)  # 创建图像输出目录，已存在时允许继续写入本run的图。
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],  # 设置衬线字体，优先Times New Roman，缺失时使用DejaVu Serif。
                         "font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})  # 设置字号并以TrueType方式嵌入PDF/PS字体。

    def finish(fig, name):  # 定义嵌套辅助函数，将同一张图按统一规则保存。
        fig.tight_layout()  # 自动调整坐标轴与文字的留白，减少标签被遮挡。
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")  # 保存300dpi PNG，并裁去多余外围空白。
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight")  # 同时保存PDF版本，便于后续排版。
        plt.close(fig)  # 关闭图形对象以释放内存，避免批量绘图积累。

    if "prob_safp" in frame:  # 有分类概率时才绘制分类图。
        y, p = frame["label"].to_numpy(), frame["prob_safp"].to_numpy()  # 取出分类真实标签和SAFP预测概率。
        cm = confusion_matrix(y, p > .5, labels=[0, 1])  # 按0.5阈值构造2×2混淆矩阵，固定类别顺序。
        fig, ax = plt.subplots(figsize=(4, 3.6))  # 建立混淆矩阵图和坐标轴，设置图像尺寸。
        ax.imshow(cm, cmap="Blues")  # 把计数矩阵画成蓝色深浅热图。
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-SAFP", "SAFP"],  # 设置横纵类别刻度，横轴为预测类别。
               yticklabels=["Non-SAFP", "SAFP"], xlabel="Predicted class", ylabel="True class")  # 补齐纵轴真实类别文字和两个轴的含义。
        for i in range(2):  # 遍历混淆矩阵的两行。
            for j in range(2):  # 遍历当前行的两个单元格。
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i,j] > cm.max()/2 else "black")  # 在每格中央标计数，深色格用白字提高可读性。
        finish(fig, "confusion_matrix")  # 按统一保存函数输出confusion_matrix PNG/PDF。
        if len(np.unique(y)) == 2:  # 只有真实标签包含两类时才画ROC和PR曲线。
            fig, ax = plt.subplots(figsize=(4, 3.6))  # 创建ROC曲线画布。
            fpr, tpr, _ = roc_curve(y, p)  # 计算各阈值的假阳性率FPR和真正率TPR。
            ax.plot(fpr, tpr, color="#336B8A", label=f"AUC = {roc_auc_score(y,p):.4f}")  # 绘制ROC并在图例标出该组真实预测计算得到的AUC。
            ax.plot([0, 1], [0, 1], "--", color="gray", lw=.8)  # 画随机区分参考对角线，不作为模型拟合结果。
            ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0,1), ylim=(0,1.02))  # 标注FPR/TPR轴并把显示范围设到0至1附近。
            ax.legend(frameon=False)  # 显示不带边框的ROC图例。
            finish(fig, "roc_curve")  # 保存ROC曲线的PNG和PDF。
            fig, ax = plt.subplots(figsize=(4, 3.6))  # 创建PR曲线画布。
            precision, recall, _ = precision_recall_curve(y, p)  # 计算各阈值下的精确率和召回率。
            ax.plot(recall, precision, color="#49866B", label=f"Average precision = {average_precision_score(y,p):.4f}")  # 绘制PR曲线，图例展示Average Precision而非把它冒称梯形面积。
            ax.axhline(y.mean(), ls="--", color="gray", lw=.8, label="Positive fraction")  # 以真实正类比例画水平参考线，帮助判断PR表现。
            ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1), ylim=(0,1.02))  # 标注Recall和Precision坐标轴。
            ax.legend(frameon=False, fontsize=8)  # 设置较小的无边框图例，避免遮挡曲线。
            finish(fig, "pr_curve")  # 保存PR曲线图。
        fig, ax = plt.subplots(figsize=(4, 3.6))  # 创建正负样本预测概率分布图。
        for label, color in [(0,"#6B8EA3"), (1,"#D69B69")]:  # 依次给真实负类与正类分配颜色。
            ax.hist(p[y == label], bins=np.linspace(0,1,21), alpha=.65, color=color, label=["Non-SAFP","SAFP"][label])  # 按真实类别分别统计概率直方图，使用共同的0到1分箱。
        ax.set(xlabel="Predicted P(SAFP)", ylabel="Sequence count")  # 横轴标为SAFP预测概率，纵轴是序列条数而非百分比。
        ax.legend(frameon=False)  # 显示概率分布中的真实类别图例。
        finish(fig, "probability_distribution")  # 保存预测概率分布图。
    if "predicted_ap" in frame:  # 存在回归输出时绘制回归图。
        y, p = frame["ap"].to_numpy(), frame["predicted_ap"].to_numpy()  # 取出原始AP和反标准化预测AP。
        fig, ax = plt.subplots(figsize=(4, 3.6))  # 创建真实值—预测值散点图。
        ax.scatter(y, p, s=9, alpha=.45, color="#336B8A", rasterized=True)  # 绘制半透明散点，PDF中散点栅格化以控制文件体积。
        lo, hi = min(y.min(),p.min()), max(y.max(),p.max())  # 根据真实和预测AP共同决定参考线的数值范围。
        ax.plot([lo,hi],[lo,hi], "--", color="gray", lw=1)  # 画y=x身份线，理想预测应靠近这条线。
        ax.set(xlabel="Reference AP", ylabel="Predicted AP")  # 标注横轴真实AP、纵轴预测AP。
        finish(fig, "regression_scatter")  # 保存回归散点图。
        fig, ax = plt.subplots(figsize=(4, 3.6))  # 创建回归残差分布图。
        ax.hist(p-y, bins=min(40,max(5,int(np.sqrt(len(y))))), color="#6B8EA3")  # 统计预测AP减真实AP的残差；根据样本数限制分箱个数。
        ax.axvline(0, ls="--", color="gray", lw=1)  # 画残差等于0的参考竖线。
        ax.set(xlabel="Predicted AP − reference AP", ylabel="Sequence count")  # 说明残差的方向与纵轴计数含义。
        finish(fig, "regression_residuals")  # 保存残差图。
    if history:  # 只有传入训练历史时才画验证指标随epoch变化。
        fig, ax = plt.subplots(figsize=(4.6,3.4))  # 创建验证历史折线图。
        ax.plot([h["epoch"] for h in history], [h["validation_score"] for h in history], color="#336B8A")  # 从每轮记录中读取epoch和固定验证选择分数并连线。
        ax.set(xlabel="Epoch", ylabel="Validation selection score (lower is better)")  # 注明横轴轮数、纵轴选模分数，越小越好。
        finish(fig, "validation_history")  # 保存验证历史图。
