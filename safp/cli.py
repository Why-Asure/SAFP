"""三个任务入口的共同参数解析。"""  # 模块说明：集中处理三项任务相同的命令行选项。
from __future__ import annotations  # 延迟求值类型标注，降低导入时的类型依赖。

import argparse  # 导入argparse，为训练脚本提供--help和参数检查。
import json  # 导入JSON工具，用于打印训练完成后的输出路径。
from pathlib import Path  # 用Path处理run目录与配置文件路径。

from .config import load_config, validate_config  # 导入配置加载与合法性检查函数。


def train_main(task):  # 定义三入口共同调用的train_main；task决定具体训练目标。
    parser = argparse.ArgumentParser(description=f"自组装肽 {task}：ESM2 + LoRA + CNN + Attention + PhysChem")  # 创建命令行解析器，在帮助信息中显示当前任务及模型结构。
    parser.add_argument("--config", help="JSON 配置文件；相对路径以当前工作目录为基准")  # 允许指定JSON配置；相对路径按运行命令所在目录解释。
    parser.add_argument("--data-dir", help="prepare_data.py 已保存且含 data_manifest.json 的目录")  # 指定已准备且有manifest的划分目录，不接受原始CSV替代该目录。
    parser.add_argument("--model-path", help="与 backbone-family 对应的本地权重目录或模型 ID")  # 指定本地预训练模型路径或远程模型ID。
    parser.add_argument("--backbone-family", choices=["esm", "protbert", "prott5"])
    parser.add_argument("--tuning-mode", choices=["frozen", "lora", "full"])
    parser.add_argument("--representation-dim", type=int)
    parser.add_argument("--feature-mode", choices=["phys5", "phys5_ssprop3", "phys5_aac20", "phys5_external_ss3"])
    parser.add_argument("--external-ss-csv", help="独立预测的SS3概率表；sequence/ss_h/ss_e/ss_c")
    parser.add_argument("--external-ss-source", help="外部二级结构预测器的名称及版本")
    parser.add_argument("--backbone-learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-root")  # 允许覆盖保存各次实验的根目录。
    parser.add_argument("--run-name", help="新 run 名称；已存在则拒绝覆盖")  # 指定本次实验名；运行器会防止覆盖已有同名run。
    parser.add_argument("--epochs", type=int)  # 将训练轮数作为整数选项读取。
    parser.add_argument("--batch-size", type=int)  # 将训练微批次大小作为整数读取。
    parser.add_argument("--eval-batch-size", type=int)  # 设置验证、测试时的批次大小。
    parser.add_argument("--grad-accum", type=int)  # 设置更新一次优化器前累积的微批次数。
    parser.add_argument("--learning-rate", type=float)  # 将学习率解析为浮点数，支持3e-5这样的写法。
    parser.add_argument("--layer-index", type=int, help="-1 最后一层，2 为 hidden_states[2]")  # 设置ESM提取层，-1为末层，2为第二层输出。
    parser.add_argument("--max-length", type=int, help="含分词器特殊 token；实际编码超长报错，不截断")  # 设置含BOS/EOS的最大token长度，超长时不会自动截短。
    parser.add_argument("--classification-loss", choices=["ce", "edl"])  # 分类与联合任务可选择ce或edl。
    parser.add_argument("--loss-framework", choices=["Uncertainty", "EqualWeight", "WeightedSum", "GradNorm"])  # 联合任务可选择四种损失权重策略。
    parser.add_argument("--device", help="auto/cpu/cuda/cuda:0")  # 接收CPU或CUDA设备设置。
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"])  # 接收全精度、FP16或BF16设置。
    parser.add_argument("--local-files-only", action="store_true", help="只读取本地模型或缓存")  # 布尔开关：出现此参数时只读取本地模型文件与缓存。
    parser.add_argument("--save-attention", action="store_true", help="保存测试样本的残基池化权重")  # 布尔开关：要求训练结束后额外导出测试样本的池化attention。
    parser.add_argument("--no-plots", action="store_true")  # 布尔开关：关闭评估图生成。
    parser.add_argument("--resume", help="本代码中断的 run 目录或 checkpoints/last.pt；不改变原调度")  # 指定中断run或last.pt，使用原有优化器状态与调度恢复。
    args = parser.parse_args()  # 实际解析用户输入的参数；没有提供的普通选项为None。
    config_path = args.config  # 先使用用户显式提供的配置文件路径。
    if args.resume and not config_path:  # 若正在续训且未指定配置，则自动寻找原run的配置。
        resume_path = Path(args.resume)  # 把--resume字符串转换为Path对象。
        directory = resume_path if resume_path.is_dir() else resume_path.parent.parent  # 输入run目录直接使用；输入checkpoints/last.pt则向上两级得到run目录。
        config_path = directory / "train_config.json"  # 定位原run中的train_config.json。
    cfg = load_config(config_path, task=task)  # 按当前入口任务加载配置，并检查任务与配置是否一致。
    overrides = {  # 开始构造可被命令行覆盖的顶层路径/名称字段。
        "data_dir": args.data_dir, "output_root": args.output_root, "run_name": args.run_name,  # 收集数据目录、输出根目录和运行名称三个可选覆盖值。
    }  # 结束顶层覆盖字段字典。
    cfg.update({k:v for k,v in overrides.items() if v is not None})  # 只覆盖真正提供的参数，避免None把原JSON配置清空。
    for key, value in {"epochs": args.epochs, "train_batch_size": args.batch_size,  # 开始逐项对应命令行训练选项与内部配置键。
                       "eval_batch_size": args.eval_batch_size, "gradient_accumulation_steps": args.grad_accum,  # 对应验证batch和梯度累积设置，名称在命令行和字典中不同。
                       "learning_rate": args.learning_rate, "device": args.device, "mixed_precision": args.mixed_precision}.items():  # 继续映射学习率、设备和精度，随后遍历这一组设置。
        if value is not None:  # 仅在命令行显式给值时进行覆盖。
            cfg["training"][key] = value  # 写入training子字典，保留其他训练设置。
    for key, value in {"pretrained_model_name_or_path": args.model_path, "layer_index": args.layer_index,  # 开始映射模型路径和ESM表示层的覆盖值。
                       "max_length": args.max_length}.items():  # 加入最大编码长度，并遍历模型参数覆盖字典。
        if value is not None:  # 跳过没有显式设置的模型参数。
            cfg["model"][key] = value  # 写入model子字典。
    for key, value in {"backbone_family": args.backbone_family, "tuning_mode": args.tuning_mode,
                       "representation_dim": args.representation_dim}.items():
        if value is not None:
            cfg["model"][key] = value
    for key, value in {"mode": args.feature_mode, "external_ss_csv": args.external_ss_csv,
                       "external_ss_source": args.external_ss_source}.items():
        if value is not None:
            cfg["features"][key] = value
    if args.backbone_learning_rate is not None:
        cfg["training"]["backbone_learning_rate"] = args.backbone_learning_rate
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.classification_loss is not None:  # 检查用户是否要求切换分类损失。
        if task == "regression":  # 回归单任务没有分类头，因此不接受这个分类专用参数。
            parser.error("回归入口不使用 --classification-loss。")  # 给出回归入口误传分类损失选项的错误。
        cfg["loss"]["classification_loss"] = args.classification_loss  # 将ce或edl写入实际损失配置。
    if args.loss_framework is not None:  # 检查用户是否显式指定联合权重框架。
        if task != "multitask":  # 只有multitask入口允许切换联合权重。
            parser.error("--loss-framework 只对联合训练入口适用。")  # 对单任务误传--loss-framework的情况报错。
        cfg["loss"]["framework"] = args.loss_framework  # 保存本次联合训练的权重框架名称。
    if args.local_files_only:  # 检查是否启用了只读取本地文件的开关。
        cfg["model"]["local_files_only"] = True  # 将模型加载设置改为local_files_only=True。
    if args.save_attention:  # 检查是否请求导出残基attention。
        cfg["output"]["save_attention"] = True  # 启用训练结束后的测试attention保存。
    if args.no_plots:  # 检查是否请求关闭评估图。
        cfg["output"]["plots"] = False  # 将plots设为False，仅影响绘图，不改变模型训练。
    validate_config(cfg)  # 对命令行覆盖后的最终配置再次检查。
    from .runner import run_training  # 延迟导入训练器，使只查看--help时无需加载整个深度学习运行模块。
    run = run_training(cfg, resume_from=args.resume)  # 调用共同训练流程，并接收实际生成或恢复的run目录。
    print(json.dumps({"run_dir": str(run), "test_predictions": str(run/"test_predictions.csv"),  # 构造训练完成后的JSON摘要，包含run目录和测试预测CSV。
                       "metrics": str(run/"final_metrics.json")}, ensure_ascii=False, indent=2))  # 加入指标文件路径并以易读缩进打印，中文保持可读。
