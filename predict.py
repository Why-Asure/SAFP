#!/usr/bin/env python3
# Unix解释器声明，使用环境中的python3启动脚本。
"""加载任一任务的完整 run，对单条序列或 CSV 进行推理。"""  # 模块说明：加载任一种已训练任务进行单条或批量预测。
from __future__ import annotations  # 延迟类型标注求值。

import argparse  # 导入命令行解析工具。
from pathlib import Path  # 导入Path以处理结果目录和存在性检查。

import pandas as pd  # 导入pandas，为单条输入构造与批量输入相同的表格形式。

from safp.data import load_prediction_csv  # 导入批量预测CSV读取函数，它负责识别序列列并规范化输入。
from safp.runner import predict_dataframe  # 导入完整run加载与批量推理接口。
from safp.utils import write_json  # 导入JSON安全写入工具，保存注意力权重。


def main():  # 定义预测命令的主入口。
    parser = argparse.ArgumentParser(description=__doc__)  # 创建解析器，并显示本文件文档说明。
    parser.add_argument("--run-dir", required=True, help="含 train_config.json、scalers.json 和 best_model 的训练输出目录")  # 要求提供完整训练run路径，以找到模型、配置、tokenizer和scaler。
    group = parser.add_mutually_exclusive_group(required=True)  # 建立必选且互斥的输入组：单条序列和CSV必须二选一。
    group.add_argument("--sequence", help="单条标准氨基酸序列")  # 允许用--sequence直接提供一条标准氨基酸序列。
    group.add_argument("--input-csv", help="包含 sequence/Feature 等序列列的 CSV")  # 允许用--input-csv提供多条肽的CSV文件。
    parser.add_argument("--sequence-column")  # 允许显式指定CSV中表示肽序列的列名。
    parser.add_argument("--output-csv", required=True)  # 要求明确指定预测结果CSV路径。
    parser.add_argument("--attention-json", help="可选：输出每个有效残基的注意力池化权重")  # 可选输出每条肽真实残基的注意力池化权重。
    parser.add_argument("--device", default="auto")  # 默认自动选择GPU或CPU进行推理。
    parser.add_argument("--batch-size", type=int, default=64)  # 默认每批推理64条肽，可根据显存调整。
    parser.add_argument("--external-ss-csv", help="新序列对应的SS3概率表，仅external_ss3模式需要")
    parser.add_argument("--external-ss-source", help="须与训练时的结构预测器及版本一致")
    args = parser.parse_args()  # 解析命令行参数并检查互斥输入。
    output = Path(args.output_csv)  # 将预测输出路径转成Path对象。
    if output.exists():  # 检查输出CSV是否已存在。
        parser.error(f"输出文件已存在：{output}；请指定新文件名。")  # 拒绝无意覆盖已有预测文件。
    if args.attention_json and Path(args.attention_json).exists():  # 若要求attention输出，同样检查对应文件是否已存在。
        parser.error("attention-json 文件已存在，请指定新文件名。")  # 对已有attention文件报错，避免覆盖分析记录。
    frame = pd.DataFrame({"sequence": [args.sequence]}) if args.sequence is not None else load_prediction_csv(args.input_csv, args.sequence_column)  # 单条输入转成一行表格；批量输入则通过专用读取函数加载。
    predictions, attention = predict_dataframe(args.run_dir, frame, device=args.device,  # 调用已训练模型推理，传入run路径、样本表和设备。
                                               batch_size=args.batch_size, export_attention=bool(args.attention_json),
                                               external_ss_csv=args.external_ss_csv, external_ss_source=args.external_ss_source)  # 传入推理batch大小，并根据是否指定JSON决定是否收集attention。
    output.parent.mkdir(parents=True, exist_ok=True)  # 创建预测CSV的父目录。
    predictions.to_csv(output, index=False)  # 保存逐样本预测；输出列由实际训练任务决定。
    if args.attention_json:  # 只有指定了attention JSON路径时才写入权重文件。
        write_json(args.attention_json, attention)  # 把收集到的残基位置、氨基酸和权重保存为JSON。
    print(predictions.head(10).to_string(index=False))  # 终端预览前10条结果，不额外显示DataFrame索引。
    print(f"已保存 {len(predictions)} 条预测：{output.resolve()}")  # 显示实际完成的样本数及结果文件绝对路径。


if __name__ == "__main__":  # 防止模块被导入时自动执行命令行预测。
    main()  # 直接运行脚本时进入main函数。
