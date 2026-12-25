#!/usr/bin/env python3
# Unix解释器声明，使用当前环境的python3执行脚本。
"""分类+回归联合入口：共享特征网络，默认同方差不确定性加权。"""  # 说明此入口的学习目标：联合预测类别和连续AP；这是模块文档字符串。
from safp.cli import train_main  # 导入共同训练入口，复用参数解析、配置检查和训练调度。

if __name__ == "__main__":  # 只有直接运行本文件时才启动训练，其他模块导入时不会自动训练。
    train_main("multitask")  # 将任务标识multitask传给统一入口，决定构建的预测头和损失。
