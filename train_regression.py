#!/usr/bin/env python3
# Unix解释器声明，使用当前环境的python3执行脚本。
"""连续 AP 回归入口：训练使用 train-only 标准化标签，输出恢复原始 AP。"""  # 说明此入口的学习目标：预测连续AP；这是模块文档字符串。
from safp.cli import train_main  # 导入共同训练入口，复用参数解析、配置检查和训练调度。

if __name__ == "__main__":  # 只有直接运行本文件时才启动训练，其他模块导入时不会自动训练。
    train_main("regression")  # 将任务标识regression传给统一入口，决定构建的预测头和损失。
