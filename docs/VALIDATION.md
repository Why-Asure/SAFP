# 交付验收记录 · 0.4.0rc1

本轮在 Linux x86_64 的独立 Python 3.12.16 环境进行。CPU 依赖来自
`env/requirements-linux-cpu-py312.lock`。以下结果只反映程序能否运行和数据是否按预期传递。

|步骤|检查结果|
|---|---|
|安装|PyTorch 2.5.1+cpu、Transformers 4.46.3、PEFT 0.13.2。可编辑安装、`pip check` 和 `import safp.runner` 通过|
|测试|52 项 unittest 通过，包括权重、划分、输入校验、前导零编号和跨模型对照防错|
|训练|人工 60 行数据、随机微型两层 ESM，训练集 29、验证集 13、测试集 18。独立分类、独立回归和可选联合任务各训练 2 轮|
|核对|两个单任务的测试指标复算和保存后重载均通过。首轮 smoke 的概率与原尺度 AP 最大绝对重载差分别约 2.94×10⁻⁸ 和 4.96×10⁻⁸|
|搜索|枚举 64 条五肽。smoke 特意放宽阈值覆盖非空过滤、相似度、候选筛选和两张诊断图。另用默认阈值试跑，验证零候选时保留摘要并跳过绘图|
|突变|一对人工六肽，含 WT 的单点表 240 行，B 的 K=1 穷举 114 条，K=2 穷举 5415 条。短程 GA、匹配核对、双突变上位性和绘图通过，编号 `001` 保留|
|解释图|生成 5 份 PNG、5 份 PDF 及对应原始表。全部来自随机微型模型|
|新增入口|`study.py train` 使用微型基座和正式 L2 配置分别训练 1 轮，执行审计、指标复核及重载。`screen` 与 `mutate --quick` 使用 smoke 的两个独立模型进行试跑|

## 在新目录中复查

```bash
python -m pip check
python -m compileall -q safp tests tools workflows *.py
python -m unittest discover -s tests -v
python tools/smoke.py --design --figures --out local/check
python study.py train --base local/check/tiny_random_esm --data local/check/data \
  --runs local/check_config --epochs 1
python study.py screen --cls local/check/runs/classification --reg local/check/runs/regression \
  --limit 64 --out local/check_screen
python study.py mutate --cls local/check/runs/classification --reg local/check/runs/regression \
  --pairs examples/pairs.csv --dataset examples/toy.csv --train local/check/data/train.csv \
  --quick --out local/check_mut
```

重新执行请改用新的输出目录。详细环境和正式数据命令见 [操作手册](OPERATIONS.md)。

## 验证边界

- 上述步骤未加载真实研究权重。尚未在集群 GPU 或真实全量五肽空间上重跑。首次交付时未执行远端 Actions；公开仓库导入后，初次 [GitHub Actions core 工作流](https://github.com/Why-Asure/SAFP/actions/runs/51987121548) 已成功完成（源码合并提交 `23a087e`）。远端检查仍为 CPU 工程测试，不代表真实模型或科研结果复现。
- 旧版分类样本预测与归档相符。旧回归候选检查点与历史预测表存在差异。详见 [历史回放](REPRODUCIBILITY.md)。
- 论文图表使用真实的每轮来源、测试集、特征参数和历史版本记录。模型分值仅供计算筛选。
