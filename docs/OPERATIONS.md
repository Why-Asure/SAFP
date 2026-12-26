# SAFP-Research 安装与实验操作手册

**版本：GitHub 首发候选 0.4.0rc1（2026-12-26）**
适用：Linux、学校 HPC/Slurm；面向独立分类、独立回归、固定长度空间搜索与突变优化。
本手册提供新版可复现运行方法及原实验的核对方法。新的运行结果不是历史结果的自动复现；核对历史模型参见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

## 1. 项目目的和整体流程

```mermaid
flowchart TD
  A["肽序列与连续 AP"] --> B["检查数据并固定划分"]
  B --> C["独立分类模型"]
  B --> D["独立回归模型"]
  C --> E["同一序列的概率与 AP"]
  D --> E
  E --> F["固定长度搜索"]
  E --> G["父本单点突变"]
  F --> H["组成、相似度及多样性筛选"]
  G --> I["单位点及双位点穷举"]
  G --> J["遗传算法"]
  I --> K["比较搜索结果"]
  J --> K
```

分类标签定义为 AP>1.5 是 SAFP、AP≤1.5 是 Non-SAFP；连续 AP 原值不能被二分类标签替换。该阈值是本项目的数据定义，不代表已通过实验确认自组装。Full+Phys 的 ESM2 8M 骨干输出 320 维上下文特征；卷积核 3、5、7 的三个分支各 128 维；注意力池化 320 维与卷积 384 维及 5 个理化特征融合共 709 维。理化特征顺序为 MW、芳香性、不稳定指数、GRAVY、pI。模型用训练集拟合 StandardScaler，测试和新候选复用已保存参数。

## 2. 工作目录

建议把交付 ZIP 解压到新目录，保留服务器原有的 `~/SAFP-Research`。如已从 GitHub 克隆，请直接进入克隆的目录。从这里开始，所有实验指令都在含 `study.py` 和 `safp/` 的仓库根目录执行。

```bash
unzip -n SAFP-Research-v0.4.0rc1.zip
cd SAFP-Research-v0.4.0rc1/SAFP-Research
mkdir -p data models runs outputs local
```

`local/`、`models/`、`data/`、`runs/`、`outputs/` 均为不提交的本地材料。代码、配置、文档、人工示例才进入 GitHub。

## 3. 安装环境

### 3.1 新训练和新推理环境（推荐）
|项目|配置|
|---|---|
|操作系统|Linux x86_64；其他系统需重新验证|
|Python|3.12 推荐；项目声明 3.10–3.12|
|PyTorch|2.5.1，CPU 或与驱动相容的 CUDA wheel|
|Transformers / PEFT|4.46.3 / 0.13.2|
|Accelerate / tokenizers|0.34.2 / 0.20.3|
|Biopython|1.84|
|NumPy / Pandas|≥1.26,<3 / ≥2.1,<3|
|scikit-learn / SciPy|≥1.4,<2 / ≥1.11,<2|
|Matplotlib|≥3.8,<4|
|可选图|seaborn、SHAP、UMAP；见 requirements-figures.txt|
|GPU|训练和大规模扫描建议 GPU；需要节点可见的 CUDA 和足够显存，批大小按实际调整|

`environment.yml` 用于创建 Python 3.12 基础环境。安装助手按设备选择 PyTorch 版本，再安装其余依赖和本仓库。CPU 和 GPU 任选一种。如果需要两种环境，请分开创建。

```bash
conda env create -f environment.yml
conda activate safp-research
python tools/install.py --backend cpu
# 使用 CUDA 12.4 时，把上一行换成 python tools/install.py --backend cu124
python -m pip check
python -c "import safp.runner; print(safp.runner.__file__)"
```

没有 Conda 时可用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate` 替代创建和激活步骤。CPU 路线已在 Linux 下实际验证。GPU 路线需在分配到的节点复核。使用 `--dry-run` 可打印实际安装命令。手动安装时从以下两组选一组，在最后执行可编辑安装。

```bash
# Linux CPU
python -m pip install --no-deps torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r env/requirements-linux-cpu-py312.lock
```

```bash
# CUDA 12.4
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -r requirements-figures.txt \
  -r env/legacy-extra.txt -c env/constraints-py312.txt
```

```bash
python -m pip install -e . --no-deps
python -m pip check
python -c "import torch,transformers,peft; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"
```

### 3.2 原历史模型环境（单独保留）
原服务器实际记录：Python 3.9.23、PyTorch 2.6.0+cu124、Transformers 4.30.2、PEFT 0.3.0、Accelerate 0.20.3、Biopython 1.85、NumPy 1.26.4、Pandas 1.5.3、scikit-learn 1.6.1、SciPy 1.13.1。见 `env/legacy-server-verified.txt`，是当时采集的主要依赖清单，不是独立验证过的完整锁文件。
不要升级现有的历史环境（例如 ESM2_lora）。原 pip check 发现 torchvision、torchaudio 与 torch 冲突，核心 ESM2/LoRA 导入成功；在新环境不要安装不需要的图像或音频包。历史回放不要求安装新版 safp 包。具体旧模型回放见复现章节。

### 3.3 在 GPU 节点上检查
登录节点可能没有 GPU：`nvidia-smi` 不存在、torch.cuda.is_available() 为 False 并不表明训练节点 CUDA 安装失败。使用学校允许的 GPU 分区申请资源，进入计算节点再次运行检查。不在 master 登录节点运行全空间搜索。提交前记录：
```bash
python -m pip freeze > local/requirements_runtime.txt
conda env export --no-builds > local/environment_runtime.yml
python -m pip check > local/pip_check.txt 2>&1
```
GPU 节点上另保存 `nvidia-smi` 输出、torch/CUDA 版本与 Slurm 作业号。示例：
```bash
# 分区名、资源、时间须按集群实际规则调整
srun --partition=g-3090-2 --gres=gpu:1 --cpus-per-task=4 --time=01:00:00 --pty bash
conda activate safp-research
cd "$HOME/SAFP-Research-v0.4.0rc1/SAFP-Research"  # 按解压路径调整
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
```

## 4. 快速验收（人工数据）
```bash
python -m compileall -q safp tools workflows tests *.py
python -m unittest discover -s tests -v
python tools/smoke.py --design --out local/smoke_release
```
如需五幅解释图，另指定 `--figures` 和新的 --out 目录。程序生成 tiny random ESM 和人工标签，验证代码衔接、模型保存/重载、小规模搜索与 K=1 GA，不是论文数据。本版 Linux CPU 已通过 52 项自动化测试以及含五图的冒烟测试。具体命令和边界见 [VALIDATION.md](VALIDATION.md)。

## 5. 正式数据准备

准备获得授权的 CSV。
```csv
sequence,AP
ARHWTV,1.7
AEHVYG,1.2
```
上面两行为人工格式示例。正式数据须换成真实原始 AP，不能用示例凑结果。可识别旧 `Feature,Label`，建议显式指定真实列名，确保 Label 连续而非 0/1。保存原始数据只读副本。

### 路线 A：已有真实划分（历史核对优先）
把原 train/validation/test 文件放在本地指定目录或直接读取原目录，注意同一序列不能跨集合。如果分类与回归历史测试集不同，分别导入，不要为了共用一套划分擅自改变历史实验。
```bash
python prepare_data.py --mode external \
  --train-csv data/original_train.csv --val-csv data/original_val.csv \
  --test-csv data/original_test.csv --sequence-column sequence --ap-column AP \
  --output-dir data/prepared
```
如真实列名为 raw_label 等，替换 --ap-column。已有三份划分也可用 `--mode existing --split-dir data/old_splits`；严格 T4000 仅在确认为 4000 样本且符合独立集定义时用 --official-t4000。

### 路线 B：新对照实验
```bash
python prepare_data.py --mode random --data-csv data/peptides.csv \
  --sequence-column sequence --ap-column AP --seed 42 --val-fraction 0.2 \
  --test-fraction 0.1 --output-dir data/prepared
```
保存 train.csv、val.csv、test.csv 和 data_manifest.json。相同序列 AP 冲突默认报错；如确定采用均值处理，显式指定 `--conflict-policy mean`，并记录科学依据。合理同一划分用于新分类/回归公平对照。相似度留簇实验另外有 graph/ 和 tools/，不能与普通随机划分混称。

### 5.1 三个统一命令

以下适用于重新训练两个独立模型的实验。单独运行每个任务的命令见后文，选择一种方式即可。`study.py train` 自动顺序执行分类、回归、划分核对、指标复算及权重重载。默认使用 `data/prepared` 和 `runs`。模型保存后，两个下游模块都可以直接读取它们，互相没有先后依赖。

```bash
python study.py train --base "$HOME/esm2_8m_local" --device cuda
python study.py screen --device cuda --limit 1000 --out outputs/pilot
python study.py mutate --device cuda --pairs data/pairs.csv --dataset data/peptides.csv \
  --train data/prepared/train.csv --quick --out outputs/mutation_pilot
```

如要对五肽进行完整搜索、组成约束、相似度审计和绘图，可在试跑通过后执行下方命令。若两个模型训练集不同，将两份训练表都传给 `--train`，并在 `--reference` 选择含有同长度肽的组成参考集。两个 run 路径可通过 `--cls`、`--reg` 指定。

```bash
python study.py screen --length 5 --full --device cuda --out outputs/L5_full \
  --reference data/prepared/train.csv --train data/prepared/train.csv
python study.py mutate --pairs data/pairs.csv --dataset data/peptides.csv \
  --train data/prepared/train.csv --out outputs/AB_full --device cuda
```

- 任一子命令可加 `--dry-run` 查看计划。省略 `--device` 时统一入口使用 CPU。
- `--quick` 仍完整穷举 K=1 和 K=2，GA 仅用 1 个种子、12 个体和 3 代。正式 GA 默认 K=1、2、3，5 个种子，目标种群 200，最多 100 代。若固定 K 可选序列少于目标种群，实际去重后规模受搜索空间限制。
- `screen` 输出目录下含 `screen/`。同时传入两个参考参数时会按实际候选数继续生成 `filter/`、`figures/`。空结果不会强制绘图。
- `mutate` 的 `--train` 只标注该份参考表中的父本重合情况。两个训练集不同时，分别审计。重试时为 `--out` 或 `--runs` 选择新目录。
- 完整模型需保留整个 run，包括分词器、归一化器及训练配置。`study.py` 不接受单个旧版权重文件。

## 6. 分类任务
```bash
BASE="$HOME/esm2_8m_local"
python train_classification.py --config configs/classification_L2.json \
  --data-dir data/prepared --model-path "$BASE" --local-files-only \
  --run-name cls_L2 --device cuda --save-attention
```
无本地基座且可以联网时改用 Hugging Face ID `facebook/esm2_t6_8M_UR50D`，去掉 --local-files-only。须完整基座和 tokenizer。新配置默认 CE、L2、64 token（包含特殊 token），单任务分类头输出两类，Softmax 得 P(SAFP)；验证 NLL 选择权重并早停。P>0.5 判正，平局判负。训练采用训练集拟合理化 scaler。

## 7. 独立回归任务
```bash
python train_regression.py --config configs/regression_L2.json \
  --data-dir data/prepared --model-path "$BASE" --local-files-only \
  --max-length 32 --run-name reg_L2 --device cuda
```
历史 L2 回归使用 32 token；这里命令明确设置，不声称其他默认参数与历史训练完全相同。用 32 时超过 30 个正常单残基 token 的序列须按实际分词长度处理，不要无声截断。若目标标准化开启，MSE 优化标准化 AP，预测反标准化输出原单位 AP，验证原单位 RMSE 选模。分类和回归分别存权重，不共用训练头。需要联合任务对照可使用 train_multitask.py + configs/multitask.json，但不是四个主步骤的前提。

### 7.1 结果与预测
```bash
python tools/audit.py --runs runs/cls_L2 runs/reg_L2
python verify_metrics.py runs/cls_L2
python verify_metrics.py runs/reg_L2
python verify_reload.py runs/cls_L2 runs/reg_L2 --device cpu
python predict.py --run-dir runs/cls_L2 --sequence ARHWTV --output-csv outputs/cls_one.csv --device cpu
python predict.py --run-dir runs/reg_L2 --input-csv examples/query.csv --output-csv outputs/reg_batch.csv --device cpu
```
|输出|含义|
|---|---|
|train_config.json|明确骨干、层号、训练、损失、阈值|
|best_model/model.pt、tokenizer/|完整选定模型权重、分词器；新版格式|
|scalers.json|训练集拟合理化和可选 AP 参数|
|data_splits/、data_manifest.json|真实用过的划分和哈希|
|experiment_info.json、environment.json、source_snapshot/|模型指纹、环境、源码追溯|
|test_predictions.csv|逐样本真值、分类概率或 AP|
|final_metrics.json|分类 ACC/F1/MCC/AUC 等；回归 MAE/MSE/RMSE/R² 等|
|training_history.json / .csv|训练损失、验证指标、最佳轮次|
|checkpoints/last.pt|如中断，可从原配置续训|
每次训练必须使用新的 run-name；不混写旧结果。

## 8. 固定长度空间搜索
```bash
C=runs/cls_L2
R=runs/reg_L2
python workflows/search/01_exhaustive_screen_fixed_length.py \
  --classification_run "$C" --regression_run "$R" \
  --length 5 --max_sequences 1000 --p_threshold 0.90 --ap_threshold 1.5 \
  --batch_size 64 --generation_batch 512 --device cuda --out_dir outputs/screen_pilot
```
小规模试跑确认分数、输出和显存。试跑为字典序前缀，不用于全空间分布统计。完整五肽为 20^5=3,200,000 条；六肽 64,000,000 条，七肽 1,280,000,000 条，不能直接用同样时间预算。完整五肽命令：
```bash
python workflows/search/01_exhaustive_screen_fixed_length.py \
  --classification_run "$C" --regression_run "$R" --length 5 \
  --p_threshold 0.90 --ap_threshold 1.5 --batch_size 128 --generation_batch 4096 \
  --device cuda --save_stage1 --out_dir outputs/screen_L5
```
两个单任务模型都对每个生成序列打分，再以 P≥0.90 和预测 AP≥1.5 取交集；这不是两个串行前向的计算剪枝。输出现阶段命中/背景表、screen_summary.json 和 design_manifest.json。一个模型/任务的 std=0 仅为兼容表结构，不表示预测没有不确定性。旧搜索代码的联合模型模式仍可用，但其分数不等于两独立模型。
筛选使用训练参考，不能偷看测试集确定阈值。如果确实要照历史流程构建全表组成窗口，单独标注数据来源：
```bash
python workflows/search/02_filter_composition_and_similarity.py \
  --candidates outputs/screen_L5/L5_joint_candidates_raw.csv \
  --dataset data/prepared/train.csv --train_csv data/prepared/train.csv \
  --novelty_threshold 0.65 --audit_limit 20000 --top_diverse 100 \
  --out_dir outputs/filter_L5
python workflows/search/03_plot_screen_results.py \
  --audited_csv outputs/filter_L5/audited_candidates.csv \
  --final_csv outputs/filter_L5/final_candidates.csv --out_dir outputs/screen_figures
```
组成参考需有同长度数据。最大相似度：对训练参考所有序列允许无 gap 相对滑动，按较长长度归一化的最大 exact-match 率；保留 MaxSim<0.65 且未被训练序列精确包含的候选。这里与某些历史固定 position-identity 定义不同，勿混用。audit_limit>0 时大池仅审计 top+random 子集；`--audit_limit 0` 为全量审计，计算量更高。若无候选，不应强行绘制或宣称找到新肽。抗芳香捷径另跑 `--max_aromatic_count 1`，独立输出目录。旧五折 ensemble 重打分与参考集扩展、候选面板是可选后处理，详见脚本 --help，五折原联合目录不能冒充新版双模型。

## 9. A/B 突变优化实验
准备自己真实有 AP 的成对序列，A 通常 AP 高、B AP 低，等长不相同；pair_id 可含英文字母、数字、下划线或连字符，按字符串读取。每个编号恰有一条 A 和一条 B。审计要求 true_ap 与参考表一致，绝对容差为 0.000001。人工示例是 examples/pairs.csv。真实文件放 `data/pairs.csv`，列为 pair_id,role,sequence,true_ap；记录为什么选取各对。
```bash
C=runs/cls_L2
R=runs/reg_L2
P=data/pairs.csv
python workflows/ab/00_validate_pairs.py --dataset data/peptides.csv --pairs "$P" \
  --train_csv data/prepared/train.csv --out_dir outputs/pairs_audit
python workflows/ab/01_saturation_mutagenesis.py --pairs "$P" \
  --classification_run "$C" --regression_run "$R" --device cuda \
  --batch_size 64 --out_dir outputs/saturation
```
每条长度 L 共 L×19 非 WT 单点变体（另保留每位置一个 WT 格）。delta_AP = mutant_pred_AP - WT_pred_AP；不是与 WT 实际 AP 相减。A/B 各生成概率及 AP 变化表，B rescue 和 A knockout 是模型定义。记录 WT 模型预测及真实 AP 差异。
```bash
python workflows/ab/02_exhaustive_minimal_edits.py --pairs "$P" \
  --saturation_dir outputs/saturation --classification_run "$C" --regression_run "$R" \
  --ks 1 2 --device cuda --batch_size 128 --out_dir outputs/exact
python workflows/ab/03_mutation_guided_ga.py --pairs "$P" \
  --saturation_dir outputs/saturation --classification_run "$C" --regression_run "$R" \
  --ks 1 2 3 --population 200 --generations 100 --elite_n 10 \
  --crossover_rate 0.6 --mutation_rate 0.2 --guidance_prob 0.70 \
  --seeds 11 22 33 44 55 --device cuda --batch_size 128 --out_dir outputs/ga
```
exact K 位点穷举有 C(L,K)×19^K 个序列；GA 由单点突变得分引导位置/氨基酸采样，交叉、变异、精英保留，每次严格保持 K 个替换位点。可行性判定为 AP>1.5 且 P>0.90（严格大于，原实验算法保留，与筛选的 >= 不同）；优先可行，再按 AP、P 和较小 raw5 理化距离排序。若没有可行候选，仍可能输出排名第一的不可行序列，必须查看 feasible。K1/K2 与完全穷举比较，K3 没有穷举便不能声称最优。对同一批父本及同一模型用相同阈值。
```bash
python workflows/ab/04_epistasis_analysis.py --pairs "$P" \
 --saturation_dir outputs/saturation --exhaustive_dir outputs/exact --out_dir outputs/epistasis
python workflows/ab/06_compare_ga_vs_exhaustive.py --exhaustive_dir outputs/exact \
 --ga_dir outputs/ga --require-matched-inputs --out_csv outputs/ga_vs_exact.csv
python workflows/ab/05_make_figures.py --saturation_dir outputs/saturation \
 --ga_dir outputs/ga --epistasis_dir outputs/epistasis --out_dir outputs/mutation_figures
```
|输出|用途|
|---|---|
|saturation_mutagenesis_long.csv、wt_model_baselines.csv|单突变全表及基准|
|每对/K 的 all.csv、exhaustive_summary.csv|完整穷举与最优排名|
|ga_best_each_run.csv、ga_best_by_pair_K.csv|多种子结果、汇总|
|每个 seed history.csv、archive.csv|收敛轨迹和访问过的候选|
|epistasis.csv 类别文件|双突变效应相对单突变可加性|
|ga_vs_exact.csv|AP gap 与是否同序列；需同时核对可行性|
|design_manifest.json|模型来源、指纹、父本文件 SHA256 和参数|
每次步骤指定新的输出目录，以保留记录；步骤 02/03 检查步骤 01 模型和父本指纹。新版适配器只接受新版完整 run，不支持旧 pytorch_model.bin 单任务权重直接转换。

## 10. 可选分析和历史实验

```bash
C=runs/cls_L2
R=runs/reg_L2
python interpretability_single_task.py --classification-run "$C" --regression-run "$R" \
  --output-dir outputs/interpretability --device cpu
```
此入口适用于新版 run。历史五图用已有服务器回放工具和解释性提取程序，参见 REPRODUCIBILITY.md。LoRA 消融、不同骨干、SS3、联合对照等保留在原训练配置、make_experiments.py 等扩展脚本中，默认不混入论文主模型；外部 SS3 需要候选逐条特征，当前设计适配器不自动生成。

## 11. 上传 GitHub
上传助手在外层目录，具体步骤见 [RELEASE.md](RELEASE.md)。仓库只包含代码、安装配置、说明和人工示例。作者的实验数据、模型及研究记录留在服务器。首次上传使用经过检查的 Git 快照，不会将后来复制到源码目录中的文件一并上传。

## 12. 常见故障

|现象|检查和处理|
|---|---|
|`No module named safp`|确认在内层根目录，检查 `which python`，在同一环境重新执行 `python -m pip install -e . --no-deps`，再导入 `safp.runner`|
|看不到 GPU|在计算节点复查 `nvidia-smi` 及 `torch.cuda.is_available()`。CPU wheel 不能使用 GPU。不要在旧环境内混装|
|找不到历史权重或形状不符|旧版 `pytorch_model.bin` 与新版 `model.pt` 存在结构差异。核对训练脚本、分词器、scaler 和模型路径，见 [历史回放](REPRODUCIBILITY.md)|
|训练目录已存在|使用新的 `--runs`，分类或回归单独启动时换 `--run-name`，保留原有结果|
|显存不足|训练入口用 `--batch-size` 减小批量，搜索与突变统一入口用 `--batch`。记录改动|
|缺少相同长度参考或筛选结果为空|检查 `screen_summary.json`、参考表的列名与长度，记录实际为零的阶段|
|父本 AP 冲突或模型来源不符|核对原始表、编号和精度，使用同一份 pairs、同一对模型和阈值重新生成上游表|
