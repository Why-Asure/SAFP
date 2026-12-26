#!/usr/bin/env python3
# 脚本头指定通过环境中的python3执行；也可以显式运行python prepare_data.py。
# 模块说明：先固定一份数据划分，再让分类、回归和联合训练共同使用。
# 说明第一个命令示例用于导入已有图聚类实验划分，避免重新分割影响可比性。
# 示例命令选择existing模式，并指定已有划分目录和新的标准输出目录。
# 说明第二个示例采用独立训练/测试文件，验证集只从开发数据中划出。
# 示例使用external模式指定开发集和测试集；末尾反斜杠在说明文字中表示命令续行。
# 显式声明测试文件是官方T4000并指定输出位置；程序只核查数量/重叠，不认证来源。
"""准备一次固定数据划分，随后由分类、回归、联合任务共同使用。

示例（先导入现有 graph cluster 实验划分，最适合延续原实验）：
  python prepare_data.py --mode existing --split-dir /path/to/data_splits --output-dir data/prepared

示例（明确独立官方 train/test，验证集从 train 中产生）：
  python prepare_data.py --mode external --train-csv train.csv --test-csv T4000.csv \
    --official-t4000 --output-dir data/t4000
"""  # 结束模块文档；这些示例不会在导入文件时自动执行。

from __future__ import annotations  # 延迟求值类型注解，使参数和返回值类型说明不参与数据计算。

import argparse  # 导入argparse，用于解析用户在终端输入的路径、模式和划分选项。
import json  # 导入JSON工具，将数据准备结果打印为可读结构。
from pathlib import Path  # 导入Path，处理输入文件与输出目录的位置。

from sklearn.model_selection import train_test_split  # 导入分层随机划分工具，仅用于external没有给定验证集时从开发集中分出验证集。

from safp.data import (  # 开始从项目数据模块导入实际执行清洗、划分和保存的函数。
    group_splits,  # 导入已有cluster_id的整体留出函数，不在这里计算序列相似度。
    load_prepared_splits,  # 导入读取并核验标准manifest划分的函数。
    locate_existing_splits,  # 导入查找旧实验train/val/test文件名的兼容工具。
    random_splits,  # 导入按类别分层的随机划分函数。
    read_peptide_table,  # 导入原始CSV清洗、去重、AP解析和类别构造函数。
    save_prepared_splits,  # 导入保存标准CSV、来源信息和数据清单的函数。
)  # 结束数据模块函数导入列表。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行参数构建函数，返回ArgumentParser对象。
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # 创建解析器，将模块说明作为帮助文字，并保留示例的原始换行布局。
    parser.add_argument("--mode", choices=["existing", "external", "random", "group"], required=True)  # 要求明确选择existing、external、random或group模式，避免自动猜测实验协议。
    parser.add_argument("--output-dir", required=True, help="新的空目录；不覆盖已有实验划分")  # 要求提供新的输出目录；后续保存阶段会拒绝覆盖非空目录。
    parser.add_argument("--data-csv", help="random/group 的完整原始连续 AP 数据")  # 定义全体原始数据路径选项，只供random/group模式使用。
    parser.add_argument("--split-dir", help="existing 的已有 train/val/test 目录")  # 定义已有三份划分的目录选项，只供existing模式使用。
    parser.add_argument("--train-csv", help="external 的训练/开发集 CSV")  # 定义external模式的训练或开发集文件路径。
    parser.add_argument("--val-csv", help="external 的固定验证集 CSV；不填则从 train 分出")  # 定义可选验证文件；external未提供时才从开发集内部划分。
    parser.add_argument("--test-csv", help="external 的独立测试集 CSV")  # 定义external模式的独立测试文件，不能从测试中挑验证样本。
    parser.add_argument("--sequence-column", default=None)  # 允许显式指定序列列名；默认None表示依据别名识别。
    parser.add_argument("--ap-column", default=None)  # 允许显式指定连续AP列名，避免多个候选字段发生歧义。
    parser.add_argument("--cluster-column", default=None)  # 允许显式指定已有聚类编号列名。
    parser.add_argument("--threshold", type=float, default=1.5, help="SAFP=1 当且仅当 AP 大于该值")  # 定义AP分类阈值，默认1.5且正类必须严格大于它。
    parser.add_argument("--seed", type=int, default=42)  # 定义数据划分随机种子，默认42。
    parser.add_argument("--val-fraction", type=float, default=0.2,  # 定义验证比例，默认0.2，并在下一行解释不同模式下的分母。
                        help="random/group 中占全体比例；external 无 val 文件时占给定 train 的比例")  # random/group的比例以全体为基准；external自动分验证集时以给定开发集为基准。
    parser.add_argument("--test-fraction", type=float, default=0.1, help="仅用于 random/group")  # 定义测试比例，默认0.1，仅用于需要新建随机或按组划分的模式。
    parser.add_argument("--balanced-per-class", type=int, default=None,  # 定义可选的每类平衡抽样数；默认None表示不下采样。
                        help="仅 random；显式设为 2000 可准备旧 4000 平衡消融协议，默认使用完整数据")  # 说明仅random允许该选项，2000对应正负各2000的旧消融协议。
    parser.add_argument("--conflict-policy", choices=["error", "mean"], default="error",  # 定义同序列不同AP的处理方式，默认报错，也可明确选择均值聚合。
                        help="同一序列不同 AP 默认报错；mean 是显式改变样本标签的聚合选项")  # 说明mean会改变标签，不是无影响的去重开关。
    parser.add_argument("--official-t4000", action="store_true",  # 定义布尔开关，只有命令中出现--official-t4000时才为True。
                        help="仅 external：用户声明指定 test 是官方独立 T4000，并要求核查后恰为 4000 条")  # 说明它仅在external中用于用户声明，并要求整理后测试样本数为4000。
    return parser  # 返回配置完毕的命令行参数解析器。


def prepare(args: argparse.Namespace) -> dict:  # 定义根据解析参数执行数据准备的主函数，最后返回manifest。
    if args.official_t4000 and args.mode != "external":  # 检查是否在非external模式误用了官方T4000声明开关。
        raise ValueError("--official-t4000 只用于 external 独立测试文件。existing 会继承已核查 manifest 的声明。")  # 禁止此用法；existing只继承已有清单中的声明，不靠新开关改写原来源。
    if args.balanced_per_class is not None and args.mode != "random":  # 检查是否在非random模式使用平衡采样选项。
        raise ValueError("--balanced-per-class 仅用于明确指定的 random 平衡消融协议。")  # 拒绝在既有或按组划分上悄悄下采样，防止改变原实验协议。
    read_options = dict(  # 把几个共同的数据读取设置汇总成字典，供各模式一致调用。
        sequence_column=args.sequence_column,  # 传递用户指定的序列字段名。
        ap_column=args.ap_column,  # 传递连续AP字段名。
        cluster_column=args.cluster_column,  # 传递聚类编号字段名。
        threshold=args.threshold,  # 传递构造SAFP标签的AP阈值。
        conflict_policy=args.conflict_policy,  # 传递重复序列AP冲突的明确处理策略。
    )  # 结束共同读取参数字典。
    sources: list[Path] = []  # 初始化源文件路径列表，用来记录数据来源及哈希。
    reports = {}  # 初始化清洗报告字典，分别存储各输入文件的处理记录。
    official = args.official_t4000  # 先以命令参数作为是否声明官方T4000的状态；existing可能从旧manifest继承。
    enforce_clusters = False  # 默认不强制簇独立，只有相应协议或完整已有簇信息时再启用。
    if args.mode in {"random", "group"}:  # 进入从完整原始表新建划分的random/group分支。
        if not args.data_csv:  # 这两种模式必须指定全体数据CSV。
            raise ValueError(f"{args.mode} 模式需要 --data-csv。")  # 没有--data-csv时给出明确缺参错误。
        if any([args.split_dir, args.train_csv, args.val_csv, args.test_csv]):  # 检查是否同时传入了其他模式的目录或单独划分文件。
            raise ValueError(f"{args.mode} 不接受其他输入划分参数，以免误用文件。")  # 拒绝混用不同来源参数，防止程序读取用户未预期的数据。
        frame, reports["all"] = read_peptide_table(args.data_csv, **read_options)  # 读取全体CSV，规范序列、解析AP、去重并构造类别，同时保存清洗报告。
        sources.append(Path(args.data_csv))  # 把实际使用的原始CSV加入来源记录。
        options = dict(seed=args.seed, val_fraction=args.val_fraction, test_fraction=args.test_fraction)  # 汇总seed与验证/测试比例，供random和group使用相同参数形式。
        if args.mode == "random":  # 在新建划分分支中进一步判断是否采用类别分层随机划分。
            splits = random_splits(frame, **options, balanced_per_class=args.balanced_per_class)  # 调用random_splits，只有明确给balanced_per_class时才进行平衡下采样。
            protocol = "balanced_random_stratified" if args.balanced_per_class else "random_stratified"  # 根据是否平衡采样记录不同协议名，避免都笼统写成随机划分。
        else:  # 不是random则是group模式。
            splits = group_splits(frame, **options)  # 按已有cluster_id整体划分，组内样本不会被拆到不同集合。
            enforce_clusters = True  # 要求保存和后续加载时都核查簇编号不交叉。
            protocol = "precomputed_group_holdout"  # 将协议记录为已有组的留出，而不是新建相似度图聚类。
    elif args.mode == "existing":  # 进入直接复用已有train/val/test的existing分支。
        if not args.split_dir:  # existing必须提供原划分所在目录。
            raise ValueError("existing 模式需要 --split-dir。")  # 未给目录时停止，要求补充--split-dir。
        if any([args.data_csv, args.train_csv, args.val_csv, args.test_csv]):  # 检查是否混入原始全体数据或单独的三个文件路径参数。
            raise ValueError("existing 只接受 --split-dir；明确指定三个文件请使用 external。")  # existing只接受目录；如果想分别指定文件，需使用external。
        root = Path(args.split_dir)  # 将原划分目录转为Path对象。
        if (root / "data_manifest.json").is_file():  # 判断目录是否已有本代码支持的数据manifest。
            splits, original_manifest = load_prepared_splits(root)  # 若有，则按manifest读取并重新核验文件哈希、标签与跨集合重叠。
            if float(original_manifest["classification_threshold"]) != args.threshold:  # 检查当前命令阈值是否与原manifest完全一致。
                raise ValueError("已有 manifest 的分类阈值不同；不允许在复用划分时静默重标注。")  # 复用旧划分时不允许静默重标注，阈值不同需明确重新准备实验。
            sources = [root / original_manifest["splits"][name]["file"] for name in ("train", "val", "test")]  # 从原manifest取出三个实际CSV路径，而不是猜文件名。
            sources.append(root / "data_manifest.json")  # 把原manifest本身也作为来源文件记录下来。
            protocol = original_manifest["protocol"]  # 继承原划分协议名称，保留它的实验来源意义。
            enforce_clusters = bool(original_manifest.get("enforce_cluster_disjoint", False))  # 继承原清单是否要求cluster独立的规则。
            official = bool(original_manifest.get("official_t4000_declared", False))  # 继承原清单的官方T4000来源声明，不依据文件名重新猜测。
        else:  # 原目录没有manifest时，采用兼容旧版实验输出的路径。
            paths = locate_existing_splits(root)  # 根据支持的历史文件名查找三份CSV，若有不同版本歧义则停止。
            splits = {}  # 初始化将要导入的三个集合。
            for name, path in paths.items():  # 逐份遍历已经明确找到的训练、验证、测试文件。
                splits[name], reports[name] = read_peptide_table(path, **read_options)  # 分别规范旧CSV，并保留该文件的清洗记录；此处不重新分配样本集合。
                sources.append(path)  # 记录每份实际导入的文件路径。
            enforce_clusters = all("cluster_id" in frame for frame in splits.values())  # 三个集合都有cluster_id时启用组独立检查；部分缺失还会在后续数据核验中报错。
            protocol = "existing_group_splits" if enforce_clusters else "existing_explicit_splits"  # 依据是否拥有完整组信息，记录已有组划分或已有显式划分协议。
    else:  # 前述三种模式之外进入external；argparse已限制其只能是第四个合法选项。
        if not args.train_csv or not args.test_csv:  # external至少需要训练/开发集和独立测试集两个路径。
            raise ValueError("external 模式需要 --train-csv 和 --test-csv。")  # 缺少任一路径时停止，不能自动从别的数据充当测试集。
        if args.data_csv or args.split_dir:  # 检查是否同时给了完整原始数据或已有划分目录。
            raise ValueError("external 不接受 --data-csv/--split-dir。")  # 禁止混用其他模式的输入参数，保证external的来源清楚。
        train, reports["train_input"] = read_peptide_table(args.train_csv, **read_options)  # 规范化训练/开发集，并存储其清洗报告。
        test, reports["test_input"] = read_peptide_table(args.test_csv, **read_options)  # 独立规范化测试文件；测试AP只用于标签检查与最终评估，不用来划开发集。
        sources = [Path(args.train_csv), Path(args.test_csv)]  # 先记录训练和测试两个输入路径。
        if args.val_csv:  # 判断用户是否已明确提供固定验证集。
            val, reports["val_input"] = read_peptide_table(args.val_csv, **read_options)  # 有验证文件时直接导入、清洗，并记录其报告。
            sources.append(Path(args.val_csv))  # 将验证文件也加入来源记录。
        else:  # 未指定验证文件时才从训练/开发集内部划出验证集。
            if "cluster_id" in train:  # 如果开发集已有簇编号，则不能直接用随机分层拆散它。
                raise ValueError(  # 构造缺少按组验证集时的错误信息。
                    "external 的训练数据包含 cluster_id，但未提供验证集；"  # 说明已发现cluster_id，但用户没有提供独立验证集。
                    "请明确提供按组独立的 --val-csv，避免随机拆散已有组。"  # 要求明确提供按组独立的验证文件，以免破坏已有组协议。
                )  # 结束该错误信息，程序在此停止而不是偷偷改变分割方法。
            if not 0 < args.val_fraction < 1:  # 核查external的验证比例严格位于0和1之间。
                raise ValueError("external 的 --val-fraction 必须在 (0,1) 内。")  # 非法比例报错，防止开发集或验证集为空。
            try:  # 捕获开发集中类别过少等导致无法分层的错误。
                train, val = train_test_split(  # 调用分层拆分函数，只在给定开发集内产生训练集和验证集。
                    train, test_size=args.val_fraction, random_state=args.seed, stratify=train.label,  # 验证比例以当前开发集为分母，固定seed，并按label分层；完全不使用test文件。
                )  # 结束开发集内部的分层拆分调用。
            except ValueError as exc:  # 捕获开发集样本量或类别数量不够的情况。
                raise ValueError("给定开发集无法分层生成验证集，请检查各类数量或显式提供 --val-csv。") from exc  # 提示调整数据或直接提供验证文件，并保留底层异常链。
        splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test}  # 把三份数据组织成标准splits映射，训练和验证索引重新从0开始。
        enforce_clusters = all("cluster_id" in frame for frame in splits.values())  # 三个集合都有cluster_id时强制组不交叉；否则仍核查完全相同序列不交叉。
        protocol = "official_t4000_user_declared" if official else "external_fixed_test"  # 根据用户是否明确声明官方T4000，记录外部独立测试协议的具体名称。
    options = vars(args).copy()  # 复制所有命令行参数，作为本次数据准备的可复现记录。
    return save_prepared_splits(  # 调用统一保存函数，先核验三份数据再写CSV与manifest。
        splits,  # 传入本次实际得到的train/val/test表。
        args.output_dir,  # 传入用户指定的新输出目录。
        threshold=args.threshold,  # 记录并核验本次分类AP阈值。
        protocol=protocol,  # 保存上面各分支确定的数据协议名称。
        source_files=sources,  # 传入实际源文件列表，保存函数会记录文件哈希与大小。
        preparation_options=options,  # 传入完整准备参数，供后续核对当时如何生成划分。
        cleaning_reports=reports,  # 传入各来源的清洗报告与重复记录。
        enforce_cluster_disjoint=enforce_clusters,  # 传入是否必须满足cluster独立的协议要求。
        official_t4000_declared=official,  # 传入官方T4000声明状态；保存函数会再检查测试数量为4000。
    )  # 结束保存调用并返回manifest，不启动模型训练。


def main() -> None:  # 定义直接运行此脚本时执行的主入口。
    parser = build_parser()  # 创建前面定义的命令行解析器。
    args = parser.parse_args()  # 读取终端参数；缺必需参数或非法模式会由argparse给出帮助。
    try:  # 将数据准备过程放进可读的异常处理。
        manifest = prepare(args)  # 执行清洗、导入/划分、核验和保存，获得manifest。
    except (ValueError, FileNotFoundError, FileExistsError) as exc:  # 捕获常见的数据错误、缺文件或输出目录已占用错误。
        parser.exit(status=2, message=f"数据准备失败：{exc}\n")  # 以退出码2结束并打印简洁失败原因，便于终端和批处理脚本识别。
    summary = {  # 准备成功后整理需要展示给用户的摘要。
        "output_dir": str(Path(args.output_dir).resolve()),  # 输出准备目录的绝对路径，方便下一步训练设置--data-dir。
        "protocol": manifest["protocol"],  # 显示实际采用的数据协议。
        "classification_threshold": manifest["classification_threshold"],  # 显示写入清单的AP分类阈值。
        "splits": manifest["splits"],  # 显示三份划分的文件名、哈希、样本数量和分布统计。
        "warnings": manifest["diagnostics"]["warnings"],  # 显示数据核查过程中产生的非阻断警告。
    }  # 结束用户摘要字典。
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))  # 以缩进中文JSON打印摘要，并禁止NaN等非标准JSON数值。


if __name__ == "__main__":  # 只有直接执行此文件时才进入main；作为模块导入不会自动准备数据。
    main()  # 运行CLI主函数，完成本次数据准备命令。
