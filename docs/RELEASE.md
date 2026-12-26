# 将交付快照上传至个人私有仓库

## 1. 先分清两个目录

外层 `SAFP-Research-v0.4.0rc1/` 含 Git 快照 `SAFP-Research.bundle`、发布助手、手册和源码。
内层 `SAFP-Research/` 是可直接安装的源代码。没有 GitHub 权限也可以在内层运行所有本地任务。
发布助手只推送校验过的一个提交，忽略源码目录后续的修改。它不会上传外层的 PDF、ZIP、bundle 或用户的工作目录。

## 2. 推荐方式

在装好 Git、Python 3 和 GitHub CLI 的电脑上打开**外层目录**。无需激活训练环境，也无需在集群上登录 GitHub。
先检查提交，再核对登录的是你要使用的个人账号。网页登录只在 GitHub 中完成。

```bash
python publish_private.py
gh auth login --hostname github.com --web --git-protocol https
gh api user --jq .login
python publish_private.py --push
```

已有可用登录时可以省略登录行。脚本创建 `当前账号/SAFP-Research`，检查所有者和私有状态，再推送 `main` 并比对远端提交。成功会打印仓库网址和提交号。如同名仓库已存在，创建会失败并停止。没有强制推送或覆盖已有仓库的逻辑。
上传后从仓库的 Actions 页面查看 `core` 工作流。私有仓库的 Actions 是否可用取决于账号设置。通过后再从远端克隆工作副本。

```bash
OWNER=$(gh api user --jq .login)
gh repo view "$OWNER/SAFP-Research" --json url,visibility,defaultBranchRef
gh repo clone "$OWNER/SAFP-Research" SAFP-Research-work
cd SAFP-Research-work
git rev-parse HEAD
```

## 3. 如果已经建库但推送中断

仅在自己刚建好的仓库仍为空、可见性为 `PRIVATE` 且所有者正确时继续。回到外层目录，执行以下核对。

```bash
OWNER=$(gh api user --jq .login)
gh repo view "$OWNER/SAFP-Research" --json nameWithOwner,visibility,isEmpty
git clone --origin snapshot -b main ./SAFP-Research.bundle SAFP-Research-recovery
cd SAFP-Research-recovery
python tools/check_release.py
git show --stat --oneline HEAD
```

核对后可用自己的 GitHub SSH 密钥完成推送。如果非空或有其他提交，应先核实远端工作历史。

```bash
git remote add origin "git@github.com:$OWNER/SAFP-Research.git"
git ls-remote origin
# 只有上一步成功且没有输出时才执行下一行
git push -u origin main
git ls-remote origin refs/heads/main
git rev-parse HEAD
```

## 4. 后续改动

在远端克隆的源码目录中使用 `git status --short`，按文件 `git add 路径`，执行 `python tools/check_release.py` 及 `git diff --cached`。检查通过后再提交。建议从新分支发起合并请求。预计可发布的材料包括源码、依赖文件、测试、人工示例和文档。原始 CSV、真实预测、权重、服务器清单、日志和访问令牌保留在私有归档中。首发没有替作者选定开源许可证。对外公开前需落实作者、数据与模型授权及引用信息。
