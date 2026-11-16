# Git 远程备份管理

远程仓库：https://github.com/MrLi258/CIRM-FND

主分支：`main`；远程名称：`origin`。

## 备份范围

Git 跟踪代码、模型配置、脚本、测试、依赖清单、论文文件、项目文档和 `reports/` 中的实验报告与代码快照。

自 2026-11-17 起，Codex 与网页版 ChatGPT 的研究交接只通过本仓库，入口为 [研究档案](docs/research_handoff/README.md)。旧会话与 Page 的回执保留为历史，不再通过旧渠道发送、拉取评审或更新 Page。此规则不建立后台自动同步；每次需要同步时提交、推送并核验远程提交。

已完成的微调全文作业可用 `scripts/export_finetune_records.py --snapshot <新日期或名称>` 从本地 `outputs/` 导出轻量元数据到 `reports/`。它保留实际运行配置和指标，附逐文件哈希，不复制 checkpoint 或原始新闻；已发布的日期快照保持原样。首次归档见 [2026-11-17 记录](reports/finetune_fulltext_20261113/completed_records_20261117/README.md)。

沿用项目原有 `.gitignore`，以下内容仅保留在本地，不属于本仓库的远程备份：

- `.venv/`：Python 虚拟环境。
- `data/`：原始及处理后的数据、划分文件。
- `pretrained/`：预训练模型权重。
- `cache/`：下载文件及特征缓存。
- `third_party/`：第三方源码及下载包。
- 各模型的 `outputs/`：训练 checkpoint 和运行产物。
- Python 缓存，以及 `.env` 等本机凭据文件（允许提交 `.env.example`、`.env.template`）。
- 临时测试工作区、运行锁和仅反映本机进程的状态文件；实验进度、日志与正式结果仍可按快照保存。

**这是一份代码、配置与报告备份，不是完整训练资产备份。** 报告引用的本地数据或 checkpoint 不会随报告一起上传；需要续训时，应另行保存对应资产。克隆仓库后仍需恢复这些资产并安装环境。

## 日常备份

在 PowerShell 中进入项目目录，检查变更后提交并推送：

```powershell
Set-Location 'D:\course_files\mentor_group\graduate_paper\experiments'
git status --short
git diff
git add -A
git diff --cached --stat
git diff --cached
git commit -m "backup: describe experiment changes"
git push origin main
```

提交说明请替换为本次实际修改。`git add -A` 会记录新增、修改和删除；提交前检查暂存差异。没有变化时无需创建新提交。备份需手动执行，当前未配置定时上传。

验证本地提交与远程分支：

```powershell
git status -sb
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

后两条命令的提交哈希一致，且状态中没有未提交修改时，说明当前 Git 跟踪内容已同步。

## 多台电脑同步

开始修改前，先保证工作区干净，再执行：

```powershell
git pull --ff-only origin main
```

若推送被拒绝，先执行 `git fetch origin`，用 `git log --oneline --graph --all -20` 检查双方提交，再处理分歧；不要用强制推送覆盖远程备份。

## 在新目录恢复

在希望放置项目的父目录中执行（目标目录需不存在或为空）：

```powershell
git clone https://github.com/MrLi258/CIRM-FND.git experiments-restored
Set-Location experiments-restored
git status -sb
```

私有仓库需要使用有访问权限的 GitHub 账号认证；不要将访问令牌写入远程 URL 或项目文件。恢复环境和资产时参考根目录 `README.md`、`STATUS.md` 与 `reports/IMPLEMENTATION_REPORT.md`。

## 查看历史与保存里程碑

```powershell
git log --oneline --decorate -20
git show --stat HEAD
```

在重要实验完成并提交后，可以创建独立标签（替换为实际名称）：

```powershell
git tag -a experiment-milestone-01 -m "Completed experiment milestone 01"
git push origin experiment-milestone-01
```

## 本地配置说明

当前仓库使用本机已有 Git 提交身份。为保持实验文件字节内容，本仓库设置 `core.autocrlf=false`，不更改全局配置。新电脑克隆时如需相同设置，可使用 `git -c core.autocrlf=false clone <仓库地址> <新目录>`，进入仓库后再执行 `git config core.autocrlf false`。
