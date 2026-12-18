# Git 远程备份与任务交付

远程仓库：https://github.com/MrLi258/CIRM-FND 。默认分支为 `main`，远程名称为 `origin`。

自 2026-11-17 起，日常研究变更默认通过**任务分支 → PR → 按已有授权合并**交付；完整约定见 [协作规范 v0.4](docs/research_handoff/COLLABORATION.md)。一次 Issue 可以完成实现、验证、已授权训练、分析和归档，不按阶段重复建单。此前按旧规则完成的合法备份继续保留，不追溯否定。

后续训练默认遵循 [实验执行约定](docs/research_handoff/EXECUTION_POLICY.md)：启动前固定代码与有限计划；独立本地队列不依赖 GitHub 在线推进；启动验收后交还用户，联网并再次唤起时回传实际证据。回执暂未推送就记待同步，不把等待网络放进训练关键路径。

## 备份范围与渠道

Git 跟踪代码、模型配置、脚本、测试、依赖清单、论文文件、项目文档和 `reports/` 中的实验报告与代码快照。后续 Antigravity Gemini（山海 / SCI-Skills）与 Codex 只通过本仓库交接工程书、代码、证据与评审；旧原生会话、研究 Page 和回执保留为历史。当前没有后台自动上传或轮询服务。

已完成的微调全文作业可在拥有实际运行资产的本地环境中，用 `scripts/export_finetune_records.py --snapshot <新日期或名称>` 导出轻量元数据。它保留实际配置、指标和逐文件哈希，不复制 checkpoint 或原始新闻；已发布的日期快照保持原样。见 [2026-11-17 运行归档](reports/finetune_fulltext_20261113/completed_records_20261117/README.md)。

沿用项目 `.gitignore`；下列资产不属于本仓库的远程备份：

- `.venv/`、本机依赖环境；
- `data/`、`pretrained/`、`cache/`、`third_party/`；
- 各模型 `outputs/` 内的 checkpoint 和大型运行产物；
- 凭据、`.env`、运行锁和临时工作区；允许提交不含秘密的 `.env.example` 或 `.env.template`；
- 仅反映本机进程的瞬时状态；实验进度和正式结果可另存为带时间的证据快照。

**代码、配置和报告归档不等于完整训练资产备份。** 数据、编码器权重、best/last checkpoint、优化器状态等另行记录位置、哈希和保留状态。未核验的资产写“未核验”，不能因存在报告就写“可以复现或续训”。

## 安全建立任务工作区

不要在正在训练的目录里切换分支、拉取、重置、重写源码或更换依赖。新任务使用独立 worktree 或新克隆目录；既有运行继续引用原路径与封存源码。下列为**示例**，先替换实际 Issue 编号、分支名和新目录，确认目录未使用：

```powershell
$repoRoot = 'D:\course_files\mentor_group\graduate_paper\experiments'
$taskBranch = 'task/issue-N-topic'
$taskRoot = 'D:\course_files\mentor_group\graduate_paper\experiments-worktrees\issue-N'
git -C $repoRoot fetch origin
git -C $repoRoot worktree add -b $taskBranch $taskRoot origin/main
Set-Location $taskRoot
git status -sb
git rev-parse HEAD
```

该示例不会切换原训练目录的分支。不要让新工作区写入原作业的输出目录；新工作区也不会自动拥有数据、虚拟环境或 checkpoint。只有任务确实授权运行时，再按锁定身份配置所需资产，不因拉取仓库就启动训练。

## 提交、推送与 PR

在独立任务工作区核对改动，**逐项暂存本次交付文件**。以下路径仅为示例，按实际任务替换：

```powershell
git status --short
git diff
git add -- docs/research_handoff/COLLABORATION.md docs/research_handoff/DECISIONS.md
git diff --cached --stat
git diff --cached
git commit -m "docs: describe the approved collaboration change"
git push -u origin HEAD
git rev-parse HEAD
git ls-remote origin "refs/heads/$taskBranch"
```

不机械使用 `git add -A`，不把其他任务的修改、删除或敏感资产一起暂存。没有变更就不创建空提交。远端任务分支 SHA 与本次提交一致后，创建到 `main` 的 PR，关联 Issue，写明原因、改动、验证、实际执行版本和限制。

合并沿用任务已有授权；新增未授权的模型晋升、实验或范围变更才需要补充决定。归档失败或负结果可以合并，不意味着晋升默认模型。若任务明确允许合并且验收通过，完成合并并回读远端；不要把“PR 已创建”写成“已进入 main”。若有保护规则或实际权限阻塞，保留可审查 PR 并报告具体原因，不绕过保护。

合并后记录 **PR、最终合并 SHA 和文件路径**，读取该 SHA 下的文件确认内容。squash/rebase 等合并方式可能改变提交身份；训练使用的执行 SHA 必须单独保留，不能用合并 SHA 替换。未提交修改是否存在和远端分支是否同步也应分别报告。

## 多台电脑与分歧处理

新会话先获取远端记录，再在新的安全工作区继续。没有活动训练且工作区干净时才可更新该工作区；不要把 `git pull` 自动施加到正在运行的实验目录。

推送被拒绝时先获取并检查远端提交，确认是否有人更新了同一分支；在安全工作区解决分歧。禁止 force push 覆盖 main、已有研究历史或固定归档标签。若确需修订已发布证据，新增更正记录，保留原记录及原因。

## 恢复与架构历史

在新的空目录中克隆，例如：

```powershell
git clone https://github.com/MrLi258/CIRM-FND.git experiments-restored
Set-Location experiments-restored
git status -sb
```

私有仓库使用有权限的账号认证，不把访问令牌写进 URL 或文件。按 [研究入口](docs/research_handoff/README.md) 与 [架构历史](CIRM-FND/variants/README.md) 找到指定版本和完整执行引用；恢复训练另需匹配数据、配置、环境及 checkpoint，不能仅复制旧 `model.py`。

归档标签采用协作规范的命名约定，必须明确指向经过核验的执行提交；只有标签实际创建、推送并回读后才登记“已归档”。Git 标签在技术上可以被改写，因此项目约定固定后不得移动或删除，必要时使用仓库保护能力。标签也不包含被 Git 忽略的权重资产。

## 本地 Git 配置

沿用已有提交身份。本仓库为保留字节内容使用 `core.autocrlf=false`；不更改全局配置。新电脑如需一致行为，可在克隆时使用 `git -c core.autocrlf=false clone <仓库地址> <新目录>`，并在该仓库执行 `git config core.autocrlf false`。
