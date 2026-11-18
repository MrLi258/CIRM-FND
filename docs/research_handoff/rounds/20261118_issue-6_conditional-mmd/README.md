# Issue #6 接续：类别条件MMD替换GRL

状态：task_revision 1。7 项新训练和 1 项旧 R1 复用已经锁定。实际启动状态见 [启动回执](response.md)。以下保留网页端定稿时的交接范围。

- [Issue #6](https://github.com/MrLi258/CIRM-FND/issues/6) 保存任务修订和实际回执。
- [完整任务契约](../../../../reports/issue-6/task_contract.md) 是本轮数学/梯度/配方/预算/诊断/验收的固定正文；完整提交SHA由Issue交付回执给出。
- 任务分支：codex/issue-6-conditional-mmd；主要研究PR链接见Issue。本地采用独立worktree继续该分支，不在旧训练目录切换或改源码。
- 固定来源：SESSION_PROMPTS.md@c88f7bf306ea63ae93adf4cf850f369a8cf957d9第2–3节；用户本次直接授权使有限范围生效。未来模板数字不扩大本轮。
- 两折R0/R1/R2/R3，最多8新训练，B32匹配复用旧D/R1；吞吐预检实测后锁定每折公共配方。总GPU48小时，CPU8小时，具体480probe槽；不扩折/seed/基线/搜索。
- 首次本地实现、检查、预检、离线准备，启动真实独立终端队列并验收至少一步后立即交还；用户观察终端结束再唤起做后处理。未验证启动时如实交接一键启动器。
- 后续原范围内报告使用本目录response.md和delivery.md，并更新Issue/同一PR；不自动合并，不晋升默认。
- 旧Issue #3/PR #4已收尾，仅按原固定证据引用；当前网页没有核验本机进程、GPU和旧权重，不改变生成快照的旧时间。
