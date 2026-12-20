# 山海（Antigravity Gemini / SCI-Skills）—Codex 双模型接续提示词

**记录日期：2026-12-19（Asia/Shanghai）；适用协作规范 v0.4 与执行约定 v1.1。**

本文件是可复制的用户指令模板；阅读、保存或由代理引用不产生训练授权。2026-11-18 针对 Issue #6 MMD 轮次的专项预算包原稿保留在 Git 历史及 reports/issue-6/task_contract.md，不再作为未来任务的默认数字模板。实际授权、运行矩阵和预算以用户指令及绑定的《工程书》为准。

## 1. 发给 Antigravity Gemini（山海 / SCI-Skills）：只读审计并出方案写《工程书》

~~~text
请为 MrLi258/CIRM-FND 的指定问题进行只读研究与工程审计。先读 AGENTS.md、docs/research_handoff/COLLABORATION.md、CURRENT_STATE.md、DECISIONS.md、OPEN_QUESTIONS.md，再核查目标工作树真实源码、历史 run_manifest.json 与适用证据；对现有实验代码、配置、工作树和训练队列保持只读。

按 COLLABORATION.md §2.6 形成包含全部 8 项硬契约的可执行《工程书》：科学假设与谱系/基准、文件和函数白名单、公式/形状/精度/梯度路径、匹配对照与运行矩阵、前置门禁、有限资源与独立终端、支持/反驳/停损及归档/晋升边界、给 Codex 的一键执行指令。注明用户授权来源、工程书版本和未决事项；建议不自动扩大计算权限。不要修改仓库代码或启动训练。
~~~

## 2. 发给 Codex：按已批准《工程书》实现并启动

~~~text
请接手 MrLi258/CIRM-FND 的 Issue #N，读取当前 task_revision、最新评论及指定 engineering_spec_ref，并核对用户批准的有限运行矩阵与预算。先核验远端 base_commit 和独立 worktree，保护其他任务的源码、队列、依赖与 checkpoint。

严格按工程书文件/函数白名单实现，逐项跑通前置门禁测试；在已授权上限内完成吞吐预检、锁定同折匹配配方和离线资产核验（包括 local_files_only）。在禁用 Windows QuickEdit 的独立可见终端启动 launch_and_handoff 有限训练队列，验证真实源数据至少 1 个 optimizer step、loss 有限、实际驱动身份与启动独立性范围。随后发送 RESULT_TEMPLATE.md 的 [Codex 启动回执] 并结束本轮；源验证、早停、保存及预算停止由本地程序自动执行。无法验证启动时如实交付已准备的启动器与状态，不虚报训练开始。
~~~

## 3. 独立训练终端结束后再次发给 Codex：核验、评测与归档

~~~text
继续 Issue #N。先读原启动回执、已批准工程书、锁定计划和实际 run manifest，核验真实 PID/创建时间、锁、预算与产物，避免重复队列。若仍在训练，报告带时间的观察状态后交还；若已结束，按原授权矩阵处理失败/有限恢复，使用源选 best 权重完成预声明诊断与锁定目标域一次评价，不用目标结果调参。

保留全部 variant、run、失败与负结果，按适用范围更新 CIRM-FND/variants/registry.yaml 与证据，推送 PR 并远端读回，再发 [Codex 执行回传]。归档和默认晋升分别判断；没有相应授权时不自动合并 PR 或更改 champion.yaml。任何新增折、seed、模型、计算或预算须先记录具体增量决定。
~~~

## 4. 发给 Antigravity Gemini（山海 / SCI-Skills）：工程评审或 M6–M7 写作

~~~text
请按所处阶段只读审阅 MrLi258/CIRM-FND。若进行 PR 评审，核对已批准工程书、实际 git diff、run_manifest.json、结果文件和远端核验的完整 commit SHA；按 RESULT_TEMPLATE.md 输出 [山海 / Gemini 研究与工程评审]，分别判断工程书一致性、实验证据、归档验收、默认晋升资格和下一轮建议，未读取内容明确标出，不以评审扩大授权。

若进入 M6–M7，基于已锁定的远端 SHA、真实 run_manifest.json 与结果 JSON 使用 SCI-Skills 的 scientific-figures、manuscript-writing、academic-polishing、aigc-authorial-rewriting、presubmission-review 等专家，形成图表契约、论文稿与投前审查。每个数值、表格和结论绑定原始运行身份与协议，不手填无来源数值、不跨协议混比。需要绘图脚本时交由 Codex 或独立 CPU 核验执行。
~~~
