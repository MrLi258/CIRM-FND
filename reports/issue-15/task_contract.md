## 方向 1 第一步 · 方案 1（M3–M5，task_revision 1）

Codex 代理转录，2026-12-21 Asia/Shanghai。用户在本地会话先选“方向1…先做第一步吧”，随后确认“方案1，然后英文数据集倾向用finefake”。范围取自山海 Gemini 工程书 issue11_step1_ablation_engineering_spec.md（SHA256 a3a05a3d26d3828c183690ffa5c9d356e0e2ef80c3f3ce1d556be73ff0d327fe，草稿编号作废）与委派指令。以下是执行契约，attempt_id 为 issue-15。基线 origin/main 00790d479a57c30cb7bc9d3e390e6ea0979e349b，父版本 cirm_v2_b32_anchored_r16_v1。

- 目的为检验域无关判别专家、双视图、掩码和分类面约束的增量。仅新增 issue15/{model,runner,plan,preflight,console,eval_stage_a,finefake_intake}.py 及包入口、对应启动脚本、测试、报告和交接记录。复用 issue10 数据、模型、调度、校准、预算工具。原资产仅 data/pretrained 只读和原 venv 解释器，历史工作树和 champion 不动。
- 每折按 disasters finance entertainment education health military politics science society 顺序运行 A0–A3。Weibo21 weibo21_lodo_v1，seed=split_seed=2021。逐折对齐 reports/issue-10/stage2b 下 G1 的 9 个 manifest 和源划分，只读复用不补跑。B32，冻结底座与 embedding，4..11 层 attention r16，独立全文分窗，BF16，fused AdamW，adapter_lr 0.00025，warmup .08，cosine 18，floor .05，最多 24 epoch，patience 6，min_delta .0005。其他共享值逐项取 G1。
- A0 plain_lora_r32 单路 FFN r32 alpha64，无路由、均衡、专家正交或 TR。A1 moe_only_r16 为原 4 专家 Top2×16 + bal .01 / orth .01 / TR .005。均只算主视图 sample_mean BCE，保留共同平滑 .01 和 logit L2 5e-5。匹配 FFN 激活秩，统计路由与总参数差异。A2 rdrop_no_cf 保留 G1 双视图和 ortho_w .3，掩码率及上限均零。A3 no_ortho_w 保留源训练 cjk_bigram top150、p=.5 上限 .25，去掉 ortho_w。双视图 32/8 logits FP32，BCE .8/.2，预测 KL .15 T=1.5、路由 JS .05，双向梯度，沿用 G1 正则预热。完整 ID 见 run_plan.json。
- pytest 门禁覆盖结构、激活参数、梯度、冻结、A2 零掩码、评测锁和 FineFake 合成表。仅 disasters 源训练各 2 步预检，单 GPU 串行，固定 token budget 4096、长批检查点阈值 6000，记录显存与吞吐后丢弃预检权重。源验证 domain_macro_f1 / -BCE / 较早 epoch，单轮与 top3/top5 soup 比较，best 重载核验。保留本地 best/last，临时 top5，新增 15 GiB 上限，保留 25 GiB 空闲。非有限、漂移、OOM、预算不足即停，自动重试 0。
- launch_and_handoff，训练含预检 ≤75600 GPU 秒，后处理 ≤3600 GPU 秒，合计 ≤79200 秒。离线可见 Explorer/conhost，禁 QuickEdit，5 分钟内验证第 10 步、进程链和日志后交还。训练终端只执行训练、源验证与保存，不持续轮询。
- 用户再次唤起且 36 项 TRAINING_COMPLETE 后，先锁全部源选权重与 T_src，再排他认领 target_once.lock，固定阈值 .5。域等权 Macro-F1 为主，Accuracy 辅助，折内样本配对 bootstrap 20000 和 512 种折级符号翻转。A1−A0（专家包）、A3−A1（双视图包）、G1−A2（CF）、G1−A3（ortho_w）、G1−A0（全栈）。正负差值分别支持或反对增益，区间跨零保留不确定性。已观察目标，单种子探索，不能推断跨种子稳定或专家语义。保留失败、负结果、版本和来源，后续 PR 归档，不合并不晋升。
- FineFake 只准备经过信任确认的本地 pkl 的 text/topic/label 审计、去重和六折清单。缺件返回 waiting_for_external_asset，不下载、不训练、不阻塞中文。

执行补充：预检至多 600 秒纳入 75600 秒，单次八步不搜索。FineFake 仅在明确确认可信文件哈希后反序列化，按规范化文本哈希去重并拒绝冲突。配对重采样按折内标签和两个固定预测的联合频数多项抽样，等价于有放回抽样本，种子 2021，双侧未校正。
