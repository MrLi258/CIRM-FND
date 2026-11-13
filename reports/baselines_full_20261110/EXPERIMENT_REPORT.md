# 基线正式实验

状态：completed；新增完成 297/297，失败 0；复用中文 PlainMoE 27 项，CIRM 36 项用于比较。

9 个纯正文 DG 基线，冻结编码器；Weibo21 九折、En-3 三折，seed 2021/2022/2023。仅源验证选模，阈值 0.5，未按目标成绩调参。
最多 20 epoch、早停 patience=5；DEAR/MERMAID 保留独立多阶段训练协议。共享写入加锁，数值计算不变。
只有完成全部折与种子的行才可用作正式总体比较。± 为三个 seed 域平均值的样本标准差。

| 数据 | 模型 | 完成/应有 | Macro-F1 ± SD (%) | 完整 |
|---|---|---:|---:|---|
| en3 | bigru | 9/9 | 48.79 ± 0.52 | True |
| en3 | cirm_fnd | 9/9 | 54.11 ± 0.32 | True |
| en3 | dear | 9/9 | 51.16 ± 0.59 | True |
| en3 | eann_text | 9/9 | 53.31 ± 1.73 | True |
| en3 | erm | 9/9 | 53.56 ± 0.23 | True |
| en3 | groupdro | 9/9 | 50.56 ± 1.16 | True |
| en3 | mermaid | 9/9 | 44.25 ± 1.82 | True |
| en3 | plain_moe | 9/9 | 53.00 ± 1.01 | True |
| en3 | textcnn | 9/9 | 51.14 ± 0.34 | True |
| en3 | vrex | 9/9 | 53.72 ± 0.15 | True |
| weibo21 | bigru | 27/27 | 81.02 ± 0.65 | True |
| weibo21 | cirm_fnd | 27/27 | 82.32 ± 0.34 | True |
| weibo21 | dear | 27/27 | 78.14 ± 0.19 | True |
| weibo21 | eann_text | 27/27 | 80.74 ± 0.31 | True |
| weibo21 | erm | 27/27 | 76.45 ± 0.08 | True |
| weibo21 | groupdro | 27/27 | 75.87 ± 0.48 | True |
| weibo21 | mermaid | 27/27 | 72.22 ± 8.78 | True |
| weibo21 | plain_moe | 27/27 | 81.78 ± 0.29 | True |
| weibo21 | textcnn | 27/27 | 81.34 ± 0.19 | True |
| weibo21 | vrex | 27/27 | 76.77 ± 0.38 | True |

续跑：项目根目录 START_BASELINES_FULL.cmd。进度：progress.json；逐项证据：RUN_STATUS.csv、ALL_RUNS.csv、logs/、commands.jsonl。
关闭 Codex/断网不影响独立终端；关闭训练窗口、关机、睡眠会中断或暂停运算。重开启动器可恢复已保存进度。
STOP：创建本目录 PAUSE_AFTER_CURRENT 文件，当前两个作业完成后暂停；续跑前移除此标记。
资源策略：最多双任务；项目软上限 78 GiB，磁盘至少 25 GiB 空闲，启动预留 2 GiB；保留历史产物，新产物校验后无损归档。
本轮源码身份变化仅来自缓存/校准互斥锁；历史 CIRM 保持原身份。没有声称端到端微调或原论文成绩复现。

原 20 项以同精度缓存校验和完整源验证重放重新验收，使用既有检查点完成全目标集评估，未重训或改阈值。原失败记录、精度敏感性抽检及补评证据见 cache_acceptance_repair_20261112/。
