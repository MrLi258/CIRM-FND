"""MERMAID 的损失依赖训练阶段，不应降为普通联合 BCE。

真实目标定义在本目录 trainer.py 的 MERMAIDTrainer.step；
common.multistage 根据阶段调用它。此模块只提供明确的查阅入口。
"""
