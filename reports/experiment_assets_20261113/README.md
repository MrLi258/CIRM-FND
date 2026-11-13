# 实验数据与编码器版本

- `data/processed/*/data_audit.json`：数据版本、样本数、去重及标签审计。
- `data/splits/**/manifest.json` 与 `source_domain_mapping.json`：划分协议、目标域、源域、划分种子和样本列表哈希。划分文件本体的 SHA-256 见各批次 `campaign.json`。
- `pretrained/encoders.lock.json`：中英文编码器来源、固定版本及权重和分词器文件的 SHA-256。
- `configs/hardware/`：当时的硬件配置。

这里仅保存元数据，不含新闻样本、划分 ID 文件、预训练权重或特征缓存。路径层级与训练目录相同，便于核对清单。
