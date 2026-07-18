# SpaComNet 项目记忆索引

- [DeepLinc 集成](deeplinc-integration.md) — 12方法完整benchmark, DeepLinc排名第5 (Mean=0.823)
- [Benchmark 完整结果](benchmark-results-2026-07-15.md) — 12方法×5样本最终排名表
- [真正的 CCI 预测任务](real-cci-tasks.md) — 四个新benchmark任务设计 (跨区域/跨细胞类型/少样本/方向预测)
- [核心洞察: 图补全≠CCI](key-insight-graph-completion.md) — 当前benchmark本质是graph completion
- [少样本完整结果](few-shot-results-2026-07-15.md) — 135/135 runs, XGBoost少样本最强, SpaComNet方差最低
- [跨细胞类型结果](cross-cell-type-results-2026-07-16.md) — 所有方法Delta≈0, 任务缺乏区分度
- [跨区域任务设计](cross-region-task-design-2026-07-16.md) — Bug修复完成 (adj_label解耦 + dense加速), 待重跑
- [跨区域完整结果](cross-region-results-2026-07-17.md) — 15/15完成, SpatialGCN 0.787最强, SpaComNet退化严重
- [有向CCI重构](directed-cci-redesign-2026-07-17.md) — L-R配对ground truth, send/recv双嵌入解码器, 4/5样本验证完成
- [管线修复状态](pipeline-status-2026-07-18.md) — 4步管线全部修复验证通过，可在新数据上跑通
- [Bug修复清单](bug-fixes-2026-07-18.md) — 8个Bug修复详情 (args/扁平化/CSV表头/路径等)
- [Benchmark完整分析](benchmark-analysis-2026-07-18.md) — 12方法×5样本分析报告，含跨区域/少样本/有向/消融
