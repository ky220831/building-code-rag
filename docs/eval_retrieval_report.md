# 检索策略离线对照评测报告

- 评测集：`eval/questions.json`（共 40 题）
- 向量后端：`chroma` | 元数据过滤：`开启`
- Embedding：`paraphrase-multilingual-MiniLM-L12-v2` | Reranker：`BAAI/bge-reranker-base`

## 指标对比

| 检索策略 | 评测题数 | Hit@1 | Hit@5 | MRR@5 | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector Only (chroma) | 40 | 45.0% | 75.0% | 0.557 | 85.6 |
| BM25 Only | 40 | 92.5% | 100.0% | 0.951 | 1.4 |
| Hybrid (Vector+BM25+RRF, 无重排) | 40 | 57.5% | 95.0% | 0.740 | 114.1 |
| Hybrid + Rerank (FUSED_TOP_K=10) | 40 | 95.0% | 100.0% | 0.971 | 11213.1 |
| Hybrid + Rerank (FUSED_TOP_K=20) | 40 | 95.0% | 97.5% | 0.958 | 24081.0 |
