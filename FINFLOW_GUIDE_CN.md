# FinFlow 智能投研多智能体与混合 RAG

以“比较星云算力三年营收并复算 CAGR”为例，研究员需要找到各年实际收入，区分预算列与实际列，把万元和百万元统一，再将每个输入追溯到报表。FinFlow 把这些步骤拆成可调用、可核验的工具，供 DeerFlow 主智能体和子智能体使用。

## 架构与上游分工

| 层次 | DeerFlow 提供 | FinFlow 增加 |
|---|---|---|
| 编排 | Gateway、LangGraph、线程、子智能体和技能加载 | [投研技能](skills/public/financial-deep-research/SKILL.md)组织检索、计算、核验与成稿 |
| 知识 | 通用工具与 RAGFlow 等外部服务适配 | SQLite 本地索引、跨页表格、父子块、混合排序和证据补查 |
| 运行控制 | 扩展生命周期、工具中间件和 MCP 客户端 | 数值检查、重复调用熔断、按运行记录统计以及独立 stdio 服务 |
| 评测 | 独立运行的 benchmark 目录 | [合成财报基准](backend/scripts/benchmark/finflow_bench/)与逐题结果 |

```mermaid
flowchart LR
  U[研究员] --> G[DeerFlow Gateway]
  G --> A[主智能体与子智能体]
  S[financial-deep-research] --> A
  A --> M[Guardrails 中间件] --> P[Extension / FinFlowService]
  A --> C[MCP 客户端] --> D[FinFlowMCPServer stdio]
  P --> T[导入 / 检索 / 计算 / 核验]
  D --> T
  P --> L[FinFlowTelemetry]
  T --> I[(SQLite 索引与缓存)]
```

两条接入路径可独立使用。中间件依赖完整宿主环境，独立 MCP 服务只暴露四个工具。

```mermaid
flowchart TD
  F[Markdown 和文本型 PDF] --> R[解析页码、标题、单位与表头]
  R --> P[整表父块] --> K[每组六行的子块与引用 ID]
  K --> B[BM25]
  K --> V[本地 Dense]
  Q[问题] --> H{缓存命中}
  H -->|否| B
  H -->|否| V
  B --> X[RRF 融合与金融重排]
  V --> X
  X --> Y[父块去重与上下文展开]
  Y --> Z{CRAG 覆盖检查}
  Z -->|多目标或覆盖不足| W[按实体、期间、指标补查并合并]
  Z -->|充分| E[证据]
  W --> E
  W -->|仍不足| N[提示缺证并限制结论]
  H -->|是| E
  E --> A[统一单位并计算]
  A --> J[逐句检查数字和引用]
```

## 离线实测

Python 3.14.0、ReportLab 4.4.10、pypdf 6.10.2。星云算力、远航新能、凌霄智造均为合成案例。FY2023 至 FY2025 共 9 份 Markdown 摘要和 9 份双页现金流 PDF，每张表 26 行。三组共用 384 维本地编码器。基线采用 320 字符固定窗口，混合组增加父子块、BM25 和 RRF，完整组再启用重排、CRAG 和缓存。

| 指标 | baseline_naive_dense | hybrid_parent_child | finflow_full |
|---|---:|---:|---:|
| Recall@3 | 0.333333 | 0.842593 | 1.000000 |
| Recall@5 | 0.502315 | 0.962963 | 1.000000 |
| MRR | 0.382407 | 0.873611 | 1.000000 |
| NDCG@5 | 0.389714 | 0.882770 | 1.000000 |
| MultiHopCompleteness | 0.250000 | 0.750000 | 1.000000 |
| NumericalVerificationAccuracy | 0.000000 | 1.000000 | 1.000000 |
| TableHeaderRetentionRate | 0.409091 | 1.000000 | 1.000000 |
| AvgSearchLatencyMs | 6.380103 | 13.629350 | 31.057842 |
| AvgCacheHitLatencyMs | — | — | 1.823117 |

[报告与评分口径](docs/FINFLOW_BENCHMARK_REPORT.md) · [逐题结果、版本和 SHA-256](docs/FINFLOW_BENCHMARK_REPORT.json)

12 道多跳题中，三组分别有 3、9、12 题在前五个结果内集齐所需行。完整组首次检索平均约 31 毫秒，重复相同问题约 1.8 毫秒。此处测量精确缓存命中，未测改写问题的语义命中率。

**如何理解满分**　评分器可在返回的整表内定位引用子块。三组共用指定公式的计算与引用检查，缺表头或单位会导致计算题失败。完整组仍有 18/36 题触发 `AMBIGUOUS`，例如实体规则可能把“实际值折合”等查询词当成未知公司。实测反映固定模板下可取到的证据，不能推断真实研报问答准确率。下一步可用扫描件、不同列布局和缺失期间测试拒答与误报。

## 本地复现与接入

在仓库根目录运行 PowerShell。已有依赖可跳过安装。基准运行期间无需联网、模型密钥或 Gateway。

```powershell
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python314\python.exe'
$ext = 'extensions/deerflow-extension-finflow'
$env:PYTHONPATH = "$ext;backend/packages/extension-api"
& $py -m pip install reportlab==4.4.10 pypdf==6.10.2 PyYAML jsonschema httpx anyio
& $py backend/scripts/benchmark/finflow_bench/run_benchmark.py
& $py -m unittest discover -s "$ext/tests"
& $py -m unittest backend/scripts/benchmark/finflow_bench/test_finflow_bench.py
```

每次运行重建临时语料和内存数据库，覆盖 docs 下两份报告。测试重复运行比较语料哈希与逐题得分，耗时允许波动。

**独立 MCP**　在客户端所用解释器安装扩展，以下命令可单独启动服务等待标准输入。

```powershell
& $py -m pip install -e $ext
& $py -m deerflow_extension_finflow.mcp_server --db-path finflow.sqlite
```

让 DeerFlow 启动服务时，将[配置示例](extensions_config.finflow.example.json)中的 `mcpServers.finflow-mcp` 合并到本地 `extensions_config.json`，将 command 改为解释器绝对路径，数据库也建议使用绝对路径。重启 Gateway 后按[协议示例](extensions/deerflow-extension-finflow/README.md)依次调用 `finflow_ingest_report`、`finflow_hybrid_search`、`finflow_calc_metrics`、`finflow_verify_citations`。核验时使用检索返回的引用 ID，并保持同一会话。

**进程内扩展**　在 Gateway 环境安装包，按[接入说明](docs/guide/finflow.md)将插件写入 config.yaml 的 plugins，限制 report_root 为获准读取的目录。完整环境按上游流程运行 `make config`、`make install`，配置模型与插件后运行 `make dev`，访问 http://localhost:2026 。SQLite 明文保存报表和缓存，应隔离不同使用者的数据。

## 校招简历 STAR 示例

- **S 场景**　跨年度投研需要从长表中区分实际值、预算值和单位，固定窗口容易丢失表头。
- **T 任务**　为 DeerFlow 提供可复算、可追溯的投研工具，并量化检索策略对证据完整性的影响。
- **A 行动**　实现跨页父子分块、BM25 与向量融合、按公司和年度补查，接入 Decimal 计算与逐句引用检查；构建 36 题离线消融基准。
- **R 结果**　在 18 份合成报告上，Recall@5 从 0.502315 提升到 1.000000，表头保留率从 0.409091 提升到 1.000000，多跳完整率从 25% 提升到 100%。首次查询耗时增加，重复查询平均 1.823117 毫秒。

## 六个面试追问

以下源码路径相对 [deerflow_extension_finflow](extensions/deerflow-extension-finflow/deerflow_extension_finflow/)。

1. **跨页表格如何保持列语义？** `parsing.py` 的 `FinancialDocumentParser` 用 pypdf 的 layout 模式保留页序。`ParentChildChunker` 跳过续页重复表头，给每组行补上标题、单位、列名与分隔行。父块保留整表，子块记录页码。扫描件仍需要 OCR。
2. **为什么用 RRF？** `retrieval.py` 的 `HybridRetriever` 用 `reciprocal_rank_fusion` 累加两路的权重除以 60 加名次所得的分数，避免直接相加不同量纲的 BM25 分数和向量相似度。`FinancialCrossReranker` 再检查实体、期间、指标与表格信号，同一父块只留一个结果。
3. **三年比较怎样避免只返回最新一年？** `crag.py` 的 `CRAGController.search` 构造公司、期间和指标组合，按目标过滤补查，合并后优先保留覆盖各目标的父块。目标多于 top_k 时仍可能缺证，调用方要读 abstention_notice。
4. **如何避免跨年缓存污染？** `cache.py` 的 `SemanticQueryCache.resolve` 先按语料版本、范围、期间和实体等分区，再做精确或余弦匹配。`retrieval.py` 的 `SQLiteHybridIndex.ingest` 更新版本并清理旧缓存。可用同公司不同年份做反例。
5. **引用存在就能证明计算正确吗？** `calculator.py` 的 `FinancialCalculator` 先换算单位，按公式计算并记录输入。`CitationVerifier` 逐句检查数字是否落在引文或计算结果的舍入容差内。同一数字可能也出现在预算列，因此基准额外核对实际列、指标、公司和年份。
6. **如何处理智能体反复调用工具？** `guardrails.py` 的 `LoopCircuitBreaker` 在同一线程与运行内默认第二次警告、第三次熔断。`middleware.py` 的 `FinFlowGuardrailMiddleware` 可短路工具调用，`NumericalGuardrail` 标记绕过计算的数字声明。`telemetry.py` 的 `FinFlowTelemetry` 汇总运行统计，便于回查重写和熔断次数。
