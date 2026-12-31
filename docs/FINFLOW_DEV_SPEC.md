# FinFlow Secondary Development Specification (on DeerFlow 2.0)

## 1. Project Positioning & Goal

**FinFlow** is a production-grade vertical secondary development ("二编") built on top of `bytedance/deer-flow` (v2.x SuperAgent Harness), targeting **Institutional Financial Report Deep Research & Multi-Agent Quantitative Verification**.

It fills three critical enterprise gaps in stock DeerFlow:
1. **Complex Financial Document & Cross-Page Table Hybrid RAG**: Stock DeerFlow delegates private knowledge search to an external RAGFlow server and lacks built-in table-header-preserving parent-child chunking, hybrid sparse+dense retrieval (`BM25 + Dense Vector + RRF + Reranker`), and Corrective RAG (`CRAG`) query decomposition.
2. **Numerical Hallucination Governance & Loop Circuit-Breaking**: Financial research requires deterministic formula execution (YoY/QoQ growth, CAGR, margins, DuPont ROE, FCF, unit normalization across `万`/`百万`/`亿`), citation grounding checks against retrieved evidence chunks, and semantic query caching.
3. **Reproducible Quantitative Evaluation Suite**: An offline benchmark comparing `Baseline-NaiveChunk-Dense` vs `Hybrid-ParentChild` vs `FinFlow-Full` across realistic multi-year Chinese/English financial reports (including generated `.pdf` statements parsed via `pypdf`) on `Recall@3`, `Recall@5`, `MRR`, `NDCG@5`, `TableHeaderRetentionRate`, `NumericalAccuracy`, and `SemanticCacheLatencyMs`.

---

## 2. Environment & Verification Constraints

- **Local Python Interpreter for Offline Verification**:
  `C:\Users\Administrator\AppData\Local\Programs\Python\Python314\python.exe`
  - Installed packages available offline: Python 3.14 stdlib (`sqlite3`, `unittest`, `asyncio`, `math`, `re`, `json`, `hashlib`, `dataclasses`, ` pathlib`, etc.), `pypdf`, `reportlab`, `httpx`, `PyYAML`, `jsonschema`, `anyio`.
  - Note: `pytest`, `fastapi`, `langchain`, and `langgraph` are declared in `pyproject.toml` for full DeerFlow `uv` runtime environments, **not** installed in the bare Python 3.14 global interpreter.
  - Therefore:
    1. All core modules (`parsing`, `retrieval`, `calculator`, `crag`, `cache`, `guardrails`, `mcp_server`, `telemetry`) MUST be implemented in clean hexagonal architecture using Python 3.12+ stdlib + optional `pypdf`/`httpx`, with clean lazy/conditional adapters for `fastapi`, `langchain`, and `langgraph` when loaded inside the DeerFlow Gateway.
    2. `backend/packages/extension-api` (`deerflow_extension_api`) has zero external dependencies (`dependencies = []`) and CAN be imported directly in offline tests by ensuring `backend/packages/extension-api` is on `sys.path`.
    3. Every test file MUST be written using `unittest.TestCase` (which is natively compatible with BOTH `python -m unittest discover` offline AND `pytest` in CI!).
    4. Keep `examples/` untouched so upstream bundled-example snapshot tests remain clean. Place our packaged extension in `extensions/deerflow-extension-finflow/`.
    5. Always read/write files explicitly with `encoding="utf-8"`.

---

## 3. Three-Phase Implementation Roadmap

### Phase 1: Financial Table-Aware Parent-Child Parser, Hybrid RAG Engine & MCP Server

Create the package `extensions/deerflow-extension-finflow/`:

```text
extensions/deerflow-extension-finflow/
├── pyproject.toml
├── README.md
├── deerflow_extension_finflow/
│   ├── __init__.py
│   ├── deerflow-extension.json
│   ├── domain.py              # Entities: DocumentMeta, ParentChunk, ChildChunk, SearchHit, SearchResponse, CitationCheckResult
│   ├── parsing.py             # Markdown & PDF (pypdf) parser, table header propagation, unit extraction, Parent-Child chunker
│   ├── retrieval.py           # FinancialTokenizer, OkapiBM25Index, DenseEmbedderPort (LocalCharWordTfidfEmbedder + OpenAIEmbedderAdapter), SQLiteHybridStore, RRF + FinancialReranker
│   ├── calculator.py          # Deterministic financial calculator & unit normalizer (亿/百万/万/thousand/million/billion) + citation numerical verifier
│   └── mcp_server.py          # Standard JSON-RPC 2.0 MCP stdio server + in-process dispatcher
└── tests/
    ├── __init__.py
    ├── test_parsing.py
    ├── test_retrieval.py
    └── test_calculator_and_mcp.py
```

#### Phase 1 Detailed Requirements:
1. **`parsing.py` (`FinancialDocumentParser` & `ParentChildChunker`)**:
   - Extract metadata (`company`, `ticker`, `fiscal_period`, `currency_unit`, `doc_id`) from document headers/content or caller args.
   - Support `.md` / `.txt` text and `.pdf` files (using `pypdf.PdfReader` with page number tracking).
   - **Table-Header-Preserving Chunking**:
     - Detect Markdown pipe tables and aligned whitespace financial tables (e.g., from PDF extraction).
     - When a large table spans many rows or across PDF page breaks, create a `ParentChunk` holding the entire table + surrounding context/title/unit note, and split row groups (e.g., 4–8 rows per child) into `ChildChunk`s where **every `ChildChunk` prepends the table title, unit declaration (e.g. `单位：百万元`), and Markdown column header + separator row**!
     - Also provide a `NaiveFixedWindowChunker` (simple fixed character window without header propagation) so Phase 3 benchmarks can run an honest apples-to-apples comparison against the parent-child chunker.
2. **`retrieval.py` (`SQLiteHybridIndex` & `HybridRetriever`)**:
   - Persist documents, parent chunks, child chunks, BM25 term stats, and dense vectors in SQLite (`:memory:` or file path).
   - **`FinancialTokenizer`**: Preserves stock tickers (`600519.SH`, `00700.HK`, `NVDA`), fiscal periods (`2023`, `2024`, `2025`, `FY2025`, `2025Q3`, `H1`), percentages/numbers, English words, and Chinese word/character bigrams + domain financial terms (`营业收入`, `归母净利润`, `毛利率`, `研发费用`, `经营活动现金流`, `资产负债率`, `应收账款`, `合同负债`, `ROE`, `自由现金流`).
   - **`OkapiBM25`**: Configurable `k1=1.5`, `b=0.75`.
   - **`DenseEmbedderPort`**:
     - Default offline implementation `LocalFinancialEmbedder`: Deterministic hashed + L2-normalized subword/term-ngram vector embedding (`dim=384`) weighted by IDF so semantic variations and synonyms (`营收` <-> `营业收入` <-> `revenue`, `净利` <-> `归母净利润` <-> `net income`, `研发投入` <-> `研发费用` <-> `R&D expense`) map to aligned semantic features!
     - Optional `OpenAICompatibleEmbedder` using `httpx` for live OpenAI / SiliconFlow / BGE-M3 endpoints.
   - **Hybrid Fusion & Reranking**:
     - Run BM25 top-N and Dense top-N, fuse with **Reciprocal Rank Fusion (`RRF`)**: `score = w_sparse / (rrf_k + rank_sparse) + w_dense / (rrf_k + rank_dense)`.
     - **Parent Context Expansion**: Deduplicate child hits sharing the same `parent_id` (keeping max child score + multi-hit bonus) and attach the parent chunk context + exact citation ID (`FIN-{doc_id}-C{index}`).
     - **`FinancialCrossReranker`**: Re-scores top candidates using query-document entity overlap (company/ticker match), fiscal period match, financial metric match, table-presence boost for numeric queries, and optional remote `BGE-Reranker` HTTP adapter.
3. **`calculator.py` (`FinancialCalculator` & `CitationVerifier`)**:
   - Deterministic operations (using `decimal.Decimal` or high-precision rounding with auditable formula trace):
     - `yoy_growth` (`(current - previous) / abs(previous)`), `cagr`, `margin` (`numerator / revenue`), `ratio`, `dupont_roe` (`net_margin * asset_turnover * equity_multiplier`), `free_cash_flow` (`operating_cash_flow - capex`), `variance`, `sum_series`.
     - **Unit Normalizer**: Safely converts mixed units (`亿元` / `百万元` / `万元` / `元` / `billion` / `million` / `thousand`) into a unified target unit before computing ratios or differences!
   - **`CitationVerifier`**: Checks an agent's draft markdown answer against a list of retrieved `SearchHit`s:
     - Extracts `[FIN-...]` citation tags, verifies cited chunk IDs exist.
     - Extracts numbers/percentages in sentences and verifies whether each numerical figure either appears in the cited source chunk (within rounding tolerance) or matches a recorded `FinancialCalculator` output; returns structured `CitationCheckResult` (`is_grounded`, `hallucinated_numbers`, `missing_citations`, `verified_claims`).
4. **`mcp_server.py`**:
   - Full JSON-RPC 2.0 MCP server over `stdin`/`stdout` (supporting both newline-delimited JSON-RPC and `Content-Length` framed stdio messages) exposing:
     - `finflow_ingest_report`
     - `finflow_hybrid_search`
     - `finflow_calc_metrics`
     - `finflow_verify_citations`
   - Runnable via `python -m deerflow_extension_finflow.mcp_server --db-path ...`.
5. **`deerflow-extension.json`**:
   - Must validate cleanly against `backend/packages/harness/deerflow/extensions/documentation.py::validate_documentation` (`schema_version: 1`, `id: "finflow.research"`, `category: "knowledge"`, `icon: "file-search"`, `locales` for `"en-US"` and `"zh-CN"`).

---

### Phase 2: CRAG Query Router, Semantic Cache, Numerical/Loop Guardrails, DeerFlow Plugin & Skill

Extend `extensions/deerflow-extension-finflow/` and integrate into DeerFlow configuration & skills:

1. **`deerflow_extension_finflow/crag.py` (`CRAGController`)**:
   - Evaluates initial retrieval hits on three signals: top rerank score, entity/company coverage, and multi-period coverage (e.g., when query asks to compare `2023`, `2024`, `2025` or two companies `A vs B`).
   - Classifies retrieval quality into `"CORRECT"`, `"AMBIGUOUS"`, or `"INCORRECT"`.
   - When `"AMBIGUOUS"` or multi-period/multi-entity coverage is incomplete, automatically decomposes the complex query into targeted sub-queries (e.g. per company + per fiscal year + target financial statement metrics), executes sub-retrievals, merges & re-ranks evidence!
   - When `"INCORRECT"` even after rewrite, attaches a structured `abstention_notice` instructing the agent to abstain from guessing missing numbers.
2. **`deerflow_extension_finflow/cache.py` (`SemanticQueryCache`)**:
   - Supports exact normalized query caching + dense embedding cosine-similarity matching (`similarity_threshold=0.92`), scoped by `corpus_version` (incremented automatically whenever `ingest` modifies the index so stale answers are never served!) and `scope_filter` (company/ticker/period).
   - note: Extract fiscal periods and tickers as hard filter keys in semantic cache matching! For example, `"星云科技2024年营收"` and `"星云科技2025年营收"` have high cosine similarity (`>0.92`) — the cache MUST require exact match on extracted tickers/companies and fiscal years (`2024 != 2025`) before allowing a semantic hit! (This is a classic senior-level interview highlight!).
   - Tracks `hits`, `misses`, `semantic_hits`, `evictions`, and latency metrics (`avg_hit_ms`, `avg_miss_ms`), with SQLite persistence + optional Redis adapter.
3. **`deerflow_extension_finflow/guardrails.py` (`LoopCircuitBreaker` & `NumericalGuardrail`)**:
   - `LoopCircuitBreaker`: Detects repeated identical or near-identical tool calls within the same `(thread_id, run_id)` window; after `warn_threshold` (default 2) appends a corrective hint, and at `trip_threshold` (default 3) short-circuits with a structured breaker message preventing infinite agent tool loops.
   - `NumericalGuardrail`: Inspects draft outputs or tool traces to flag unverified percentage/growth claims when `finflow_calc_metrics` was bypassed on multi-number calculations.
4. **`deerflow_extension_finflow/plugin.py` & `__init__.py` (DeerFlow `0.2.0` Extension Integration)**:
   - Uses `deerflow_extension_api` (`@extension(api="0.2.0", name="finflow")`).
   - Registers:
     - `PluginContribution(namespace="finflow", title="FinFlow Financial Hybrid RAG & Guardrails", enabled=True, tools=(...))` providing `ModelTool`s (`finflow_hybrid_search`, `finflow_calc_metrics`, `finflow_ingest_report`, `finflow_verify_citations`) with `response_format="content_and_artifact"`.
     - `TaskLifecycleContributor` & `SystemModelCallObserver` recording per-run and global `FinFlowTelemetry` (`tool_calls`, `cache_hits`, `crag_rewrites`, `loop_breaks`, `citation_checks`, `latency_ms`).
     - Conditional `MiddlewareContributor` (when `langchain` & `langgraph` are importable, contributes `FinFlowGuardrailMiddleware` at `Placement.TOOL_VISIBLE`, `AgentScope.BOTH`; gracefully skipped with zero import error in stdlib-only test environments).
     - Conditional FastAPI `APIRouter(prefix="/api/finflow", tags=["finflow"])` (when `fastapi` is importable, registers `GET /health`, `GET /stats`, `POST /ingest`, `POST /search`, `POST /calc`, `POST /verify`, `POST /cache/clear`).
5. **DeerFlow Skill & Config Templates**:
   - Create `skills/public/financial-deep-research/SKILL.md` (UTF-8 without BOM, valid YAML frontmatter `name: financial-deep-research`, `description: ...`) detailing the 4-stage institutional equity research workflow using FinFlow tools.
   - Create `extensions_config.finflow.example.json` showing the ready-to-use `finflow-mcp` stdio server configuration with keyword routing (`priority: 100`, keywords: `["财报", "年报", "营收", "毛利率", "净利润", "现金流", "同比", "ROE", "资产负债表", "financial", "revenue", "margin"]`).
6. **Phase 2 Unit & Integration Tests**:
   - `tests/test_crag_and_cache.py` (specifically testing period-safe semantic cache isolation so `2024` never hits `2025`, CRAG multi-year decomposition, and corpus-version invalidation).
   - `tests/test_guardrails_and_extension.py` (testing `install(TestRegistry(), ...)` via `deerflow_extension_api.testing.TestRegistry`, `validate_documentation` on `deerflow-extension.json`, loop circuit breaker, and skill frontmatter validity).

---

### Phase 3: Reproducible Multi-Company Financial Benchmark Suite & Resume-Ready Portfolio Docs

1. **Benchmark Package (`backend/scripts/benchmark/finflow_bench/`)**:
   - `corpus_generator.py`: Deterministically generates realistic multi-year (`FY2023`, `FY2024`, `FY2025`) financial report documents (both Markdown reports with complex multi-column financial tables/footnotes AND real multi-page `.pdf` financial reports generated with `reportlab` and parsed back via `pypdf`!) for 3 distinct companies:
     - **星云算力 (NebulaCompute, `688901.SH`)** — AI server & cloud infrastructure
     - **远航新能 (VoyageEnergy, `300812.SZ`)** — Energy storage & battery systems
     - **凌霄智造 (ApexRobotics, `09981.HK`)** — Industrial robotics & automation
   - `dataset.py`: **36 golden financial QA benchmark cases** across 3 categories:
     - Category A (12 cases): Fine-grained table lookup & unit disambiguation (testing table header retention when tables have 25+ rows).
     - Category B (12 cases): Cross-year (`2023 vs 2024 vs 2025`) and cross-company multi-hop comparisons (testing CRAG decomposition + hybrid retrieval).
     - Category C (12 cases): Financial ratio / YoY / CAGR / DuPont ROE / FCF calculation & hallucination verification (testing unit normalization & `FinancialCalculator` + `CitationVerifier`).
   - `run_benchmark.py`:
     - Runs 3 configurations offline deterministically:
       1. `baseline_naive_dense`: `NaiveFixedWindowChunker` (320 chars) + Dense-only retrieval
       2. `hybrid_parent_child`: Table-aware `ParentChildChunker` + `BM25 + Dense + RRF`
       3. `finflow_full`: Table-aware `ParentChildChunker` + `BM25 + Dense + RRF + FinancialCrossReranker + CRAGController + FinancialCalculator + SemanticQueryCache`
     - Computes exact metrics: `Recall@3`, `Recall@5`, `MRR`, `NDCG@5`, `TableHeaderRetentionRate`, `MultiHopCompleteness`, `NumericalVerificationAccuracy`, `AvgSearchLatencyMs`, and `AvgCacheHitLatencyMs`.
     - Writes `benchmark_report.json` and `benchmark_report.md` (into an output path or `docs/FINFLOW_BENCHMARK_REPORT.md`).
   - `test_finflow_bench.py`: Offline unit test verifying benchmark determinism, PDF round-trip ingestion, and verifying `finflow_full` measurably outperforms `baseline_naive_dense`.
2. **Portfolio & Interview Documentation**:
   - Create `FINFLOW_GUIDE_CN.md` at repo root (comprehensive project showcase for interviewers: system architecture diagram, core secondary-development innovations vs upstream DeerFlow, real benchmark results table from running `run_benchmark.py`, quickstart commands, and deep-dive technical design notes).
   - Add a clear pointer section at the top of `README_zh.md` introducing the **FinFlow 智能投研多智能体与混合 RAG 二次开发版** while keeping original links intact.
