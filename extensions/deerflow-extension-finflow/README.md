# FinFlow research tools

Install from this directory with Python 3.12 or newer and launch the stdio server.

```sh
python -m pip install -e ".[test]"
python -m deerflow_extension_finflow.mcp_server --db-path reports.sqlite
```

Without a database path the index lives in memory. Use a trusted local MCP client.
The process reads files accessible to its OS account. Reports, text and vectors
are stored in plain SQLite. Use a separate database per collection and embedding model.

## MCP workflow

Send JSON-RPC 2.0 requests as UTF-8 lines or with a Content-Length header counting
bytes. Start with initialize, notifications/initialized and tools/list. Each
tools/call returns JSON in both content and structuredContent. Example requests follow.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"finflow_ingest_report","arguments":{"path":"report.md","metadata":{"doc_id":"acme","ticker":"ACME","fiscal_period":"FY2025"}}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"finflow_hybrid_search","arguments":{"query":"ACME FY2025 revenue","top_k":3}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"finflow_calc_metrics","arguments":{"operation":"yoy_growth","inputs":{"current":"1.2亿元","previous":"100 million"}}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"finflow_verify_citations","arguments":{"draft":"Revenue grew 20% [FIN-acme-C0]."}}}
```

Replace the sample citation with a returned citation_id. The verifier compares figures
in each sentence with the cited child text or a calculation recorded in this session.
Rounding tolerance is half the last displayed place. A match establishes numerical
presence only. Review the row, period and formula inputs before relying on it.
Ingestion clears session evidence. Reusing a doc_id replaces that document.

## Calculations

| Operation | Input keys | Result |
| --- | --- | --- |
| yoy_growth | current, previous | Change divided by absolute previous value |
| cagr | start, end, years | Annual compound growth |
| margin | numerator, revenue | Share of revenue |
| ratio | numerator, denominator | Quotient |
| dupont_roe | net_margin, asset_turnover, equity_multiplier | Product |
| free_cash_flow | operating_cash_flow, capex | Cash flow less positive capital spending |
| variance | actual, budget | Actual less budget |
| sum_series | values | Sum of an array |

Ratios are fractions, so 0.2 means 20%. Amounts accept numbers in target_unit
(default 元), strings such as 3.5 million or objects such as
`{"value":35,"unit":"万元"}`. Supported scales include 元, 万元, 百万元, 亿元,
thousand, million and billion. All inputs must share a currency. Decimal arithmetic
precedes conversion to JSON numbers.

## Retrieval and tests

FinancialDocumentParser accepts UTF-8 Markdown, plain text and PDFs with extractable
text. Aligned columns and repeated headers are detected heuristically. Scans need OCR
before ingestion. Supply metadata overrides for ambiguous headers.

SQLiteHybridIndex uses exact scoring over the collection and rebuilds local IDF
vectors on ingestion. For a dense baseline use NaiveFixedWindowChunker(320) and
search with w_sparse=0 and rerank=False. For remote scoring install the remote
extra and pass OpenAICompatibleEmbedder to the index or FinancialCrossReranker
with a rerank endpoint to HybridRetriever. Remote adapters transmit report excerpts
to the configured provider.

From the repository root run the offline suite, including the harness manifest check.

```sh
python -m unittest discover -s extensions/deerflow-extension-finflow/tests -t extensions/deerflow-extension-finflow -v
```
