# FinFlow research

Install `extensions/deerflow-extension-finflow` in the Python environment used by DeerFlow. For standalone MCP use, merge the server in `extensions_config.finflow.example.json` into the local extensions configuration. The stdio server resolves relative paths from its working directory. Use a trusted client and a dedicated report collection.

For the packaged plugin, install into the Gateway environment and add the following entry to the operator's `config.yaml`. Restart the Gateway.

```yaml
plugins:
  - name: finflow
    package: deerflow-extension-finflow
    use: deerflow_extension_finflow:install
    enabled: true
    config:
      db_path: finflow.sqlite
      report_root: reports
```

Use a dedicated directory containing only approved filings. Plugin paths resolve beneath report_root, which defaults to the working directory. The corpus and cache are shared across the deployment. The HTTP interface at `/api/finflow` uses one shared verification session. Restrict it to trusted operators. Plugin verification uses the current thread and run. SQLite stores report text and cached evidence in plaintext.

Follow the financial-deep-research skill. Search accepts `scope_filter` with company, ticker or fiscal_period. Both `use_cache` and `use_crag` default to true. Disabling reranking bypasses correction. Set top_k to at least the number of company and period pairs. An abstention notice identifies insufficient support. Ingestion invalidates cached searches. GET `/api/finflow/stats` shows process counters and POST `/api/finflow/cache/clear` removes cached results.

To enable the Redis layer, install the redis extra and set redis_url in the plugin config. Redis receives serialized results with a one-hour expiry. SQLite controls which entries are reachable, including after clear or ingestion. Redis failures fall back to SQLite.
