# FinFlow synthetic benchmark

From `backend/`, with reportlab and pypdf installed, run

```sh
python scripts/benchmark/finflow_bench/run_benchmark.py
python scripts/benchmark/finflow_bench/test_finflow_bench.py
```

No arguments or provider access are needed. The runner regenerates the corpus in a temporary directory and replaces the [report](../../../../docs/FINFLOW_BENCHMARK_REPORT.md) and adjacent JSON. See the [guide](../../../../FINFLOW_GUIDE_CN.md) for package versions, scoring limits and extension tests.
