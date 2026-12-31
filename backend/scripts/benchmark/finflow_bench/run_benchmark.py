"""Run from a checkout with Python 3.12+, reportlab and pypdf."""

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "extensions/deerflow-extension-finflow"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deerflow_extension_finflow.calculator import CitationVerifier, FinancialCalculator, amount
from deerflow_extension_finflow.parsing import (
    FinancialDocumentParser,
    NaiveFixedWindowChunker,
    ParentChildChunker,
    table_unit,
)
from deerflow_extension_finflow.retrieval import SQLiteHybridIndex

from finflow_bench.corpus_generator import HEADER, generate
from finflow_bench.dataset import cases

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXT = ROOT / "extensions/deerflow-extension-finflow"
MODES = {
    "baseline_naive_dense": dict(w_sparse=0, rerank=False, use_crag=False, use_cache=False),
    "hybrid_parent_child": dict(w_sparse=1, rerank=False, use_crag=False, use_cache=False),
    "finflow_full": dict(w_sparse=1, rerank=True, use_crag=True, use_cache=True),
}
ROW = re.compile(r"\| ([^|\n]+) \| (-?\d+) \| -?\d+ \| N\d+ \|")


def calculate(op, values):
    calc = FinancialCalculator().calculate
    if op == "yoy_growth":
        return calc(op, current=values[0], previous=values[1])
    if op == "cagr":
        return calc(op, start=values[0], end=values[1], years=2)
    if op == "free_cash_flow":
        return calc(op, operating_cash_flow=values[0], capex=values[1], target_unit="百万元")
    profit, revenue, assets, equity = values
    return calc(
        op,
        net_margin=calc("margin", numerator=profit, revenue=revenue).value,
        asset_turnover=calc("ratio", numerator=revenue, denominator=assets).value,
        equity_multiplier=calc("ratio", numerator=assets, denominator=equity).value,
    )


def verified(case, evidence):
    if len(evidence) != len(case.facts):
        return False
    verifier = CitationVerifier()
    inputs = []
    tags = []
    hits = []
    for fact in case.facts:
        value, hit = evidence[fact]
        tag = f"[{hit.citation_id}]"
        if not verifier.verify(f"{value} {tag}", [hit]).is_grounded:
            return False
        inputs.append(value)
        tags.append(tag)
        hits.append(hit)
    result = calculate(case.operation, inputs)
    if not math.isclose(result.value, case.answer, abs_tol=1e-10):
        return False
    claim = f"{result.value:.4f}百万元" if result.unit != "ratio" else f"{100 * result.value:.6f}%"
    citations = " ".join(tags)
    false_claim = (
        f"{result.value + 1:.4f}百万元" if result.unit != "ratio" else f"{100 * result.value + 1:.6f}%"
    )
    return (
        verifier.verify(f"{claim} {citations}", hits, [result]).is_grounded
        and not verifier.verify(f"{false_claim} {citations}", hits, [result]).is_grounded
        and not verifier.verify(f"{claim} [FIN-missing]", hits, [result]).is_grounded
    )


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def grade(case, response, children):
    ranks, evidence = {}, {}
    gains = []
    for rank, hit in enumerate(response.hits, 1):
        before = len(ranks)
        # Resolve the actual citing child within each returned parent.
        for child in children[hit.parent_id]:
            unit = table_unit(child.text)
            for key, raw in ROW.findall(child.text):
                for f in case.facts:
                    if (f.document, f.metric) != (hit.meta.doc_id, key):
                        continue
                    scale = 100 if f.document.endswith("2024.md") else 1
                    if int(raw) != f.millions * scale:
                        continue
                    ranks.setdefault(f, rank)
                    if HEADER in child.text and unit and amount(raw + unit, "百万元") == f.millions:
                        source = replace(
                            hit,
                            text=child.text,
                            citation_id=child.citation_id,
                            page_start=child.page_start,
                            page_end=child.page_end,
                        )
                        evidence[f] = (raw + unit, source)
        gains.append(len(ranks) - before)
    ideal = sorted(Counter(f.document for f in case.facts).values(), reverse=True)
    n = len(case.facts)
    scores = {
        "Recall@3": sum(r <= 3 for r in ranks.values()) / n,
        "Recall@5": len(ranks) / n,
        "MRR": 1 / min(ranks.values()) if ranks else 0,
        "NDCG@5": dcg(gains) / dcg(ideal),
    }
    if case.id.startswith("B"):
        scores["MultiHopCompleteness"] = int(len(ranks) == n)
    if case.operation:
        scores["NumericalVerificationAccuracy"] = int(verified(case, evidence))
    return dict(
        id=case.id,
        gains=gains,
        subqueries=len(response.subqueries),
        quality=response.quality,
        grounded_inputs=len(evidence),
        scores=scores,
    )


def evaluate(reports, dataset, mode):
    options = MODES[mode]
    chunker = NaiveFixedWindowChunker(320) if not options["w_sparse"] else ParentChildChunker()
    children = {}
    decisions, elapsed, cached = [], [], []
    with closing(SQLiteHybridIndex(chunker=chunker)) as index:
        for report in reports:
            index.ingest(report)
            for child in chunker.chunk(report)[1]:
                children.setdefault(child.parent_id, []).append(child)
        for case in dataset:
            start = perf_counter_ns()
            response = index.search(case.query, top_k=5, **options)
            elapsed.append(perf_counter_ns() - start)
            if response.cache_hit:
                raise RuntimeError("Unexpected warm search")
            if options["use_cache"]:
                start = perf_counter_ns()
                warm = index.search(case.query, top_k=5, **options)
                cached.append(perf_counter_ns() - start)
                if not warm.cache_hit or warm != response:
                    raise RuntimeError("Invalid cache replay")
            decisions.append(grade(case, response, children))
    keys = dict.fromkeys(k for d in decisions for k in d["scores"])
    metrics = {k: mean(d["scores"][k] for d in decisions if k in d["scores"]) for k in keys}
    chunks = [c.text for group in children.values() for c in group if ROW.search(c.text)]
    metrics["TableHeaderRetentionRate"] = mean(int(HEADER in s and bool(table_unit(s))) for s in chunks)
    metrics["AvgSearchLatencyMs"] = mean(elapsed) / 1e6
    metrics["AvgCacheHitLatencyMs"] = mean(cached) / 1e6 if cached else None
    return dict(metrics=metrics, table_chunks=len(chunks), cache_hits=len(cached), cases=decisions)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run():
    dataset = cases()
    with TemporaryDirectory() as tmp:
        files = list(generate(Path(tmp)))
        manifest = {p.name: digest(p.read_bytes()) for p, _ in files}
        reports = [FinancialDocumentParser().parse(p, **meta) for p, meta in files]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, encoding="utf-8"
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    sources = sorted([*HERE.glob("*.py"), *(EXT / "deerflow_extension_finflow").glob("*.py")])
    return dict(
        dataset="synthetic-v1",
        dataset_sha256=digest(repr(dataset).encode("utf-8")),
        git_base=revision,
        source_sha256={p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sources},
        python=platform.python_version(),
        libraries={p: version(p) for p in ("reportlab", "pypdf")},
        config=dict(
            modes=MODES,
            top_k=5,
            candidate_k=50,
            rrf_k=60,
            rows_per_child=6,
            window=320,
            encoder="LocalFinancialEmbedder/384",
            clock="perf_counter_ns",
            prompt=None,
            seed=None,
        ),
        manifest=manifest,
        results={mode: evaluate(reports, dataset, mode) for mode in MODES},
    )


def markdown(report):
    results = report["results"]
    ambiguous = sum(d["quality"] == "AMBIGUOUS" for d in results["finflow_full"]["cases"])
    lines = [
        "# FinFlow 离线财报基准",
        "",
        "合成数据 · 3 家公司 × 3 个财年 · 9 份 Markdown 和 9 份双页 PDF · 36 题。",
        "",
        "| 指标 | " + " | ".join(results) + " |",
        "|---|---:|---:|---:|",
    ]
    for key in next(iter(results.values()))["metrics"]:
        values = [r["metrics"][key] for r in results.values()]
        lines.append(f"| {key} | " + " | ".join("—" if x is None else f"{x:.6f}" for x in values) + " |")
    lines.extend(
        [
            "",
            "## 评分口径",
            "",
            "- A 类查表、B 类比较、C 类计算各 12 题。按返回父块中的公司、年份、报表、完整指标行与实际值匹配，重复行只计一次。前三或前五的行召回率与首个命中的倒数按题平均。NDCG 以新增命中行数为线性增益，理想排序按每份报表所需行数递减。",
            "- 表头保留率统计索引中含完整数据行的子块同时保留列名与单位的比例。多跳完整率统计 B 类前五覆盖全部目标行的题目比例。",
            "- 数值准确率只计 C 类。各组使用相同的离线计算与核验探针，按题设指定公式，从返回父块定位实际引用子块，要求表头、单位、输入引用、独立金标、正确结论与错误数字、无效引用的拒绝检查全部通过。缺证计失败。",
            f"- 完整组有 {ambiguous}/36 题被 CRAG 标记为 AMBIGUOUS。评分只检验可用证据与指定计算，未测试模型自主选公式、遵守拒答提示或生成答案。",
            "- 延迟为 36 次首次检索和紧接着的相同查询缓存命中均值（毫秒），不含建库与评分。破折号表示缓存关闭。耗时随机器与负载变化。",
            "",
            "详见 [逐题评分与版本清单](FINFLOW_BENCHMARK_REPORT.json)。",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = run()
    path = ROOT / "docs/FINFLOW_BENCHMARK_REPORT"
    path.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
