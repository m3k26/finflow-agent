"""Exact, offline hybrid retrieval for small financial report collections."""

import hashlib
import json
import math
import re
import sqlite3
from threading import RLock
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Protocol

from .domain import DocumentMeta, SearchHit, SearchResponse
from .parsing import ParentChildChunker, PERIOD

METRICS = {
    "revenue": r"营业收入|营收|revenue|sales",
    "profit": r"归母净利润|净利润|净利|net income|net profit",
    "research": r"研发投入|研发费用|r&d expenses?|r&d",
    "gross_margin": r"毛利率|gross margin",
    "cash": r"经营活动现金流|operating cash flow",
    "leverage": r"资产负债率|debt ratio",
    "receivables": r"应收账款|accounts receivable",
    "contracts": r"合同负债|contract liabilities",
    "roe": r"roe|return on equity",
    "fcf": r"自由现金流|free cash flow",
}


def metrics(text):
    return {name for name, pattern in METRICS.items() if re.search(pattern, text, re.I)}


class FinancialTokenizer:
    def tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r"\d{5,6}\.[a-z]{2}|fy\d{4}|\d{4}[qh]\d|h[12]|[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z]+", text)
        for word in re.findall(r"[\u4e00-\u9fff]+", text):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
        for pattern in METRICS.values():
            tokens.extend(re.findall(pattern, text))
        return tokens


class OkapiBM25:
    def __init__(self, counts, k1=1.5, b=0.75):
        self.counts = counts
        self.k1, self.b = k1, b
        self.df = Counter(term for row in counts for term in row)
        self.avg = sum(sum(row.values()) for row in counts) / max(len(counts), 1) or 1

    def scores(self, tokens):
        result = []
        for row in self.counts:
            norm = self.k1 * (1 - self.b + self.b * sum(row.values()) / self.avg)
            result.append(
                sum(
                    math.log((len(self.counts) + 1) / (self.df[t] + 0.5)) * row[t] * (self.k1 + 1) / (row[t] + norm)
                    for t in set(tokens)
                    if t in row
                )
            )
        return result


class DenseEmbedderPort(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize(vector):
    length = math.hypot(*vector) or 1
    return [v / length for v in vector]


class LocalFinancialEmbedder:
    def __init__(self, dim=384):
        self.dim = dim
        self.idf = {}

    def features(self, text):
        tokens = FinancialTokenizer().tokenize(text)
        features = Counter(tokens)
        for left, right in zip(tokens, tokens[1:]):
            features[left + " " + right] += 0.35
        for name in metrics(text):
            features["metric:" + name] += 6
        return features

    def fit(self, texts):
        df = Counter(t for text in texts for t in self.features(text))
        self.idf = {t: 1 + math.log((1 + len(texts)) / (1 + n)) for t, n in df.items()}

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for term, count in self.features(text).items():
                key = int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest(), "big")
                vector[key % self.dim] += math.copysign(count * self.idf.get(term, 1), 1 if key >> 63 else -1)
            vectors.append(_normalize(vector))
        return vectors


class OpenAICompatibleEmbedder:
    def __init__(self, endpoint, model, api_key):
        self.endpoint, self.model, self.api_key = endpoint, model, api_key

    def embed(self, texts):
        import httpx

        response = httpx.post(
            self.endpoint,
            headers={"Authorization": "Bearer " + self.api_key},
            json={"model": self.model, "input": texts},
            timeout=30,
        )
        response.raise_for_status()
        return [_normalize(item["embedding"]) for item in sorted(response.json()["data"], key=lambda x: x["index"])]


class SQLiteHybridIndex:
    def __init__(self, db_path=":memory:", embedder=None, chunker=None, *, redis=None):
        from .cache import SemanticQueryCache

        self.lock = RLock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.cache = SemanticQueryCache(self.db, redis=redis)
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder or LocalFinancialEmbedder()
        self.chunker = chunker or ParentChildChunker()
        self.db.executescript(
            """
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS corpus(version INTEGER);
            INSERT INTO corpus SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM corpus);
            CREATE TABLE IF NOT EXISTS documents(doc_id TEXT PRIMARY KEY, meta TEXT, pages TEXT);
            CREATE TABLE IF NOT EXISTS parents(parent_id TEXT PRIMARY KEY,
                doc_id TEXT REFERENCES documents ON DELETE CASCADE, context TEXT, is_table INTEGER, first_page INTEGER, last_page INTEGER);
            CREATE TABLE IF NOT EXISTS children(citation_id TEXT PRIMARY KEY,
                parent_id TEXT REFERENCES parents ON DELETE CASCADE, text TEXT, page_start INTEGER, page_end INTEGER, counts TEXT, vector TEXT);
            CREATE TABLE IF NOT EXISTS weights(term TEXT PRIMARY KEY, idf REAL);
        """
        )

    @property
    def corpus_version(self):
        return self.db.execute("SELECT version FROM corpus").fetchone()[0]

    def close(self):
        self.db.close()

    def ingest(self, report):
        parents, children = self.chunker.chunk(report)
        meta = report.meta
        with self.lock, self.db:
            self.db.execute("UPDATE corpus SET version=version+1")
            removed = self.db.execute("DELETE FROM query_cache").rowcount
            self.db.execute("DELETE FROM documents WHERE doc_id=?", (meta.doc_id,))
            self.db.execute(
                "INSERT INTO documents VALUES(?,?,?)", (meta.doc_id, json.dumps(asdict(meta)), json.dumps(report.pages))
            )
            for p in parents:
                self.db.execute(
                    "INSERT INTO parents VALUES(?,?,?,?,?,?)",
                    (p.parent_id, p.doc_id, p.text, p.is_table, p.page_start, p.page_end),
                )
            for c in children:
                counts = Counter(FinancialTokenizer().tokenize(c.text))
                self.db.execute(
                    "INSERT INTO children VALUES(?,?,?,?,?,?,NULL)",
                    (c.citation_id, c.parent_id, c.text, c.page_start, c.page_end, json.dumps(counts)),
                )
            # IDF changes affect every local vector, including previously indexed reports.
            local = isinstance(self.embedder, LocalFinancialEmbedder)
            rows = self.db.execute(
                "SELECT citation_id,text FROM children" + ("" if local else " WHERE vector IS NULL")
            ).fetchall()
            texts = [r["text"] for r in rows]
            if local:
                self.embedder.fit(texts)
                self.db.execute("DELETE FROM weights")
                self.db.executemany("INSERT INTO weights VALUES(?,?)", self.embedder.idf.items())
            vectors = self.embedder.embed(texts)
            self.db.executemany(
                "UPDATE children SET vector=? WHERE citation_id=?",
                [(json.dumps(v), r["citation_id"]) for r, v in zip(rows, vectors, strict=True)],
            )
        self.cache.counts["evictions"] += removed
        return {"doc_id": meta.doc_id, "parents": len(parents), "children": len(children)}

    def search(self, query, top_k=5, **options):
        return HybridRetriever(self).search(query, top_k, **options)


def reciprocal_rank_fusion(sparse, dense, rrf_k=60, w_sparse=1, w_dense=1):
    scores = Counter()
    for ranking, weight in ((sparse, w_sparse), (dense, w_dense)):
        if weight:
            for rank, key in enumerate(ranking, 1):
                scores[key] += weight / (rrf_k + rank)
    return scores


class FinancialCrossReranker:
    def __init__(self, endpoint=None, model="BAAI/bge-reranker-v2-m3", api_key=""):
        self.endpoint, self.model, self.api_key = endpoint, model, api_key

    def rerank(self, query, hits):
        q = query.lower()
        periods = set(re.findall(PERIOD, q, re.I))
        for hit in hits:
            m = hit.meta
            entity = any(name and name.lower() in q for name in (m.company, m.ticker))
            period = m.fiscal_period.lower().removeprefix("fy")
            match = any(p.removeprefix("fy") == period for p in periods)
            hit.score += 0.04 * entity + 0.035 * match + 0.02 * len(metrics(q) & metrics(hit.text))
            if hit.is_table and re.search(r"\d|多少|%|how much|amount", q):
                hit.score += 0.008
        if self.endpoint and hits:
            import httpx

            response = httpx.post(
                self.endpoint,
                headers={"Authorization": "Bearer " + self.api_key},
                json={"model": self.model, "query": query, "documents": [h.text for h in hits]},
                timeout=30,
            )
            response.raise_for_status()
            for item in response.json()["results"]:
                hits[item["index"]].score += 0.1 * item["relevance_score"]
        return sorted(hits, key=lambda h: -h.score)


class HybridRetriever:
    def __init__(self, index, reranker=None):
        self.index = index
        self.reranker = reranker or FinancialCrossReranker()

    def search(self, query, top_k=5, *, use_crag=True, use_cache=True, scope_filter=None, **options):
        from .crag import CRAGController

        scope = scope_filter or {}
        if (
            not isinstance(scope, dict)
            or scope.keys() - {"ticker", "company", "fiscal_period"}
            or not all(isinstance(v, str) for v in scope.values())
        ):
            raise ValueError("Expected company, ticker or fiscal_period string filters")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        with self.index.lock:
            db = self.index.db
            version = self.index.corpus_version
            docs = [DocumentMeta(**json.loads(raw)) for (raw,) in db.execute("SELECT meta FROM documents")]
            options["scope_filter"] = scope

            def retrieve():
                initial = self._search(query, top_k, **options)
                if not use_crag or not options.get("rerank", True):
                    return initial
                return CRAGController(self).search(query, initial, docs, top_k, options)

            if not use_cache:
                return retrieve()
            encoder = self.index.embedder
            if isinstance(encoder, LocalFinancialEmbedder):
                encoder.idf = dict(db.execute("SELECT * FROM weights"))
            settings = [
                top_k,
                use_crag,
                options,
                getattr(self.reranker, "model", None),
                getattr(self.reranker, "endpoint", None),
            ]
            return self.index.cache.resolve(query, version, docs, settings, encoder, retrieve)

    def _search(
        self,
        query,
        top_k=5,
        *,
        scope_filter=None,
        target=None,
        candidate_k=50,
        rrf_k=60,
        w_sparse=1,
        w_dense=1,
        rerank=True,
    ):
        db = self.index.db
        rows = db.execute(
            """SELECT children.*, meta, context, is_table FROM children JOIN parents USING(parent_id)
                           JOIN documents USING(doc_id) ORDER BY citation_id"""
        ).fetchall()
        if target or scope_filter:
            from .crag import matches

            def allowed(row):
                meta = DocumentMeta(**json.loads(row["meta"]))
                return (not target or matches(meta, *target)) and all(
                    getattr(meta, k).casefold().removeprefix("fy" if k == "fiscal_period" else "")
                    == v.casefold().removeprefix("fy" if k == "fiscal_period" else "")
                    for k, v in scope_filter.items()
                )

            rows = [row for row in rows if allowed(row)]
        if not rows:
            return SearchResponse(query, [])
        sparse = (
            OkapiBM25([json.loads(r["counts"]) for r in rows]).scores(FinancialTokenizer().tokenize(query))
            if w_sparse
            else [0.0] * len(rows)
        )
        encoder = self.index.embedder
        if isinstance(encoder, LocalFinancialEmbedder):
            encoder.idf = dict(db.execute("SELECT * FROM weights"))
        dense = [0.0] * len(rows)
        if w_dense:
            vector = encoder.embed([query])[0]
            dense = [math.sumprod(vector, json.loads(r["vector"])) for r in rows]

        def ranking(scores):
            return sorted((i for i, v in enumerate(scores) if v > 0), key=lambda i: -scores[i])[:candidate_k]

        fused = reciprocal_rank_fusion(ranking(sparse), ranking(dense), rrf_k, w_sparse, w_dense)
        hits = []
        for i, score in fused.most_common():
            r = rows[i]
            hits.append(
                SearchHit(
                    r["citation_id"],
                    r["parent_id"],
                    r["text"],
                    r["context"],
                    score,
                    DocumentMeta(**json.loads(r["meta"])),
                    r["page_start"],
                    r["page_end"],
                    bool(r["is_table"]),
                    sparse[i],
                    dense[i],
                    base_score=score,
                )
            )
        groups = defaultdict(list)
        for hit in self.reranker.rerank(query, hits) if rerank else hits:
            groups[hit.parent_id].append(hit)
        best = []
        for group in groups.values():
            winner = group[0]
            winner.score *= 1 + 0.02 * min(len(group) - 1, 5)
            best.append(winner)
        return SearchResponse(query, sorted(best, key=lambda h: -h.score)[:top_k])
