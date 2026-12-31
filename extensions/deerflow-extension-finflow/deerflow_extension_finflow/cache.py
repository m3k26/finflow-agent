"""SQLite query cache with an optional Redis read-through layer."""

import json
import math
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from uuid import uuid4

from .crag import entities, periods
from .domain import DocumentMeta, SearchHit, SearchResponse
from .retrieval import METRICS, metrics


def normalize(query):
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split()).strip(" ?？。")


class SemanticQueryCache:
    def __init__(self, db, similarity_threshold=0.92, max_entries=512, redis=None):
        self.db = db
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.redis = redis
        self.redis_errors = (OSError,)
        if redis is not None:
            try:
                from redis.exceptions import RedisError
            except ImportError:
                pass
            else:
                self.redis_errors += (RedisError,)
        self.counts = Counter()
        db.executescript("""
            CREATE TABLE IF NOT EXISTS query_cache(
                partition TEXT, query TEXT, vector TEXT, id TEXT, response TEXT,
                PRIMARY KEY(partition, query));
            CREATE UNIQUE INDEX IF NOT EXISTS query_cache_id ON query_cache(id);
        """)

    def clear(self):
        with self.db:
            self.counts["evictions"] += self.db.execute("DELETE FROM query_cache").rowcount

    def stats(self):
        c = self.counts
        return {
            **{k: c[k] for k in ("hits", "semantic_hits", "misses", "evictions", "redis_errors")},
            "avg_hit_ms": c["hit_ms"] / max(1, c["hits"]),
            "avg_miss_ms": c["miss_ms"] / max(1, c["misses"]),
        }

    def _redis(self, operation, *args):
        if self.redis is None:
            return None
        try:
            return getattr(self.redis, operation)(*args)
        except self.redis_errors:
            # Optional acceleration must not make the SQLite source unavailable.
            self.counts["redis_errors"] += 1
            return None

    def resolve(self, query, version, docs, scope, embedder, retrieve):
        start = time.perf_counter()
        key = normalize(query)
        # Preserve unrecognized names as well as known metadata and numeric qualifiers.
        canonical = key
        for metric, pattern in METRICS.items():
            canonical = re.sub(pattern, metric, canonical)
        residual = re.sub(r"请问|查询|是多少|是什么|多少|的|为|年|[？?，,。 ]", "", canonical)
        partition = json.dumps(
            [
                version,
                scope,
                periods(key),
                entities(query, docs),
                sorted(metrics(key)),
                re.findall(r"\d+", key),
                re.findall(r"[\u4e00-\u9fff]+", residual),
            ],
            sort_keys=True,
        )
        exact = self.db.execute("SELECT id FROM query_cache WHERE partition=? AND query=?", (partition, key)).fetchone()
        match = exact[0] if exact else None
        if not match:
            vector = embedder.embed([canonical])[0]
            best = self.similarity_threshold
            for entry_id, data in self.db.execute("SELECT id,vector FROM query_cache WHERE partition=?", (partition,)):
                other = json.loads(data)
                if len(vector) != len(other):
                    continue
                cosine = math.sumprod(vector, other) / (math.hypot(*vector) * math.hypot(*other) or 1)
                if cosine >= best:
                    best, match = cosine, entry_id
        if match:
            raw = self._redis("get", "finflow:" + match)
            if raw is None:
                raw = self.db.execute("SELECT response FROM query_cache WHERE id=?", (match,)).fetchone()[0]
            data = json.loads(raw)
            for h in data["hits"]:
                h["meta"] = DocumentMeta(**h["meta"])
            data["hits"] = [SearchHit(**h) for h in data["hits"]]
            response = SearchResponse(**data)
            response.query = query
            response.cache_hit = True
            response.semantic_hit = exact is None
            self.counts["semantic_hits"] += response.semantic_hit
            self.counts["hits"] += 1
            self.counts["hit_ms"] += (time.perf_counter() - start) * 1000
            return response

        response = retrieve()
        raw = json.dumps(asdict(response))
        entry_id = uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO query_cache VALUES(?,?,?,?,?)",
                (partition, key, json.dumps(vector), entry_id, raw),
            )
            self.counts["evictions"] += self.db.execute(
                "DELETE FROM query_cache WHERE rowid IN (SELECT rowid FROM query_cache ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                (self.max_entries,),
            ).rowcount
        self._redis("setex", "finflow:" + entry_id, 3600, raw)
        self.counts["misses"] += 1
        self.counts["miss_ms"] += (time.perf_counter() - start) * 1000
        return response
