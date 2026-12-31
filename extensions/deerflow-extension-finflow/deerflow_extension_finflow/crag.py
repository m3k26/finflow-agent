"""Query facets shared by corrective retrieval and cache partitioning."""

import re
from itertools import product

from .domain import SearchResponse
from .retrieval import METRICS, metrics

QUERY_WORDS = frozenset(
    [
        "please",
        "show",
        "give",
        "me",
        "find",
        "from",
        "to",
        "by",
        "between",
        "versus",
        "change",
        "rate",
        "with",
        "total",
        "value",
        "amount",
        "s",
        "a",
        "an",
        "its",
        "list",
        "year",
        "over",
        "quarter",
        "trend",
        "did",
        "last",
        "rmb",
        "usd",
        "million",
        "billion",
        "fy",
        "yoy",
        "vs",
        "cagr",
        "qoq",
        "compare",
        "and",
        "or",
        "for",
        "in",
        "the",
        "of",
        "what",
        "is",
        "was",
        "are",
        "were",
        "how",
        "much",
        "growth",
        "annual",
        "report",
    ]
)


def periods(query):
    tokens = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)|Q[1-4]|H[12]", query.upper())
    years = [t for t in tokens if t.isdigit()]
    parts = [t for t in tokens if not t.isdigit()]
    if len(years) == 2 and re.search(
        r"(?:19|20)\d{2}年?\s*(?:[-–—至到]|through)\s*(?:FY)?(?:19|20)\d{2}", query, re.IGNORECASE
    ):
        first, last = map(int, years)
        if first < last:
            years = [str(year) for year in range(first, last + 1)]
    if len(years) == len(parts) > 1:
        return tuple(dict.fromkeys(y + p for y, p in zip(years, parts)))
    return tuple(dict.fromkeys(y + p for y, p in product(years or [""], parts or [""]) if y or p))


def entities(query, docs):
    # Prefer the longest matching name and collapse company/ticker aliases.
    names = {}
    for m in docs:
        for name in (m.company, m.ticker):
            if name:
                names[name.casefold()] = m.ticker or m.company
    found = []
    remaining = query.casefold()
    for name in sorted(names, key=len, reverse=True):
        pattern = re.escape(name)
        if name.isascii():
            pattern = rf"(?<![a-z]){pattern}(?![a-z])"
        remaining, count = re.subn(pattern, " ", remaining)
        if count:
            found.append(names[name])
    # Keep explicit but unindexed issuers in the coverage check.
    remaining = re.sub(r"(?<![0-9])(?:fy)?(?:19|20)\d{2}(?!\d)|[qh][1-4]", " ", remaining)
    for pattern in METRICS.values():
        remaining = re.sub(pattern, " ", remaining)
    remaining = re.sub(
        r"请问|查询|比较|对比|分析|年度|年报|报告|季度|同比|环比|增长率?|分别|是多少|多少|如何|公司|以及|和|与|的|年",
        " ",
        remaining,
    )
    has_metric = bool(metrics(query))
    for token in re.findall(r"[\u4e00-\u9fff]{2,}|\d{5,6}(?:\.[a-z]{2})?|[a-z]+", remaining):
        if token in QUERY_WORDS:
            continue
        if not token.isascii() or token.upper() in query or token[0].isdigit() or has_metric:
            found.append(token.upper())
    return tuple(dict.fromkeys(found))


def matches(meta, entity, period):
    return (not entity or entity.casefold() in (meta.company.casefold(), meta.ticker.casefold())) and (
        not period or any(p == period or (len(period) == 2 and p.endswith(period)) for p in periods(meta.fiscal_period))
    )


class CRAGController:
    def __init__(self, retriever, min_score=0.02, correct_score=0.05):
        self.retriever = retriever
        self.min_score = min_score
        self.correct_score = correct_score

    def search(self, query, initial, docs, top_k, options):
        companies = entities(query, docs)
        dates = periods(query)
        wanted = metrics(query)
        terms = {key: re.search(pattern, query, re.IGNORECASE)[0] for key, pattern in METRICS.items() if key in wanted}
        targets = list(product(companies or [""], dates or [""], terms or [""]))

        def covers(hit, target):
            return matches(hit.meta, *target[:2]) and (not target[2] or target[2] in metrics(hit.parent_context))

        def evaluate(hits):
            if not hits or hits[0].score < self.min_score:
                return "INCORRECT"
            covered = sum(any(covers(h, t) for h in hits) for t in targets)
            if not covered:
                return "INCORRECT"
            return "CORRECT" if covered == len(targets) and hits[0].score >= self.correct_score else "AMBIGUOUS"

        hits = initial.hits
        quality = evaluate(hits)
        rewrites = []
        if quality != "CORRECT" or len(targets) > 1:
            merged = {h.parent_id: h for h in hits}
            for target in targets:
                subquery = " ".join(filter(None, (*target[:2], terms.get(target[2], query))))
                rewrites.append(subquery)
                result = self.retriever._search(subquery, top_k, target=target[:2], **options)
                for hit in result.hits:
                    if hit.parent_id not in merged or hit.score > merged[hit.parent_id].score:
                        merged[hit.parent_id] = hit
            # Recompute original-query boosts once, without stacking sub-query bonuses.
            for h in merged.values():
                h.score = h.base_score
            ranked = self.retriever.reranker.rerank(query, list(merged.values()))
            selected = {}
            for target in targets:
                best = next((h for h in ranked if covers(h, target)), None)
                if best:
                    selected[best.parent_id] = best
            for hit in ranked:
                selected.setdefault(hit.parent_id, hit)
            hits = sorted(list(selected.values())[:top_k], key=lambda h: -h.score)
            quality = evaluate(hits)
        response = SearchResponse(query, hits, quality, rewrites)
        if quality != "CORRECT":
            missing = [" ".join(t).strip() for t in targets if not any(covers(h, t) for h in hits)]
            response.abstention_notice = (
                "Insufficient evidence. Do not fabricate missing figures. Cite only verified values."
            )
            if any(missing):
                response.abstention_notice += " Missing coverage: " + ", ".join(missing)
        return response
