from dataclasses import dataclass, field


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    company: str = ""
    ticker: str = ""
    fiscal_period: str = ""
    currency_unit: str = ""


@dataclass(frozen=True)
class ParentChunk:
    parent_id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int
    is_table: bool = False


@dataclass(frozen=True)
class ChildChunk:
    citation_id: str
    parent_id: str
    text: str
    page_start: int
    page_end: int


@dataclass
class SearchHit:
    citation_id: str
    parent_id: str
    text: str
    parent_context: str
    score: float
    meta: DocumentMeta
    page_start: int
    page_end: int
    is_table: bool
    sparse_score: float
    dense_score: float
    base_score: float = 0.0


@dataclass
class SearchResponse:
    query: str
    hits: list[SearchHit]
    quality: str | None = None
    subqueries: list[str] = field(default_factory=list)
    abstention_notice: str | None = None
    cache_hit: bool = field(default=False, compare=False)
    semantic_hit: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class CalcResult:
    operation: str
    value: float
    unit: str
    formula: str
    inputs: dict


@dataclass
class CitationCheckResult:
    is_grounded: bool
    hallucinated_numbers: list[str]
    missing_citations: list[str]
    verified_claims: list[str]
