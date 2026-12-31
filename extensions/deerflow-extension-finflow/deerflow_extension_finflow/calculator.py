"""Decimal financial formulas and sentence-local evidence checks."""

import re
from decimal import Decimal, localcontext

from .domain import CalcResult, CitationCheckResult
from .parsing import table_unit

UNITS = {
    "元": 1,
    "万元": 10000,
    "万": 10000,
    "百万元": 1000000,
    "百万": 1000000,
    "亿元": 100000000,
    "亿": 100000000,
    "thousand": 1000,
    "million": 1000000,
    "billion": 1000000000,
}
FORMULAS = {
    "yoy_growth": "(current - previous) / abs(previous)",
    "cagr": "(end / start) ** (1 / years) - 1",
    "margin": "numerator / revenue",
    "ratio": "numerator / denominator",
    "dupont_roe": "net_margin * asset_turnover * equity_multiplier",
    "free_cash_flow": "operating_cash_flow - capex",
    "variance": "actual - budget",
    "sum_series": "sum(values)",
}
QUANTITY = re.compile(
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%|" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")?", re.I
)


def amount(value, target):
    if isinstance(value, dict):
        value = str(value["value"]) + value.get("unit", "")
    match = QUANTITY.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"Invalid amount {value}")
    number = Decimal(match[1].replace(",", ""))
    unit = (match[2] or target).lower()
    return number / 100 if unit == "%" else number * UNITS[unit] / UNITS[target]


class FinancialCalculator:
    def calculate(self, operation, inputs=None, target_unit="元", **kwargs):
        if target_unit not in UNITS or operation not in FORMULAS:
            raise ValueError("Unknown unit or operation")
        args = {**(inputs or {}), **kwargs}
        with localcontext() as ctx:
            ctx.prec = 40

            def get(key):
                return amount(args[key], target_unit)

            match operation:
                case "yoy_growth":
                    previous = get("previous")
                    result = (get("current") - previous) / abs(previous)
                case "cagr":
                    start, end, years = get("start"), get("end"), get("years")
                    if start <= 0 or end < 0 or years <= 0:
                        raise ValueError("CAGR requires positive start and years and nonnegative end")
                    result = (end / start) ** (1 / years) - 1
                case "margin":
                    result = get("numerator") / get("revenue")
                case "ratio":
                    result = get("numerator") / get("denominator")
                case "dupont_roe":
                    result = get("net_margin") * get("asset_turnover") * get("equity_multiplier")
                case "free_cash_flow":
                    result = get("operating_cash_flow") - get("capex")
                case "variance":
                    result = get("actual") - get("budget")
                case "sum_series":
                    result = sum((amount(v, target_unit) for v in args["values"]), Decimal(0))
        unit = target_unit if operation in {"free_cash_flow", "variance", "sum_series"} else "ratio"
        return CalcResult(operation, float(result), unit, FORMULAS[operation], args)


TAG = re.compile(r"\[(FIN-[^\]\s]+)\]")


def figures(text, default=""):
    for m in QUANTITY.finditer(TAG.sub("", text)):
        raw = m[0].strip()
        unit = (m[2] or default).lower()
        number = Decimal(m[1].replace(",", ""))
        scale = Decimal("0.01") if unit == "%" else Decimal(UNITS.get(unit, 1))
        yield raw, number * scale, unit, scale * Decimal(10) ** number.as_tuple().exponent / 2


class CitationVerifier:
    def verify(self, draft, hits, calculations=()):
        sources = {h.citation_id: h for h in hits}
        missing, wrong, verified = [], [], []
        outputs = [(Decimal(str(c.value)) * UNITS.get(c.unit, 1), c.unit) for c in calculations]
        # Keep a trailing citation with its sentence, even after punctuation.
        draft = re.sub(r"([。.!?])\s*(\[FIN-[^\]]+\])", r" \2\1", draft)
        for sentence in re.split(r"[。！？!?\n；;]|\.(?!\d)(?=\s|$)", draft):
            tags = TAG.findall(sentence)
            unknown = [tag for tag in tags if tag not in sources]
            missing.extend(unknown)
            claims = list(figures(sentence))
            if not claims:
                continue
            evidence = []
            for tag in tags:
                if tag in sources:
                    hit = sources[tag]
                    default = (table_unit(hit.text) or hit.meta.currency_unit) if hit.is_table else ""
                    for _, value, unit, _ in figures(hit.text, default):
                        evidence.append((value, unit))
                    if default:
                        evidence.extend((v, u) for _, v, u, _ in figures(hit.text) if not u)
            for raw, value, unit, tolerance in claims:

                def matches(pair):
                    candidate, other = pair
                    if unit == "%" and other not in {"%", "ratio"}:
                        return False
                    if unit in UNITS and other not in UNITS:
                        return False
                    if not unit and other not in {"", "ratio", "元"}:
                        return False
                    return abs(value - candidate) <= tolerance

                calculated = any(map(matches, outputs))
                if not tags and not calculated:
                    missing.append(raw)
                elif not unknown and (calculated or any(map(matches, evidence))):
                    verified.append(raw)
                else:
                    wrong.append(raw)
        return CitationCheckResult(not (missing or wrong), wrong, missing, verified)
