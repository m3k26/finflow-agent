"""Golden facts use the ledger before rendering, in CNY millions."""

from dataclasses import dataclass
from math import sqrt

from .corpus_generator import COMPANIES, YEARS, ledger


@dataclass(frozen=True)
class Fact:
    document: str
    metric: str
    millions: int


def fact(i, year, key):
    annual, cash = ledger(i, year)
    suffix, values = ("md", annual) if key in annual else ("pdf", cash)
    return Fact(f"{COMPANIES[i][1]}-{year}.{suffix}", key, values[key])


@dataclass(frozen=True)
class Case:
    id: str
    query: str
    facts: tuple[Fact, ...]
    answer: float | tuple[int, ...]
    operation: str = ""


def cases():
    result = []

    def add(group, question, facts, operation="", answer=None):
        number = sum(c.id.startswith(group) for c in result) + 1
        values = tuple(f.millions for f in facts)
        result.append(
            Case(
                f"{group}{number:02}", question, tuple(facts), values if answer is None else answer, operation
            )
        )

    for i, (name, _, ticker, _, _) in enumerate(COMPANIES):
        for year, key in [
            (2023, "应收账款"),
            (2024, "合同负债"),
            (2025, "研发费用"),
            (2024, "Operating cash flow"),
        ]:
            add("A", f"{ticker} FY{year} {key} 实际值折合多少百万元？", [fact(i, year, key)])

        for key in ("营业收入", "Operating cash flow"):
            add("B", f"比较{name} FY2023 FY2024 FY2025 {key}", [fact(i, y, key) for y in YEARS])
        for key in ("归母净利润", "研发费用"):
            year = YEARS[i]
            names = "与".join(c[0] for c in COMPANIES)
            add("B", f"比较{names} FY{year} {key}", [fact(j, year, key) for j in range(3)])

        start, prev, end = [fact(i, y, "营业收入") for y in YEARS]
        add(
            "C",
            f"{name} FY2025 vs FY2024 营业收入同比增长率",
            [end, prev],
            "yoy_growth",
            end.millions / prev.millions - 1,
        )
        add(
            "C",
            f"{name} FY2023 vs FY2025 营业收入 CAGR",
            [start, end],
            "cagr",
            sqrt(end.millions / start.millions) - 1,
        )
        dupont = [fact(i, 2025, k) for k in ("归母净利润", "营业收入", "平均总资产", "平均净资产")]
        add(
            "C",
            f"{name} FY2025 归母净利润、营业收入、平均总资产与平均净资产计算杜邦 ROE",
            dupont,
            "dupont_roe",
            dupont[0].millions / dupont[-1].millions,
        )
        flows = [fact(i, 2024, k) for k in ("Operating cash flow", "Capital expenditure")]
        add(
            "C",
            f"{ticker} FY2024 Operating cash flow less Capital expenditure (FCF)",
            flows,
            "free_cash_flow",
            flows[0].millions - flows[1].millions,
        )
    return sorted(result, key=lambda c: c.id)
