"""Synthetic consolidated statements. Ledger values are integer CNY millions."""

from reportlab.pdfgen.canvas import Canvas

COMPANIES = (
    ("星云算力", "NebulaCompute", "688901.SH", "云计算与服务器", (8200, 10500, 14600)),
    ("远航新能", "VoyageEnergy", "300812.SZ", "储能电池系统", (6300, 5900, 7400)),
    ("凌霄智造", "ApexRobotics", "09981.HK", "工业机器人", (3100, 3800, 4550)),
)
YEARS = (2023, 2024, 2025)
HEADER = "| Item | Actual | Budget | Note |"


def ledger(company, year):
    t = year - 2023
    revenue = COMPANIES[company][-1][t]
    profit = revenue * (125 - company * 21 + t * 7) // 1000
    research = revenue * (9 + company + t) // 100
    gross = profit + research + revenue // 10
    assets = revenue * (13 + company) // 10
    equity = assets * (54 + t - company) // 100
    previous = COMPANIES[company][-1][t - 1] if t else revenue * 9 // 10
    opening_assets = previous * (13 + company) // 10
    opening_equity = opening_assets * (53 + t - company) // 100
    depreciation = revenue // 23
    receivables = revenue // (6 + company)
    inventory = revenue // 8
    contracts = revenue // 11
    tax = profit // 4
    sales = revenue // 24
    interest = revenue // 120
    admin = gross - profit - research - tax - sales - interest
    annual = {
        "营业收入": revenue,
        "营业成本": revenue - gross,
        "毛利润": gross,
        "销售费用": sales,
        "管理费用": admin,
        "财务费用": interest,
        "利润总额": profit + tax,
        "所得税费用": tax,
        "折旧摊销": depreciation,
        "流动资产": assets // 2,
        "存货": inventory,
        "货币资金": assets // 7,
        "固定资产": assets // 3,
        "无形资产": assets // 12,
        "资产总计": assets,
        "短期借款": assets // 9,
        "长期借款": assets // 8,
        "应付账款": assets // 10,
        "负债合计": assets - equity,
        "股东权益": equity,
        "平均总资产": (assets + opening_assets) // 2,
        "平均净资产": (equity + opening_equity) // 2,
        "应收账款": receivables,
        "合同负债": contracts,
        "研发费用": research,
        "归母净利润": profit,
    }
    operating = profit + depreciation - inventory // 10
    capex = revenue * (8 + company) // 100
    receipts = revenue - receivables // 10
    payroll = revenue // 9
    suppliers = receipts - payroll - tax - operating
    investing = 30 - capex
    change = assets // 7 - opening_assets // 7
    financing = change - operating - investing
    borrowing = financing + profit // 3 + interest
    cash = {
        "Customer receipts": receipts,
        "Supplier payments": suppliers,
        "Staff payments": payroll,
        "Tax paid": tax,
        "Total operating payments": receipts - operating,
        "Disposal proceeds": 20,
        "Investment income": 10,
        "Investment receipts": 30,
        "Equipment purchases": capex - 25,
        "Software purchases": 25,
        "Net investing flows": investing,
        "Loan proceeds": 300 + max(0, borrowing),
        "Principal repaid": 300 + max(0, -borrowing),
        "Interest paid": interest,
        "Dividends paid": profit // 3,
        "Net financing flows": financing,
        "Exchange effect": 0,
        "Net cash increase": change,
        "Opening cash": assets // 7 - change,
        "Closing cash": assets // 7,
        "Net income": profit,
        "Depreciation": depreciation,
        "Working capital use": inventory // 10,
        "Capital expenditure": capex,
        "Operating cash flow": operating,
        "Noncash leases": revenue // 120,
    }
    return annual, cash


def rows(values, scale):
    for i, (name, value) in enumerate(values.items(), 1):
        yield f"| {name} | {value * scale} | {round(value * 0.96) * scale} | N{i:02} |"


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for i, (name, alias, ticker, sector, _) in enumerate(COMPANIES):
        for year in YEARS:
            annual, cash = ledger(i, year)
            stem = f"{alias}-{year}"
            unit, scale = ("万元", 100) if year == 2024 else ("百万元", 1)
            md = directory / f"{stem}.md"
            lines = [
                f"# {name} ({alias}) FY{year} 合并年报摘要",
                f"主营业务为{sector}。报告期截至十二月三十一日，按企业会计准则编制。",
                f"## {name} {ticker} FY{year} 合并损益与资产负债摘要",
                "Actual 为本期实际数，Budget 为年初预算，Note 为附注索引。",
                f"单位：人民币{unit}",
                HEADER,
                "| --- | --- | --- | --- |",
                *rows(annual, scale),
                "附注 N01：营业收入已抵销集团内部交易。N21、N22 采用期初期末算术平均值。",
                "附注 N25：研发费用不含资本化支出。N26：本期无少数股东损益。",
            ]
            md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
            pdf = directory / f"{stem}.pdf"
            canvas = Canvas(str(pdf), invariant=1, pagesize=(612, 792))
            data = list(rows(cash, 1))
            for page in range(2):
                canvas.setFont("Courier", 11)
                title = f"{alias} {ticker} FY{year} Consolidated cash flows"
                content = [title, "Unit: CNY million", HEADER, *data[page * 13 : (page + 1) * 13]]
                if page:
                    content.append("N24: Capital expenditure excludes noncash leases.")
                for j, line in enumerate(content):
                    canvas.drawString(48, 738 - j * 36, line)
                canvas.showPage()
            canvas.save()
            for path in (md, pdf):
                yield path, dict(company=name, ticker=ticker, fiscal_period=f"FY{year}", doc_id=path.name)
