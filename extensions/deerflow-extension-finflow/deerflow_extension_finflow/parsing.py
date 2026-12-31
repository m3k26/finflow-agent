"""Parse report pages and preserve table structure across page boundaries."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .domain import ChildChunk, DocumentMeta, ParentChunk

UNIT = r"亿元|百万元|万元|元|billion|million|thousand"
PERIOD = r"(?<!\d)(?:(?:FY)?(?:19|20)\d{2}(?:Q[1-4]|H[12])?|H[12])(?!\d)"
UNIT_LABEL = r"(?:单位|units?)\s*[:：]?\s*(?:人民币|RMB|CNY|USD)?\s*(" + UNIT + r")"


def table_unit(text):
    labels = re.findall(UNIT_LABEL, text, re.I)
    return labels[-1].lower() if labels else ""


@dataclass
class Report:
    meta: DocumentMeta
    pages: list[str]


class FinancialDocumentParser:
    def parse(self, path, **metadata):
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            pages = [page.extract_text(extraction_mode="layout") for page in PdfReader(path).pages]
        elif path.suffix.lower() in {".md", ".txt"}:
            pages = path.read_text(encoding="utf-8").split("\f")
        else:
            raise ValueError("Expected .md, .txt or .pdf")
        return self.parse_text("\f".join(pages), **metadata)

    def parse_text(self, text: str, **metadata):
        if not text.strip():
            raise ValueError("No extractable report text")
        header = text.strip()[:2000]

        def find(pattern):
            match = re.search(pattern, header, re.I | re.M)
            return match[1].strip() if match else ""

        company = find(r"(?:company|公司名称|公司)\s*[:：]\s*([^|,，\n(（]+)")
        if not company:
            company = re.split(r"[(（|]|(?:FY)?20\d\d|Annual Report|年报", header.splitlines()[0].strip("# "))[
                0
            ].strip()
        ticker = (
            find(r"(\d{5,6}\.[A-Z]{2})")
            or find(r"(?:ticker|股票代码)\s*[:：]\s*([A-Z0-9.]+)")
            or find(r"[(（]([A-Z]{1,5})[)）]")
        )
        if not ticker:
            symbol = re.search(r"\b([A-Z]{2,5})\b(?=\s+(?:FY|20|Annual))", header.splitlines()[0])
            ticker = symbol[1] if symbol else ""
        fields = dict(
            company=company,
            ticker=ticker.upper(),
            fiscal_period=find(r"(?:fiscal_period|fiscal period|报告期)\s*[:：]\s*(" + PERIOD + ")").upper()
            or find(f"({PERIOD})").upper(),
            currency_unit=find(UNIT_LABEL) or find(r"(亿元|百万元|万元|million|billion|thousand)"),
            doc_id=find(r"^doc_id\s*[:：]\s*(\S+)"),
        )
        fields.update(metadata)
        if not fields["doc_id"]:
            fields["doc_id"] = hashlib.sha256((str(fields) + text).encode("utf-8")).hexdigest()[:16]
        if not re.fullmatch(r"[\w.-]+", fields["doc_id"]):
            raise ValueError("Invalid doc_id")
        return Report(DocumentMeta(**fields), text.split("\f"))


def _columns(line):
    if "|" in line:
        return [s.strip() for s in line.strip("|").split("|")]
    cells = re.split(r"\t+| {2,}", line)
    if len(cells) == 1:
        cells = re.split(r"\s+(?=(?:FY)?[\d(+$-])", line)
    return cells


def _separator(cells):
    return all(re.fullmatch(r":?-+:?", c) for c in cells)


def _row(line, width):
    cells = _columns(line)
    return len(cells) == width and ("|" in line or any(re.search(r"\d", c) for c in cells[1:]))


def _markdown(line):
    return line if "|" in line else "| " + " | ".join(_columns(line)) + " |"


class ParentChildChunker:
    def __init__(self, rows_per_child=6, child_chars=480):
        if min(rows_per_child, child_chars) < 1:
            raise ValueError("Chunk sizes must be positive")
        self.rows_per_child = rows_per_child
        self.child_chars = child_chars

    def chunk(self, report: Report):
        parents, children = [], []
        doc = report.meta.doc_id

        def add(lines, prefix="", table=False):
            pid = f"{doc}-P{len(parents)}"

            def body(group):
                return prefix + "\n".join(_markdown(s) if table else s for _, s in group)

            parents.append(ParentChunk(pid, doc, body(lines), lines[0][0], lines[-1][0], table))
            step = self.rows_per_child if table else 1
            for offset in range(0, len(lines), step):
                group = lines[offset : offset + step]
                content = body(group)
                size = len(content) if table else self.child_chars
                for start in range(0, len(content), size):
                    children.append(
                        ChildChunk(
                            f"FIN-{doc}-C{len(children)}", pid, content[start : start + size], group[0][0], group[-1][0]
                        )
                    )

        lines = [(p, s.strip()) for p, page in enumerate(report.pages, 1) for s in page.splitlines() if s.strip()]
        pending = []
        i = 0
        while i < len(lines):
            page, line = lines[i]
            header = _columns(line)
            width = len(header)
            following = lines[i + 1][1] if i + 1 < len(lines) else ""
            sep = _separator(_columns(following))
            # A heading such as "Table 1" can have the same field count as the header.
            if (
                width < 2
                or ("|" in line) != ("|" in following)
                or not (sep or _row(following, width))
                or re.match(r"(?:#|(?:table|表)\s*\d|(?:单位|units?)\s*[:：])", line, re.I)
            ):
                pending.append(lines[i])
                i += 1
                continue
            context = [s for _, s in pending[-3:]]
            if pending:
                titles = [s for _, s in pending if s.startswith("#")]
                if titles and titles[-1] not in context:
                    context.insert(0, titles[-1])
                add(pending)
                pending = []
            if report.meta.currency_unit and not table_unit("\n".join(context)):
                context.append("单位：" + report.meta.currency_unit)
            separator = following if sep and "|" in following else "| " + " | ".join(["---"] * width) + " |"
            prefix = "\n".join([*context, _markdown(line), separator]) + "\n"
            i += 1 + int(sep)
            rows = []
            while i < len(lines):
                p, s = lines[i]
                if p > page and (
                    s in context
                    or _columns(s) == header
                    or _separator(_columns(s))
                    or re.fullmatch(r"Page \d+", s, re.I)
                ):
                    i += 1
                    continue
                if not _row(s, width):
                    break
                rows.append((p, s))
                i += 1
            if rows:
                add(rows, prefix, True)
            else:
                pending.append((page, line))
        if pending:
            add(pending)
        return parents, children


class NaiveFixedWindowChunker:
    def __init__(self, window_size=320):
        if window_size < 1:
            raise ValueError("Window must be positive")
        self.window_size = window_size

    def chunk(self, report):
        parents, children = [], []
        doc = report.meta.doc_id
        text = "\f".join(report.pages)
        page = 1
        for i in range(0, len(text), self.window_size):
            part = text[i : i + self.window_size]
            end = page + part.count("\f")
            pid = f"{doc}-P{len(parents)}"
            parents.append(ParentChunk(pid, doc, part, page, end))
            children.append(ChildChunk(f"FIN-{doc}-C{len(children)}", pid, part, page, end))
            page = end
        return parents, children
