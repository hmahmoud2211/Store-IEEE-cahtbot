from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.ingestion.loaders.base import (
    BaseDocumentLoader,
    Element,
    ElementType,
    LoadedDocument,
    LoaderError,
    records_to_elements,
)

# A workbook with a sheet of this name is a store catalog: only that sheet is
# ingested by default, so internal sheets (cost, profit, notes) stay out of the
# knowledge base. Pass sheet_name explicitly to override.
CATALOG_SHEET = "catalog"
_HEADER_SCAN_ROWS = 20


def _is_number(value: str) -> bool:
    try:
        float(value.replace(",", ""))
        return True
    except ValueError:
        return False


def _header_row(df: pd.DataFrame) -> int | None:
    """Index of the header row: the first row (of the first few) that spans most columns with text labels.

    Skips title banners and subtitle lines above the real table header.
    """
    head = df.head(_HEADER_SCAN_ROWS)
    filled = [[str(v).strip() for v in row if str(v).strip()] for row in head.itertuples(index=False)]
    widest = max((len(cells) for cells in filled), default=0)
    if widest == 0:
        return None
    needed = max(2, math.ceil(widest * 0.6)) if widest > 1 else 1
    for i, cells in enumerate(filled):
        if len(cells) >= needed and sum(not _is_number(c) for c in cells) >= len(cells) / 2:
            return i
    return None


def _frame_with_header(raw: pd.DataFrame) -> pd.DataFrame:
    idx = _header_row(raw)
    if idx is None:
        return pd.DataFrame()
    header = [str(v).strip() for v in raw.iloc[idx]]
    body = raw.iloc[idx + 1 :]
    keep = [i for i, h in enumerate(header) if h and not h.lower().startswith("unnamed")]
    names: list[str] = []
    for i in keep:  # de-duplicate repeated header labels
        name, n = header[i], 2
        while name in names:
            name, n = f"{header[i]} ({n})", n + 1
        names.append(name)
    df = body.iloc[:, keep]
    df.columns = names
    return df[df.apply(lambda r: any(str(v).strip() for v in r), axis=1)]


class ExcelLoader(BaseDocumentLoader):
    """Every sheet becomes a section (heading) followed by one RECORD per row.

    The header row is detected automatically (title rows above it are skipped).
    If the workbook has a sheet named "Catalog", only that sheet is loaded unless
    `sheet_name` is given.
    """

    source_type = "excel"
    supported_extensions = (".xlsx", ".xlsm", ".xls")

    def load(self, source: Any, **options: Any) -> LoadedDocument:
        path, raw = self._read_file(source)
        sheet_name = options.get("sheet_name")
        try:
            if sheet_name is None:
                with pd.ExcelFile(path) as book:
                    sheet_name = next((s for s in book.sheet_names if s.strip().lower() == CATALOG_SHEET), None)
            sheets = pd.read_excel(path, sheet_name=sheet_name, header=None, dtype=str, keep_default_na=False)
        except Exception as exc:
            raise LoaderError(f"Could not parse Excel file {path.name}: {exc}") from exc
        if isinstance(sheets, pd.DataFrame):
            sheets = {sheet_name or "Sheet1": sheets}

        elements: list[Element] = []
        row_offset = 0
        for name, raw_df in sheets.items():
            df = _frame_with_header(raw_df)
            if df.empty:
                continue
            elements.append(Element(type=ElementType.HEADING, text=str(name), level=1))
            elements.extend(
                records_to_elements(df.to_dict(orient="records"), section=str(name), start_index=row_offset)
            )
            row_offset += len(df)

        return LoadedDocument(
            title=options.get("title") or path.stem.replace("_", " ").title(),
            source_type=self.source_type,
            source_name=path.name,
            file_path=str(path),
            raw_content=raw,
            elements=elements,
            metadata={"file_name": path.name, "sheets": [str(s) for s in sheets]},
        )
