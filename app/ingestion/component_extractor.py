"""Detect component/price rows in structured elements and turn them into
`ComponentRecord`s with normalized names, aliases, categories and numeric prices.

Works for CSV/Excel/DB/API RECORD elements as well as TABLE elements coming
from PDFs, DOCX files or web pages, as long as a name column and a price
column can be identified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

from app.ingestion.categorizer import Category, categorize, parse_category
from app.ingestion.component_normalizer import normalize_component
from app.ingestion.loaders.base import Element, ElementType
from app.ingestion.price_parser import PriceRange, format_amount, parse_price

_NAME_COLUMNS = ("component", "component name", "name", "item", "product", "part", "part number", "part name", "title")
_PRICE_COLUMNS = ("approx. price", "approx price", "approximate price", "price", "unit price", "cost", "price (egp)")
_CATEGORY_COLUMNS = ("category", "type", "group")
_ALIAS_COLUMNS = ("aliases", "alias", "also known as", "aka")
_DESCRIPTION_COLUMNS = ("description", "details", "notes", "specs", "specification")
_USES_COLUMNS = ("typical_uses", "typical uses", "uses", "applications")
_CURRENCY_COLUMNS = ("currency",)
_SUPPLIER_COLUMNS = ("supplier", "vendor", "store", "shop")
_SPECS_COLUMNS = ("key specs", "specs", "specifications", "specification", "technical specs")
_PACKAGE_COLUMNS = ("package", "package type", "footprint")
_STOCK_COLUMNS = ("in stock", "stock qty", "stock quantity", "stock", "quantity", "qty")
_SKU_COLUMNS = ("sku", "item code", "product code")

LOW_STOCK_THRESHOLD = 5
_TOTAL_ROW_RE = re.compile(r"^(?:sub)?total\b", re.IGNORECASE)
_PLAIN_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _norm_col(col: str) -> str:
    return re.sub(r"[\s_]+", " ", col.strip().lower())


# Columns that mention "price"/"cost" but do not hold the selling price ("Price basis", "Stock EGP"…).
_NOT_PRICE_WORDS = ("basis", "source", "note", "value", "profit", "stock", "total", "margin")


def _find_column(columns: list[str], candidates: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str | None:
    normalized = {_norm_col(c): c for c in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    for cand in candidates:  # fuzzy: "price (approx.)", "component / part"
        for norm, original in normalized.items():
            if cand in norm and not any(word in norm for word in exclude):
                return original
    return None


def _parse_stock(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return max(0, int(float(value.replace(",", ""))))
    except ValueError:
        return None


def availability(stock: int | None) -> str | None:
    """'In stock' / 'Low stock' / 'Out of stock' from a stock count (None when unknown)."""
    if stock is None:
        return None
    if stock <= 0:
        return "Out of stock"
    return "Low stock" if stock <= LOW_STOCK_THRESHOLD else "In stock"


def _split_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in re.split(r"[;|\n]", value) if v.strip()]


@dataclass
class ComponentRecord:
    name: str
    normalized_name: str
    category: Category
    aliases: list[str]
    search_keys: str
    price: PriceRange | None
    description: str | None = None
    typical_uses: list[str] = field(default_factory=list)
    supplier: str | None = None
    sku: str | None = None
    specs: str | None = None
    package: str | None = None
    stock: int | None = None
    source_row: dict[str, str] = field(default_factory=dict)

    def chunk_text(self, country: str | None = None) -> str:
        """Natural-language text that is embedded and indexed for this component."""
        parts = [f"{self.name}.", f"Category: {self.category.value}."]
        if self.aliases:
            parts.append(f"Also known as: {', '.join(self.aliases[:12])}.")
        if self.price:
            where = f" in {country}" if country else ""
            if self.price.is_range:
                amount = f"{format_amount(self.price.min)} to {format_amount(self.price.max)}"
            else:
                amount = format_amount(self.price.min)
            currency = f" {self.price.currency}" if self.price.currency else ""
            parts.append(
                f'Approximate price{where}: {amount}{currency} per {self.price.unit} (listed as "{self.price.original}").'
            )
        if self.description:
            parts.append(f"Description: {self.description.rstrip('.')}.")
        if self.specs:
            parts.append(f"Key specs: {self.specs.rstrip('.')}.")
        if self.package:
            parts.append(f"Package: {self.package}.")
        if self.typical_uses:
            parts.append(f"Typical uses: {'; '.join(self.typical_uses)}.")
        if self.stock is not None:
            parts.append(f"Availability: {availability(self.stock)} ({self.stock} pcs).")
        if self.sku:
            parts.append(f"SKU: {self.sku}.")
        if self.supplier:
            parts.append(f"Supplier: {self.supplier}.")
        return " ".join(parts)

    def details(self) -> dict[str, Any]:
        """Optional catalog attributes (stored in components.metadata)."""
        out: dict[str, Any] = {"sku": self.sku, "specs": self.specs, "package": self.package}
        if self.stock is not None:
            out["stock"] = self.stock
            out["availability"] = availability(self.stock)
        return {k: v for k, v in out.items() if v not in (None, "")}

    def as_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "component": self.name,
            "normalized_name": self.normalized_name,
            "category": self.category.value,
            "aliases": self.aliases,
        }
        if self.price:
            meta.update(self.price.as_dict())
        if self.supplier:
            meta["supplier"] = self.supplier
        meta.update(self.details())
        return meta


class ComponentExtractor:
    def __init__(self, default_currency: str | None = "EGP") -> None:
        self.default_currency = default_currency

    def detect_columns(self, columns: list[str]) -> dict[str, str | None] | None:
        name_col = _find_column(columns, _NAME_COLUMNS)
        price_col = _find_column(columns, _PRICE_COLUMNS, exclude=_NOT_PRICE_WORDS)
        if not name_col or not price_col or name_col == price_col:
            return None
        return {
            "name": name_col,
            "price": price_col,
            "category": _find_column(columns, _CATEGORY_COLUMNS),
            "aliases": _find_column(columns, _ALIAS_COLUMNS),
            "description": _find_column(columns, _DESCRIPTION_COLUMNS),
            "uses": _find_column(columns, _USES_COLUMNS),
            "currency": _find_column(columns, _CURRENCY_COLUMNS),
            "supplier": _find_column(columns, _SUPPLIER_COLUMNS),
            "specs": _find_column(columns, _SPECS_COLUMNS),
            "package": _find_column(columns, _PACKAGE_COLUMNS),
            "stock": _find_column(columns, _STOCK_COLUMNS),
            "sku": _find_column(columns, _SKU_COLUMNS),
        }

    def from_row(
        self, row: dict[str, str], columns: dict[str, str | None], supplier: str | None = None
    ) -> ComponentRecord | None:
        name = (row.get(columns["name"] or "") or "").strip()
        price_text = (row.get(columns["price"] or "") or "").strip()
        if not name or _TOTAL_ROW_RE.match(name):
            return None

        def col(key: str) -> str | None:
            c = columns.get(key)
            value = row.get(c) if c else None
            return value.strip() if value else None

        currency_hint = col("currency")
        price = parse_price(price_text, default_currency=None)
        if price and price.currency is None:
            price = replace(price, currency=(currency_hint or self.default_currency))
        if price and price.currency and _PLAIN_NUMBER_RE.match(price_text):
            price = replace(price, original=f"{format_amount(price.min)} {price.currency}")  # "6" -> "6 EGP"

        description = col("description")
        specs = col("specs") if columns.get("specs") != columns.get("description") else None
        normalized = normalize_component(name, extra_aliases=_split_list(col("aliases")))
        category = parse_category(col("category")) or categorize(name, description)
        return ComponentRecord(
            name=normalized.name,
            normalized_name=normalized.normalized_name,
            category=category,
            aliases=normalized.aliases,
            search_keys=normalized.search_keys,
            price=price,
            description=description,
            typical_uses=_split_list(col("uses")),
            supplier=col("supplier") or supplier,
            sku=col("sku"),
            specs=specs,
            package=col("package"),
            stock=_parse_stock(col("stock")),
            source_row=dict(row),
        )

    def extract(self, elements: list[Element], supplier: str | None = None) -> dict[int, list[ComponentRecord]]:
        """Return {element_index: [ComponentRecord, ...]} for every component-bearing element."""
        found: dict[int, list[ComponentRecord]] = {}
        for idx, element in enumerate(elements):
            if element.type not in (ElementType.RECORD, ElementType.TABLE) or not element.rows:
                continue
            columns = self.detect_columns(list(element.rows[0].keys()))
            if not columns:
                continue
            records = [r for r in (self.from_row(row, columns, supplier) for row in element.rows) if r]
            if records:
                found[idx] = records
        return found
