"""The Excel loader / extractor features used by the store catalog, and the catalog file itself."""

from decimal import Decimal
from pathlib import Path

import openpyxl
import pytest

from app.ingestion.categorizer import Category, parse_category
from app.ingestion.cleaning import clean_document
from app.ingestion.component_extractor import ComponentExtractor, availability
from app.ingestion.loaders.excel import ExcelLoader
from tests.conftest import STORE_CATALOG


def _workbook(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def _records(path: Path, **options):
    doc = clean_document(ExcelLoader().load(path, **options))
    return doc, [r for recs in ComponentExtractor().extract(doc.elements).values() for r in recs]


def test_excel_header_row_below_title_banner(tmp_path: Path):
    path = _workbook(
        tmp_path / "prices.xlsx",
        {
            "Prices": [
                ["My Store | price list"],
                ["Updated today", None, None, "Markup", 0.15],
                [],
                ["#", "Component", "Quantity", "Unit EGP", "Price basis", "Selling price EGP"],
                [1, "NE555P", 110, 5, "Estimate", 6],
                [2, "LM393", 15, 8, "Estimate", 9],
                [None, "TOTAL", 125, None, None, None],
            ]
        },
    )
    _, recs = _records(path)
    assert [r.name for r in recs] == ["NE555P", "LM393"]  # TOTAL row skipped
    assert recs[0].price.min == Decimal("6")  # selling price, not "Price basis"
    assert recs[0].price.original == "6 EGP"
    assert recs[0].stock == 110


def test_catalog_sheet_is_the_only_sheet_ingested(tmp_path: Path):
    path = _workbook(
        tmp_path / "store.xlsx",
        {
            "Inventory & Profit": [["Component", "Unit cost", "Est. profit"], ["NE555P", 5, 1]],
            "Catalog": [
                ["SKU", "Component", "Category", "Price (EGP)", "In stock", "Key specs", "Package", "Description"],
                ["S-1", "NE555P Timer IC", "Timer", 6, 3, "4.5–16 V", "DIP-8", "Timer IC."],
            ],
        },
    )
    doc, recs = _records(path)
    assert doc.metadata["sheets"] == ["Catalog"]
    assert "profit" not in doc.text.lower() and "cost" not in doc.text.lower()
    (rec,) = recs
    assert (rec.sku, rec.specs, rec.package, rec.stock) == ("S-1", "4.5–16 V", "DIP-8", 3)
    text = rec.chunk_text("Egypt")
    assert "Key specs: 4.5–16 V." in text and "Availability: Low stock (3 pcs)." in text and "SKU: S-1." in text
    assert rec.details() == {"sku": "S-1", "specs": "4.5–16 V", "package": "DIP-8", "stock": 3, "availability": "Low stock"}
    # An explicit sheet_name still reads any sheet.
    other, _ = _records(path, sheet_name="Inventory & Profit")
    assert other.metadata["sheets"] == ["Inventory & Profit"]


def test_availability_thresholds():
    assert [availability(n) for n in (None, 0, 1, 5, 6)] == [None, "Out of stock", "Low stock", "Low stock", "In stock"]


@pytest.fixture(scope="module")
def catalog_records():
    if not STORE_CATALOG.exists():
        pytest.skip("store catalog not present")
    doc, recs = _records(STORE_CATALOG)
    assert doc.metadata["sheets"] == ["Catalog"]
    return recs


def test_store_catalog_is_complete_and_priced(catalog_records):
    assert len(catalog_records) == 113
    assert len({r.normalized_name for r in catalog_records}) == len(catalog_records)
    for rec in catalog_records:
        assert rec.price is not None and rec.price.currency == "EGP" and rec.price.min == rec.price.max > 0, rec.name
        assert rec.stock is not None and rec.stock > 0, rec.name
        assert rec.sku and rec.sku.startswith("IEEE-"), rec.name
        assert rec.description and rec.specs and rec.package and rec.typical_uses, rec.name
        assert parse_category(rec.category.value) is rec.category and rec.category is not Category.OTHER, rec.name


@pytest.mark.parametrize(
    ("name", "price", "stock"),
    [
        ("NE555P Timer IC", "6", 110),
        ("ATmega32 Microcontroller", "173", 5),
        ("Color Sensor Module (TCS3200)", "305", 3),
        ("Capacitor 100nF", "1.15", 56),
        ("Resistor 200kΩ", "0.57", 204),
        ("Electrolytic Capacitor 100μF 50V", "1.73", 80),
    ],
)
def test_store_catalog_prices_are_the_selling_prices(catalog_records, name, price, stock):
    rec = next(r for r in catalog_records if r.name == name)
    assert rec.price.min == Decimal(price) and rec.stock == stock
