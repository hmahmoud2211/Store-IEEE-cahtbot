#!/usr/bin/env python
"""Seed the knowledge base with the IEEE Store component catalog.

    Catalog sheet → parse component → normalize name → aliases → category
    → price → store structured component (+ specs, package, stock) → natural-language chunk
    → embedding → pgvector

Only the workbook's "Catalog" sheet is ingested; the internal sheets (cost, profit,
summary, review notes) never reach the knowledge base. Re-running after editing the
workbook replaces the previous version. The retired 32-row demo price list
(hardware_components.csv) is removed if it is still in the database.

Usage:
    python scripts/ingest_initial_data.py [--file data/IEEE_Store_Catalog.xlsx] [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.container import AppContainer  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.repositories.components import ComponentQuery, ComponentRepository  # noqa: E402
from app.db.repositories.documents import DocumentRepository  # noqa: E402
from app.db.session import session_scope  # noqa: E402
from app.ingestion.pipeline import IngestionOptions  # noqa: E402
from app.ingestion.price_parser import format_amount  # noqa: E402

CATALOG = ROOT / "data" / "IEEE_Store_Catalog.xlsx"
LEGACY_SEED = "hardware_components.csv"  # retired demo price list


def remove_legacy_seed(container: AppContainer) -> None:
    with session_scope(container.session_factory) as session:
        legacy = DocumentRepository(session).get_by_source("csv", LEGACY_SEED)
        legacy_id = legacy.id if legacy else None
    if legacy_id is not None:
        container.documents.delete(legacy_id)  # chunks, prices and orphaned components go with it
        print(f"Removed the retired demo price list ({LEGACY_SEED}, document {legacy_id}).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(CATALOG))
    parser.add_argument("--force", action="store_true", help="Re-ingest even if the file hash is unchanged")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    container = AppContainer(settings)

    print(f"Embedding model: {container.embedder.model_name} ({container.embedder.dimension}-d)")
    remove_legacy_seed(container)
    result = container.ingestion.ingest(
        args.file,
        IngestionOptions(
            source_type="excel",
            title="IEEE Store Component Catalog",
            metadata={
                "country": "Egypt",
                "currency": "EGP",
                "store": "IEEE Store",
                "tags": ["price-list", "catalog"],
                "date": "2026-11-28",
            },
            force=args.force,
            loader_options={"sheet_name": "Catalog"},
        ),
    )
    print(f"\nStatus: {result.status}  document_id={result.document_id}  job_id={result.job_id}")
    if result.message:
        print(f"Message: {result.message}")
    if result.status == "failed":
        return 1
    print(f"Chunks created: {result.chunks_created}   Components upserted: {result.components_upserted}")

    with session_scope(container.session_factory) as session:
        rows, _ = ComponentRepository(session).search(ComponentQuery(limit=500))
        print(f"\n{'Component':50} {'Category':24} {'Price':>12} {'Stock':>6}  Aliases")
        print("-" * 130)
        for c in sorted(rows, key=lambda c: (c.category, c.name)):
            price = (
                f"{format_amount(c.price_min)}–{format_amount(c.price_max)}"
                if c.price_min != c.price_max
                else format_amount(c.price_min)
            )
            stock = (c.meta or {}).get("stock", "")
            print(
                f"{c.name[:50]:50} {c.category:24} {price + ' ' + (c.currency or ''):>12} {stock!s:>6}  "
                f"{', '.join(c.aliases[:3])}"
            )
    container.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
