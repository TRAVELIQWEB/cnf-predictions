import argparse
import csv
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

import ijson
from bson import json_util
from dotenv import load_dotenv

from scripts.export_mongodb import (
    CSV_COLUMNS,
    PROJECT_ROOT,
    SkipRecord,
    document_to_csv_row,
    merge_rows_into_csv,
)


LOGGER = logging.getLogger("convert_mongodb_export")


def _read_extended_json_documents(source_path: Path) -> Iterator[dict[str, Any]]:
    with source_path.open("rb") as source_file:
        first_byte = b""
        while not first_byte:
            first_byte = source_file.read(1)
            if not first_byte:
                return
            if first_byte in b" \t\r\n":
                first_byte = b""
        source_file.seek(0)

        if first_byte == b"[":
            for document in ijson.items(source_file, "item"):
                parsed = json_util.loads(json_util.dumps(document))
                if isinstance(parsed, dict):
                    yield parsed
            return

        for line_number, raw_line in enumerate(source_file, start=1):
            if not raw_line.strip():
                continue
            try:
                document = json_util.loads(raw_line)
            except ValueError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}; export the collection as JSON."
                ) from error
            if not isinstance(document, dict):
                raise ValueError(f"Expected a JSON document on line {line_number}.")
            yield document


def convert_json_export(
    source_path: Path,
    output_path: Path,
    id_secret: bytes,
    *,
    overwrite: bool = False,
    append: bool = False,
    rolling_days: int | None = None,
) -> dict[str, int]:
    if not source_path.is_file():
        raise FileNotFoundError(f"Export file not found: {source_path}")
    if source_path.stat().st_size == 0:
        raise ValueError(f"Export file is empty: {source_path}")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("JSON source and CSV output must be different files")
    if overwrite and append:
        raise ValueError("Use either --overwrite or --append, not both")
    if output_path.exists() and not overwrite and not append:
        raise FileExistsError(
            f"{output_path} already exists. Use --overwrite to replace or --append to merge."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = {"documents_checked": 0, "rows_exported": 0, "rows_skipped": 0}

    if append:
        exported_rows: list[dict[str, Any]] = []
        for document in _read_extended_json_documents(source_path):
            counters["documents_checked"] += 1
            try:
                row = document_to_csv_row(document, id_secret)
            except SkipRecord:
                counters["rows_skipped"] += 1
                continue
            exported_rows.append(row)
            counters["rows_exported"] += 1

        if counters["rows_exported"] == 0 and not output_path.is_file():
            raise RuntimeError(
                "No eligible labeled bookings were found. Check that the JSON export "
                "contains RBTktres and a chart-prepared PnrStatus or LastStatus."
            )
        merge_stats = merge_rows_into_csv(
            exported_rows,
            output_path,
            rolling_days=rolling_days,
        )
        counters.update(merge_stats)
        return counters

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            delete=False,
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            for document in _read_extended_json_documents(source_path):
                counters["documents_checked"] += 1
                try:
                    row = document_to_csv_row(document, id_secret)
                except SkipRecord:
                    counters["rows_skipped"] += 1
                    continue
                writer.writerow(row)
                counters["rows_exported"] += 1

        if counters["rows_exported"] == 0:
            raise RuntimeError(
                "No eligible labeled bookings were found. Check that the JSON export "
                "contains RBTktres and a chart-prepared PnrStatus or LastStatus."
            )
        temporary_path.replace(output_path)
        temporary_path = None
        return counters
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a local MongoDB Compass JSON export into a "
            "privacy-minimized model training CSV."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the local JSON or NDJSON collection export",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "booking_history.csv",
        help="Destination training CSV",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the destination CSV if it already exists",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge newly converted bookings into an existing CSV",
    )
    parser.add_argument(
        "--rolling-days",
        type=int,
        help="When used with --append, retain only the most recent N journey days",
    )
    args = parser.parse_args()

    local_env_file = PROJECT_ROOT / ".env"
    if local_env_file.is_file():
        load_dotenv(local_env_file, override=False)
    secret = os.getenv("BOOKING_ID_HMAC_SECRET", "")
    if len(secret) < 32:
        raise SystemExit(
            "Set BOOKING_ID_HMAC_SECRET in the local .env file to the same "
            "private random secret used for other exports."
        )

    summary = convert_json_export(
        args.input,
        args.output,
        secret.encode("utf-8"),
        overwrite=args.overwrite,
        append=args.append,
        rolling_days=args.rolling_days,
    )
    LOGGER.info("Training CSV saved to %s", args.output.resolve())
    LOGGER.info("Conversion summary: %s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
