import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from bson import json_util

from scripts.convert_mongodb_export import convert_json_export
from tests.test_mongodb_export import _booking_document


@pytest.mark.parametrize("as_array", [True, False])
def test_converts_local_compass_json_without_exporting_private_fields(
    tmp_path: Path,
    as_array: bool,
) -> None:
    source = tmp_path / "railpayrequests.json"
    output = tmp_path / "booking_history.csv"
    document = _booking_document()
    document["RBTktres"]["journeyDate"] = datetime(2026, 12, 10, tzinfo=timezone.utc)
    document["RBTktres"]["bookingDate"] = datetime(2026, 11, 1, tzinfo=timezone.utc)

    if as_array:
        source.write_text(json_util.dumps([document]), encoding="utf-8")
    else:
        source.write_text(json_util.dumps(document) + "\n", encoding="utf-8")

    summary = convert_json_export(source, output, b"private-test-secret" * 2)

    assert summary == {
        "documents_checked": 1,
        "rows_exported": 1,
        "rows_skipped": 0,
    }
    csv_contents = output.read_text(encoding="utf-8")
    assert "booking_group_id" in csv_contents
    assert "outcome_confirmed" in csv_contents
    assert "journey_date" in csv_contents
    assert "Private Name" not in csv_contents
    assert "private-upn" not in csv_contents
    assert "private-mongo-id" not in csv_contents


def test_refuses_to_convert_empty_export(tmp_path: Path) -> None:
    source = tmp_path / "empty.json"
    source.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        convert_json_export(
            source,
            tmp_path / "booking_history.csv",
            b"private-test-secret" * 2,
        )
