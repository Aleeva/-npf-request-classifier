
import json

import pytest

from pipeline.validate import (
    validate_release,
    ARTIFACTS_DIR,
)


@pytest.mark.parametrize(
    "version, expected",
    [
        ("v1", False),
        ("v2", False),
        ("v3", True),
    ]
)
def test_quality_gate(version, expected):

    result = validate_release(version)

    assert result is expected

    report_path = (
        ARTIFACTS_DIR / f"quality_gate_{version}.json"
    )

    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)

    assert report["lineage_valid"] is True

    assert report["status"] == (
        "PASS" if expected else "FAIL"
    )


def test_quality_gate_exit_code(monkeypatch):

    from pipeline.validate import main

    monkeypatch.setattr(
        "sys.argv",
        ["validate", "--version", "v2"]
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 1
