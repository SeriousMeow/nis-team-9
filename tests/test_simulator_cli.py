import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from simulator.__main__ import main


def test_cli_checks_expected_output(
    ring_xml: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "schedule.xml"
    path.write_text(ring_xml, encoding="utf-8")

    assert main((str(path), "--input", "[[1,2],[4,8]]")) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "outputs": [[5, 10], [5, 10]],
        "expected": [[5, 10], [5, 10]],
        "match": True,
        "time_ticks": 4.0,
    }
    assert captured.err == ""


def test_cli_reports_output_mismatch(
    ring_xml: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schedule = ElementTree.fromstring(ring_xml)
    for block in schedule.findall("gpu/tb"):
        block.clear()
        block.attrib.update(id="0", send="-1", recv="-1", chan="0")
    path = tmp_path / "empty_schedule.xml"
    path.write_text(
        ElementTree.tostring(schedule, encoding="unicode"), encoding="utf-8"
    )

    assert main((str(path), "--input", "[[1,2],[4,8]]")) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["match"] is False
    assert result["outputs"] == [[1, 2], [4, 8]]


def test_cli_reports_validation_error(
    ring_xml: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "schedule.xml"
    path.write_text(ring_xml, encoding="utf-8")

    assert main((str(path), "--input", "[[1],[4,8]]")) == 1
    captured = capsys.readouterr()
    assert "expected 2 integer blocks" in captured.err
    assert captured.out == ""
