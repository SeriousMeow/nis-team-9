from pathlib import Path

import pytest


@pytest.fixture
def ring_xml() -> str:
    static = Path(__file__).parent / "static" / "common"
    return (static / "ring_allreduce_2.xml").read_text(encoding="utf-8")
