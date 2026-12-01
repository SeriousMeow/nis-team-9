from pathlib import Path

import pytest

from simulator import SimulationError
from simulator.schedule import ScheduleParseError, Step, parse_schedule


@pytest.fixture
def ring_xml() -> str:
    fixture = (
        Path(__file__).parent / "static" / Path(__file__).stem / "ring_allreduce_2.xml"
    )
    return fixture.read_text(encoding="utf-8")


def test_parses_saved_ring_schedule(ring_xml: str) -> None:
    schedule = parse_schedule(ring_xml)
    assert (schedule.name, schedule.protocol, schedule.collective) == (
        "ring_allreduce_2",
        "Simple",
        "allreduce",
    )
    assert schedule.inplace is True
    assert (schedule.gpu_count, schedule.channel_count, schedule.chunks_per_loop) == (
        2,
        1,
        2,
    )
    assert tuple(gpu.rank for gpu in schedule.gpus) == (0, 1)
    gpu = schedule.gpus[0]
    assert (gpu.input_size, gpu.output_size, gpu.scratch_size) == (2, 0, 0)
    (block,) = gpu.blocks
    assert (block.id, block.send, block.recv, block.channel) == (0, 1, 1, 0)
    assert tuple(step.kind for step in block.steps) == ("s", "rrc", "s", "r")
    assert block.steps[1] == Step(1, "rrc", "i", 1, "i", 1, 1, -1, -1, False)


def test_preserves_offsets_and_dependencies_for_later_validation(ring_xml: str) -> None:
    xml = ring_xml.replace('srcoff="0"', 'srcoff="100"', 1)
    xml = xml.replace(
        'depid="-1" deps="-1" hasdep="0"', 'depid="3" deps="7" hasdep="1"', 1
    )
    step = parse_schedule(xml).gpus[0].blocks[0].steps[0]
    assert step.src_offset == 100
    assert (step.dependency_block, step.dependency_step, step.has_dependency) == (
        3,
        7,
        True,
    )


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("</algo>", "", "Invalid XML"),
        ("algo", "schedule", "Expected <algo>"),
        (' cnt="1"', "", "missing attribute 'cnt'"),
        ('chan="0"', 'chan="x"', "attribute 'chan' must be an integer"),
        ('inplace="1"', 'inplace="2"', "attribute 'inplace' must be 0 or 1"),
        ("<step ", "<instruction ", "Unexpected <instruction>"),
    ],
)
def test_rejects_malformed_schedule(
    ring_xml: str, before: str, after: str, message: str
) -> None:
    xml = ring_xml.replace(before, after)
    with pytest.raises(ScheduleParseError, match=message) as error:
        parse_schedule(xml)
    assert isinstance(error.value, SimulationError)
