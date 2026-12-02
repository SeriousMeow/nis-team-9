import pytest

from simulator import SimulationError
from simulator.schedule import parse_schedule
from simulator.validation import validate_schedule


def test_rejects_input_buffer_with_wrong_size(ring_xml: str) -> None:
    schedule = parse_schedule(ring_xml)
    with pytest.raises(SimulationError, match="GPU 0: expected 2 integer blocks"):
        validate_schedule(schedule, [[1], [4, 8]])


def test_rejects_step_outside_buffer(ring_xml: str) -> None:
    schedule = parse_schedule(ring_xml.replace('srcoff="0"', 'srcoff="100"', 1))
    with pytest.raises(SimulationError, match="invalid or unsupported buffer range"):
        validate_schedule(schedule, [[1, 2], [4, 8]])


def test_accepts_valid_schedule(ring_xml: str) -> None:
    validate_schedule(parse_schedule(ring_xml), [[1, 2], [4, 8]])


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ('coll="allreduce"', 'coll="alltoall"', "Expected an in-place AllReduce"),
        ('inplace="1"', 'inplace="0"', "Expected an in-place AllReduce"),
        ('ngpus="2"', 'ngpus="3"', "GPU IDs must match"),
        ('<gpu id="0"', '<gpu id="1"', "GPU IDs must match"),
        ('o_chunks="0"', 'o_chunks="-1"', "negative buffer size"),
        ('s_chunks="0"', 's_chunks="-1"', "negative buffer size"),
        ('chan="0"', 'chan="1"', "invalid channel"),
        ('<step s="0"', '<step s="9"', "step indices must follow XML order"),
        ('type="s"', 'type="unknown"', "unsupported instruction 'unknown'"),
        ('depid="-1"', 'depid="0"', "invalid dependency"),
        ('deps="-1"', 'deps="0"', "invalid dependency"),
        ('depid="-1" deps="-1"', 'depid="99" deps="0"', "invalid dependency"),
        ('depid="-1" deps="-1"', 'depid="0" deps="99"', "invalid dependency"),
        ('send="1"', 'send="0"', "invalid peer 0"),
        ('recv="1"', 'recv="2"', "invalid peer 2"),
        ('srcbuf="i"', 'srcbuf="x"', "unsupported buffer range"),
        ('srcoff="0"', 'srcoff="-1"', "unsupported buffer range"),
        ('cnt="1"', 'cnt="0"', "unsupported buffer range"),
    ],
)
def test_rejects_unsupported_schedule(
    ring_xml: str, before: str, after: str, message: str
) -> None:
    schedule = parse_schedule(ring_xml.replace(before, after, 1))
    with pytest.raises(SimulationError, match=message):
        validate_schedule(schedule, [[1, 2], [4, 8]])


def test_rejects_duplicate_thread_block(ring_xml: str) -> None:
    from dataclasses import replace

    schedule = parse_schedule(ring_xml)
    gpu, *other_gpus = schedule.gpus
    duplicate_gpu = replace(gpu, blocks=gpu.blocks + gpu.blocks)
    with pytest.raises(SimulationError, match="duplicate thread block"):
        validate_schedule(
            replace(schedule, gpus=(duplicate_gpu, *other_gpus)), [[1, 2], [4, 8]]
        )


def test_rejects_empty_inputs(ring_xml: str) -> None:
    with pytest.raises(SimulationError, match="Expected nonempty input buffers"):
        validate_schedule(parse_schedule(ring_xml), [])


def test_rejects_non_integer_buffer_value(ring_xml: str) -> None:
    with pytest.raises(SimulationError, match="expected 2 integer blocks"):
        validate_schedule(parse_schedule(ring_xml), [[True, 2], [4, 8]])
