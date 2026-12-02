from pathlib import Path

import pytest

from simulator import DeadlockError, Operation, SimulationError, simulate


STATIC = Path(__file__).parent / "static" / Path(__file__).stem


def cost(operation: Operation) -> float:
    return {"s": 2.5, "rrc": 0.5, "r": 0.0}[operation.kind]


def test_ring_waits_for_messages_and_accounts_for_parallel_time(ring_xml: str) -> None:
    inputs = [[1, 2], [4, 8]]
    buffers, metrics = simulate(ring_xml, inputs, cost)
    assert buffers == [[5, 10], [5, 10]]
    assert inputs == [[1, 2], [4, 8]]
    assert metrics.time_ticks == 5.5


def test_cycle_without_future_events_reports_deadlock() -> None:
    xml = (STATIC / "deadlock.xml").read_text(encoding="utf-8")
    with pytest.raises(DeadlockError, match="deadlock") as error:
        simulate(xml, [[1, 2], [4, 8]], cost)
    assert "GPU 0, thread block 0, step 0 waits for GPU 1" in str(error.value)
    assert "GPU 1, thread block 0, step 0 waits for GPU 0" in str(error.value)


@pytest.mark.parametrize("duration", [-0.5, float("inf"), float("nan")])
def test_rejects_invalid_duration(ring_xml: str, duration: float) -> None:
    def invalid_cost(operation: Operation) -> float:
        return duration

    with pytest.raises(SimulationError, match="cost must be finite and nonnegative"):
        simulate(ring_xml, [[1, 2], [4, 8]], invalid_cost)


def test_reading_uninitialized_scratch_fails(ring_xml: str) -> None:
    xml = ring_xml.replace('s_chunks="0"', 's_chunks="1"', 1)
    xml = xml.replace('srcbuf="i"', 'srcbuf="s"', 1)
    with pytest.raises(SimulationError, match="read before write"):
        simulate(xml, [[1, 2], [4, 8]], cost)


def uniform_cost(operation: Operation) -> float:
    return 1.0


def test_fused_allreduce() -> None:
    xml = (STATIC / "ring_n8_fusion1.xml").read_text(encoding="utf-8")
    inputs = [[rank * 100 + index for index in range(8)] for rank in range(8)]

    buffers, _ = simulate(xml, inputs, uniform_cost)

    expected = [sum(column) for column in zip(*inputs)]
    assert buffers == [expected] * 8


def test_local_copy_reduce_and_nop() -> None:
    xml = (STATIC / "local_copy.xml").read_text(encoding="utf-8")
    buffers, metrics = simulate(xml, [[7, 9]], uniform_cost)
    assert buffers == [[7, 16]]
    assert metrics.time_ticks == 3.0


def test_waits_until_dependency_finishes() -> None:
    xml = (STATIC / "dependency.xml").read_text(encoding="utf-8")

    def dependency_cost(operation: Operation) -> float:
        return {"cpy": 2.5, "nop": 0.0, "re": 0.5}[operation.kind]

    buffers, metrics = simulate(xml, [[7, 9]], dependency_cost)
    assert buffers == [[7, 16]]
    assert metrics.time_ticks == 3.0


def test_dependency_cycle_reports_deadlock() -> None:
    xml = (STATIC / "dependency.xml").read_text(encoding="utf-8")
    xml = xml.replace('hasdep="1"', 'hasdep="1" depid="0" deps="0"')

    with pytest.raises(DeadlockError, match="waits for thread block") as error:
        simulate(xml, [[7, 9]], uniform_cost)
    assert "thread block 0, step 0 waits for thread block 1, step 0" in str(error.value)
    assert "thread block 1, step 0 waits for thread block 0, step 0" in str(error.value)
