from collections import defaultdict, deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import isfinite

from .cost import CostFunction, Operation
from .errors import DeadlockError, SimulationError
from .instructions import RECEIVES, SENDS, WRITES_DESTINATION
from .models import InputBuffers, OutputBuffers, SimulationMetrics
from .schedule import Step, ThreadBlock, parse_schedule
from .validation import validate_schedule


type Link = tuple[int, int, int]
type Messages = defaultdict[Link, deque[list[int]]]


@dataclass
class GpuBuffers:
    input: list[int | None]
    output: list[int | None]
    scratch: list[int | None]

    def get(self, name: str) -> list[int | None]:
        if name == "i":
            return self.input
        if name == "o":
            return self.output
        return self.scratch


@dataclass
class BlockState:
    rank: int
    block: ThreadBlock
    cursor: int = 0
    busy: bool = False

    @property
    def finished(self) -> bool:
        return self.cursor == len(self.block.steps)

    @property
    def location(self) -> str:
        return f"GPU {self.rank}, thread block {self.block.id}, step {self.cursor}"


@dataclass(order=True)
class Event:
    time: float
    order: int
    state: BlockState = field(compare=False)
    step: Step = field(compare=False)
    payload: list[int] = field(compare=False)


def simulate(
    xml: str,
    inputs: InputBuffers,
    cost: CostFunction,
) -> tuple[OutputBuffers, SimulationMetrics]:
    schedule = parse_schedule(xml)
    validate_schedule(schedule, inputs)
    buffers = [
        GpuBuffers(
            list(inputs[gpu.rank]), [None] * gpu.output_size, [None] * gpu.scratch_size
        )
        for gpu in sorted(schedule.gpus, key=lambda gpu: gpu.rank)
    ]
    blocks = [
        BlockState(gpu.rank, block) for gpu in schedule.gpus for block in gpu.blocks
    ]
    elapsed = _run(blocks, buffers, cost)
    return [gpu.input for gpu in buffers], SimulationMetrics(time_ticks=elapsed)


def _run(
    blocks: list[BlockState], buffers: list[GpuBuffers], cost: CostFunction
) -> float:
    messages: Messages = defaultdict(deque)
    events: list[Event] = []
    states = {(state.rank, state.block.id): state for state in blocks}
    time = 0.0
    while True:
        waiting: list[str] = []
        for order, state in enumerate(blocks):
            if state.busy or state.finished:
                continue
            step = state.block.steps[state.cursor]
            if step.dependency_block != -1:
                predecessor = states[state.rank, step.dependency_block]
                if predecessor.cursor <= step.dependency_step:
                    waiting.append(
                        f"{state.location} waits for thread block {step.dependency_block}, "
                        f"step {step.dependency_step}"
                    )
                    continue
            payload = _prepare_step(state, step, buffers[state.rank], messages)
            if payload is None:
                waiting.append(
                    f"{state.location} waits for GPU {state.block.recv} on channel {state.block.channel}"
                )
                continue
            end = _end_time(time, state, step, cost)
            state.busy = True
            heappush(events, Event(end, order, state, step, payload))

        if events:
            time = _finish_events(events, buffers, messages)
        elif waiting:
            raise DeadlockError("deadlock: " + "; ".join(waiting))
        elif any(messages.values()):
            raise SimulationError("Schedule finished with unconsumed messages")
        else:
            return time


def _prepare_step(
    state: BlockState, step: Step, buffers: GpuBuffers, messages: Messages
) -> list[int] | None:
    if step.kind == "nop":
        return []

    if step.kind in RECEIVES:
        queue = messages[state.block.recv, state.rank, state.block.channel]
        if not queue:
            return None
        payload = queue.popleft()
        if len(payload) != step.count:
            raise SimulationError(
                f"{state.location}: expected {step.count} blocks, received {len(payload)}"
            )
        if step.kind not in {"rrc", "rrs", "rrcs"}:
            return payload
        local = _read_region(
            buffers, step.src_buffer, step.src_offset, step.count, state.location
        )
        return [left + right for left, right in zip(local, payload)]

    source = _read_region(
        buffers, step.src_buffer, step.src_offset, step.count, state.location
    )
    if step.kind == "re":
        local = _read_region(
            buffers, step.dst_buffer, step.dst_offset, step.count, state.location
        )
        return [left + right for left, right in zip(local, source)]
    return source


def _read_region(
    buffers: GpuBuffers,
    name: str,
    offset: int,
    count: int,
    location: str,
) -> list[int]:
    return _read(buffers.get(name)[offset : offset + count], location)


def _read(values: list[int | None], location: str) -> list[int]:
    result: list[int] = []
    for value in values:
        if value is None:
            raise SimulationError(f"{location}: read before write")
        result.append(value)
    return result


def _end_time(time: float, state: BlockState, step: Step, cost: CostFunction) -> float:
    duration = cost(Operation(step.kind))
    if type(duration) not in {int, float} or duration < 0 or not isfinite(duration):
        raise SimulationError(f"{state.location}: cost must be finite and nonnegative")
    return time + duration


def _finish_events(
    events: list[Event], buffers: list[GpuBuffers], messages: Messages
) -> float:
    time = events[0].time
    while events and events[0].time == time:
        event = heappop(events)
        state, step = event.state, event.step
        if step.kind in SENDS:
            messages[state.rank, state.block.send, state.block.channel].append(
                event.payload
            )
        if step.kind in WRITES_DESTINATION:
            region = slice(step.dst_offset, step.dst_offset + step.count)
            buffers[state.rank].get(step.dst_buffer)[region] = event.payload
        state.cursor += 1
        state.busy = False
    return time
