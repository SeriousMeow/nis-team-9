from dataclasses import dataclass
from xml.etree import ElementTree

from .errors import SimulationError


class ScheduleParseError(SimulationError):
    pass


@dataclass(frozen=True)
class Step:
    index: int
    kind: str
    src_buffer: str
    src_offset: int
    dst_buffer: str
    dst_offset: int
    count: int
    dependency_block: int
    dependency_step: int
    has_dependency: bool


@dataclass(frozen=True)
class ThreadBlock:
    id: int
    send: int
    recv: int
    channel: int
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class GpuSchedule:
    rank: int
    input_size: int
    output_size: int
    scratch_size: int
    blocks: tuple[ThreadBlock, ...]


@dataclass(frozen=True)
class Schedule:
    name: str
    protocol: str
    collective: str
    inplace: bool
    gpu_count: int
    channel_count: int
    chunks_per_loop: int
    gpus: tuple[GpuSchedule, ...]


def parse_schedule(xml: str) -> Schedule:
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        raise ScheduleParseError(f"Invalid XML: {error}") from error

    if root.tag != "algo":
        raise ScheduleParseError(f"Expected <algo>, got <{root.tag}>")

    return Schedule(
        name=_required(root, "name"),
        protocol=_required(root, "proto"),
        collective=_required(root, "coll"),
        inplace=_flag(root, "inplace"),
        gpu_count=_integer(root, "ngpus"),
        channel_count=_integer(root, "nchannels"),
        chunks_per_loop=_integer(root, "nchunksperloop"),
        gpus=tuple(_parse_gpu(node) for node in _children(root, "gpu")),
    )


def _parse_gpu(node: ElementTree.Element) -> GpuSchedule:
    return GpuSchedule(
        rank=_integer(node, "id"),
        input_size=_integer(node, "i_chunks"),
        output_size=_integer(node, "o_chunks"),
        scratch_size=_integer(node, "s_chunks"),
        blocks=tuple(_parse_block(block) for block in _children(node, "tb")),
    )


def _parse_block(node: ElementTree.Element) -> ThreadBlock:
    return ThreadBlock(
        id=_integer(node, "id"),
        send=_integer(node, "send"),
        recv=_integer(node, "recv"),
        channel=_integer(node, "chan"),
        steps=tuple(_parse_step(step) for step in _children(node, "step")),
    )


def _parse_step(node: ElementTree.Element) -> Step:
    _children(node, None)
    return Step(
        index=_integer(node, "s"),
        kind=_required(node, "type"),
        src_buffer=_required(node, "srcbuf"),
        src_offset=_integer(node, "srcoff"),
        dst_buffer=_required(node, "dstbuf"),
        dst_offset=_integer(node, "dstoff"),
        count=_integer(node, "cnt"),
        dependency_block=_integer(node, "depid", "-1"),
        dependency_step=_integer(node, "deps", "-1"),
        has_dependency=_flag(node, "hasdep", "0"),
    )


def _children(node: ElementTree.Element, tag: str | None) -> list[ElementTree.Element]:
    children = list(node)
    for child in children:
        if child.tag != tag:
            raise ScheduleParseError(f"Unexpected <{child.tag}> inside <{node.tag}>")
    return children


def _required(node: ElementTree.Element, name: str) -> str:
    value = node.get(name)
    if value is None:
        raise ScheduleParseError(f"<{node.tag}> is missing attribute {name!r}")
    return value


def _integer(node: ElementTree.Element, name: str, default: str | None = None) -> int:
    value = _required(node, name) if default is None else node.get(name, default)
    try:
        return int(value)
    except ValueError as error:
        raise ScheduleParseError(
            f"<{node.tag}> attribute {name!r} must be an integer"
        ) from error


def _flag(node: ElementTree.Element, name: str, default: str | None = None) -> bool:
    value = _required(node, name) if default is None else node.get(name, default)
    if value not in {"0", "1"}:
        raise ScheduleParseError(f"<{node.tag}> attribute {name!r} must be 0 or 1")
    return value == "1"
