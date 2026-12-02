from .errors import SimulationError
from .instructions import (
    READS_SOURCE,
    RECEIVES,
    SENDS,
    SUPPORTED_INSTRUCTIONS,
    WRITES_DESTINATION,
)
from .models import InputBuffers
from .schedule import GpuSchedule, Schedule, Step, ThreadBlock


def validate_schedule(schedule: Schedule, inputs: InputBuffers) -> None:
    if schedule.collective != "allreduce" or not schedule.inplace:
        raise SimulationError("Expected an in-place AllReduce schedule")
    if not isinstance(inputs, list) or not inputs:
        raise SimulationError("Expected nonempty input buffers indexed by GPU")
    ranks = sorted(gpu.rank for gpu in schedule.gpus)
    if schedule.gpu_count != len(inputs) or ranks != list(range(len(inputs))):
        raise SimulationError("Schedule GPU IDs must match the input buffers")

    for gpu in schedule.gpus:
        values = inputs[gpu.rank]
        if (
            not isinstance(values, list)
            or len(values) != gpu.input_size
            or any(type(value) is not int for value in values)
        ):
            raise SimulationError(
                f"GPU {gpu.rank}: expected {gpu.input_size} integer blocks"
            )
        if gpu.output_size < 0 or gpu.scratch_size < 0:
            raise SimulationError(f"GPU {gpu.rank}: negative buffer size")
        _validate_blocks(gpu, schedule)


def _validate_blocks(gpu: GpuSchedule, schedule: Schedule) -> None:
    seen: set[int] = set()
    step_counts = {block.id: len(block.steps) for block in gpu.blocks}
    for block in gpu.blocks:
        if block.id in seen or not 0 <= block.channel < schedule.channel_count:
            raise SimulationError(
                f"GPU {gpu.rank}: duplicate thread block or invalid channel"
            )
        seen.add(block.id)
        for index, step in enumerate(block.steps):
            location = f"GPU {gpu.rank}, thread block {block.id}, step {index}"
            if step.index != index:
                raise SimulationError(f"{location}: step indices must follow XML order")
            _validate_dependency(step, step_counts, location)
            _validate_step(step, block, gpu, schedule.gpu_count, location)


def _validate_dependency(
    step: Step, step_counts: dict[int, int], location: str
) -> None:
    if (step.dependency_block, step.dependency_step) == (-1, -1):
        return
    if not 0 <= step.dependency_step < step_counts.get(step.dependency_block, 0):
        raise SimulationError(
            f"{location}: invalid dependency on thread block "
            f"{step.dependency_block}, step {step.dependency_step}"
        )


def _validate_step(
    step: Step, block: ThreadBlock, gpu: GpuSchedule, gpu_count: int, location: str
) -> None:
    if step.kind not in SUPPORTED_INSTRUCTIONS:
        raise SimulationError(f"{location}: unsupported instruction {step.kind!r}")
    if step.kind == "nop":
        return

    if step.kind in SENDS:
        _validate_peer(block.send, gpu.rank, gpu_count, location)
    if step.kind in RECEIVES:
        _validate_peer(block.recv, gpu.rank, gpu_count, location)

    sizes = {"i": gpu.input_size, "o": gpu.output_size, "s": gpu.scratch_size}
    if step.kind in READS_SOURCE:
        _validate_range(sizes, step.src_buffer, step.src_offset, step.count, location)
    if step.kind in WRITES_DESTINATION:
        _validate_range(sizes, step.dst_buffer, step.dst_offset, step.count, location)


def _validate_peer(peer: int, rank: int, gpu_count: int, location: str) -> None:
    if not 0 <= peer < gpu_count or peer == rank:
        raise SimulationError(f"{location}: invalid peer {peer}")


def _validate_range(
    sizes: dict[str, int],
    buffer: str,
    offset: int,
    count: int,
    location: str,
) -> None:
    if (
        buffer not in sizes
        or offset < 0
        or count <= 0
        or offset + count > sizes[buffer]
    ):
        raise SimulationError(f"{location}: invalid or unsupported buffer range")
