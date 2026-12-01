from .errors import SimulationError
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
            _validate_step(step, block, gpu, schedule.gpu_count, location)


def _validate_step(
    step: Step, block: ThreadBlock, gpu: GpuSchedule, gpu_count: int, location: str
) -> None:
    if step.kind not in {"s", "r", "rrc"}:
        raise SimulationError(f"{location}: unsupported instruction {step.kind!r}")
    if step.dependency_block != -1 or step.dependency_step != -1 or step.has_dependency:
        raise SimulationError(f"{location}: explicit dependencies are unsupported")

    peer = block.send if step.kind == "s" else block.recv
    if not 0 <= peer < gpu_count or peer == gpu.rank:
        raise SimulationError(f"{location}: invalid peer {peer}")

    if step.kind == "s":
        buffer, offset = step.src_buffer, step.src_offset
    else:
        buffer, offset = step.dst_buffer, step.dst_offset
    sizes = {"i": gpu.input_size, "o": gpu.output_size, "s": gpu.scratch_size}
    if (
        buffer not in sizes
        or offset < 0
        or step.count <= 0
        or offset + step.count > sizes[buffer]
    ):
        raise SimulationError(f"{location}: invalid or unsupported buffer range")
