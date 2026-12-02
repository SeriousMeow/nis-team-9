from simulator.models import InputBuffers, OutputBuffers
from simulator.schedule import Schedule

from .errors import ConfigurationError, UnsupportedFeatureError
from .interfaces import Oracle


class AllReduceSumOracle(Oracle):
    @property
    def name(self) -> str:
        return "allreduce-sum"

    def supports(self, schedule: Schedule) -> bool:
        return schedule.collective == "allreduce" and schedule.inplace

    def expected(self, schedule: Schedule, inputs: InputBuffers) -> OutputBuffers:
        if len(inputs) != schedule.gpu_count:
            raise ConfigurationError(
                f"{self.name}: expected {schedule.gpu_count} input buffers"
            )
        if not schedule.gpus:
            raise ConfigurationError(f"{self.name}: schedule has no GPUs")

        chunk_count = schedule.gpus[0].input_size
        for gpu in schedule.gpus:
            if gpu.input_size != chunk_count:
                raise ConfigurationError(
                    f"{self.name}: GPUs have different input buffer sizes"
                )
            if gpu.rank >= len(inputs) or len(inputs[gpu.rank]) != chunk_count:
                raise ConfigurationError(
                    f"{self.name}: GPU {gpu.rank} has an unexpected input size"
                )

        return [
            [
                sum(inputs[rank][chunk] for rank in range(schedule.gpu_count))
                for chunk in range(chunk_count)
            ]
            for _ in range(schedule.gpu_count)
        ]


ORACLES: tuple[Oracle, ...] = (AllReduceSumOracle(),)


def oracle_for(schedule: Schedule) -> Oracle:
    for oracle in ORACLES:
        if oracle.supports(schedule):
            return oracle
    raise UnsupportedFeatureError(
        "oracle",
        f"collective={schedule.collective!r}, inplace={schedule.inplace}",
        "add an independent oracle for this collective",
    )
