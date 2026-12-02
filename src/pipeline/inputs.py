from collections.abc import Sequence
from random import Random

from simulator.models import InputBuffers
from simulator.schedule import Schedule

from .errors import ConfigurationError
from .interfaces import InputGenerator


class FixedInputGenerator(InputGenerator):
    def __init__(self, name: str, values: Sequence[Sequence[int]]) -> None:
        self._name = name
        self.values = tuple(tuple(row) for row in values)

    @property
    def name(self) -> str:
        return self._name

    def generate(self, schedule: Schedule) -> InputBuffers:
        _validate_shape(schedule, self._name, self.values)
        return [list(row) for row in self.values]


class RandomInputGenerator(InputGenerator):
    def __init__(
        self,
        name: str,
        seed: int,
        low: int = 0,
        high: int = 100,
    ) -> None:
        if low > high:
            raise ConfigurationError(f"{name}: low must not exceed high")
        self._name = name
        self.seed = seed
        self.low = low
        self.high = high

    @property
    def name(self) -> str:
        return self._name

    def generate(self, schedule: Schedule) -> InputBuffers:
        rng = Random(self.seed)
        values: list[list[int]] = [[] for _ in range(schedule.gpu_count)]
        for gpu in schedule.gpus:
            values[gpu.rank] = [
                rng.randint(self.low, self.high) for _ in range(gpu.input_size)
            ]
        _validate_shape(schedule, self._name, values)
        return values


def _validate_shape(
    schedule: Schedule,
    name: str,
    values: Sequence[Sequence[int]],
) -> None:
    if len(values) != schedule.gpu_count:
        raise ConfigurationError(
            f"{name}: expected {schedule.gpu_count} GPUs, got {len(values)}"
        )
    for gpu in schedule.gpus:
        if gpu.rank >= len(values):
            raise ConfigurationError(f"{name}: missing GPU {gpu.rank}")
        row = values[gpu.rank]
        if len(row) != gpu.input_size:
            raise ConfigurationError(
                f"{name}: GPU {gpu.rank} expected {gpu.input_size} blocks, got {len(row)}"
            )
        if any(type(value) is not int for value in row):
            raise ConfigurationError(f"{name}: GPU {gpu.rank} has non-integer blocks")
