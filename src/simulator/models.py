from dataclasses import dataclass


type InputBuffers = list[list[int]]
type OutputBuffers = list[list[int | None]]


@dataclass(frozen=True)
class SimulationMetrics:
    time_ticks: float
