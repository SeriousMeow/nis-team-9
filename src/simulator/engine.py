from .cost import CostFunction
from .models import InputBuffers, OutputBuffers, SimulationMetrics


def simulate(
    xml: str,
    inputs: InputBuffers,
    cost: CostFunction,
) -> tuple[OutputBuffers, SimulationMetrics]:
    raise NotImplementedError
