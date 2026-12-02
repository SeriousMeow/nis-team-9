from simulator import Operation, simulate
from simulator.cost import CostFunction
from simulator.schedule import Schedule

from .errors import UnsupportedFeatureError
from .interfaces import CostModel
from .models import CostOperation, SimulationRequest, SimulationResult
from .stats import collect_stats

SUPPORTED_INSTRUCTIONS: frozenset[str] = frozenset({"s", "r", "rrc"})


def run_simulation(request: SimulationRequest) -> SimulationResult:
    ensure_supported(request.schedule)
    outputs, metrics = simulate(
        request.xml,
        request.inputs,
        _adapt_cost(request.cost),
    )
    return SimulationResult(
        schedule=request.schedule,
        stats=collect_stats(request.schedule),
        outputs=outputs,
        metrics=metrics,
    )


def _adapt_cost(model: CostModel) -> CostFunction:
    def cost(operation: Operation) -> float:
        return model.cost(CostOperation(kind=operation.kind))

    return cost


def ensure_supported(schedule: Schedule) -> None:
    if schedule.collective != "allreduce":
        raise UnsupportedFeatureError(
            "collective",
            f"{schedule.collective!r} is not supported by the simulator",
        )
    if not schedule.inplace:
        raise UnsupportedFeatureError(
            "inplace",
            "the simulator supports only in-place AllReduce",
        )

    for gpu in schedule.gpus:
        for block in gpu.blocks:
            for step in block.steps:
                location = f"GPU {gpu.rank}, tb {block.id}, step {step.index}"
                if step.kind not in SUPPORTED_INSTRUCTIONS:
                    raise UnsupportedFeatureError(
                        f"instruction {step.kind!r}",
                        location,
                        "extend the simulator or mark the case as unsupported",
                    )
                if (
                    step.dependency_block != -1
                    or step.dependency_step != -1
                    or step.has_dependency
                ):
                    raise UnsupportedFeatureError(
                        "explicit dependencies",
                        location,
                        "extend the simulator or mark the case as unsupported",
                    )
