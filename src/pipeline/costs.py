from collections.abc import Mapping

from .interfaces import CostModel
from .models import CostOperation


class UniformCostModel(CostModel):
    def __init__(self, ticks: float = 1.0) -> None:
        self.ticks = ticks

    @property
    def name(self) -> str:
        return f"uniform({self.ticks})"

    def cost(self, operation: CostOperation) -> float:
        return self.ticks


class TableCostModel(CostModel):
    def __init__(self, costs: Mapping[str, float], default: float = 1.0) -> None:
        self.costs = dict(costs)
        self.default = default

    @property
    def name(self) -> str:
        entries = ",".join(f"{kind}={cost}" for kind, cost in self.costs.items())
        return f"table({entries};default={self.default})"

    def cost(self, operation: CostOperation) -> float:
        return self.costs.get(operation.kind, self.default)
