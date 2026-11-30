from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Operation:
    kind: str


type CostFunction = Callable[[Operation], float]
