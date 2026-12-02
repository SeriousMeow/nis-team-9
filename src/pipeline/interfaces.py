from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from simulator.models import InputBuffers, OutputBuffers
from simulator.schedule import Schedule

from .models import CostOperation, PipelineReport, StageName

if TYPE_CHECKING:
    from .models import PipelineContext


class ScheduleSource(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def load(self) -> str: ...


class InputGenerator(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def generate(self, schedule: Schedule) -> InputBuffers: ...


class CostModel(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def cost(self, operation: CostOperation) -> float: ...


class Oracle(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def supports(self, schedule: Schedule) -> bool: ...

    @abstractmethod
    def expected(self, schedule: Schedule, inputs: InputBuffers) -> OutputBuffers: ...


class Stage(ABC):
    @property
    @abstractmethod
    def name(self) -> StageName: ...

    @abstractmethod
    def run(self, context: PipelineContext) -> None: ...


class ReportWriter(ABC):
    @abstractmethod
    def write(self, report: PipelineReport, path: Path | None) -> str: ...
