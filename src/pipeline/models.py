from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from simulator.models import InputBuffers, OutputBuffers, SimulationMetrics
from simulator.schedule import Schedule

if TYPE_CHECKING:
    from .interfaces import CostModel, InputGenerator, Oracle, ScheduleSource


type RawXML = str
type CaseId = str


class CaseStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


class ReportFormat(StrEnum):
    TEXT = "text"
    JSON = "json"


class StageName(StrEnum):
    RUN = "run"
    REPORT = "report"


@dataclass(frozen=True)
class CostOperation:
    kind: str


@dataclass(frozen=True)
class ExpectSuccess:
    pass


@dataclass(frozen=True)
class ExpectError:
    error_type: type[BaseException]
    match: str | None = None


@dataclass(frozen=True)
class ExpectUnsupported:
    feature: str | None = None
    match: str | None = None


type Expectation = ExpectSuccess | ExpectError | ExpectUnsupported


@dataclass(frozen=True)
class ScheduleStats:
    gpu_count: int
    channel_count: int
    threadblock_count: int


@dataclass
class SimulationRequest:
    xml: RawXML
    schedule: Schedule
    inputs: InputBuffers
    cost: CostModel


@dataclass
class SimulationResult:
    schedule: Schedule
    stats: ScheduleStats
    outputs: OutputBuffers
    metrics: SimulationMetrics


@dataclass
class CaseResult:
    case_id: CaseId
    group: str | None
    tags: tuple[str, ...]
    input_name: str
    cost_name: str
    status: CaseStatus
    expected: OutputBuffers | None
    actual: OutputBuffers | None
    metrics: SimulationMetrics | None
    stats: ScheduleStats | None
    error: BaseException | None

    @property
    def subtest_id(self) -> str:
        return f"{self.case_id}[{self.input_name},{self.cost_name}]"


@dataclass(frozen=True)
class PipelineReport:
    results: tuple[CaseResult, ...]

    @property
    def summary(self) -> dict[CaseStatus, int]:
        counts: dict[CaseStatus, int] = {status: 0 for status in CaseStatus}
        for result in self.results:
            counts[result.status] += 1
        return counts


@dataclass(frozen=True)
class CaseDefaults:
    inputs: tuple[InputGenerator, ...]
    costs: tuple[CostModel, ...]
    oracle: Oracle | None = None
    expect: Expectation = field(default_factory=ExpectSuccess)
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CaseConfig:
    id: CaseId
    source: ScheduleSource
    inputs: tuple[InputGenerator, ...] | None = None
    costs: tuple[CostModel, ...] | None = None
    oracle: Oracle | None = None
    expect: Expectation | None = None
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class GroupConfig:
    name: str
    defaults: CaseDefaults
    cases: tuple[CaseConfig, ...]


type ConfigItem = GroupConfig | CaseConfig


@dataclass(frozen=True)
class ResolvedCase:
    id: CaseId
    group: str | None
    source: ScheduleSource
    inputs: tuple[InputGenerator, ...]
    costs: tuple[CostModel, ...]
    oracle: Oracle | None
    expect: Expectation
    tags: frozenset[str]


@dataclass(frozen=True)
class ReportConfig:
    path: Path | None = None
    format: ReportFormat = ReportFormat.TEXT


@dataclass(frozen=True)
class PipelineConfig:
    items: tuple[ConfigItem, ...]
    stage_names: tuple[StageName, ...] = (StageName.RUN, StageName.REPORT)


@dataclass(frozen=True)
class RunSettings:
    stop_on_failure: bool = False
    verbose: bool = False
    report: ReportConfig = field(default_factory=ReportConfig)


@dataclass(frozen=True)
class CaseFilter:
    case_ids: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def matches(self, case: ResolvedCase) -> bool:
        if self.case_ids and case.id not in self.case_ids:
            return False
        if self.groups and case.group not in self.groups:
            return False
        return all(tag in case.tags for tag in self.tags)


@dataclass
class PipelineContext:
    config: PipelineConfig
    settings: RunSettings
    cases: tuple[ResolvedCase, ...]
    results: list[CaseResult] = field(default_factory=list)
