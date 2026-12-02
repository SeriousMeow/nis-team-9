from collections.abc import Callable

from .errors import ConfigurationError
from .interfaces import Stage
from .models import PipelineConfig, StageName
from .stages import Pipeline, ReportStage, RunCasesStage

STAGE_BUILDERS: dict[StageName, Callable[[], Stage]] = {
    StageName.RUN: RunCasesStage,
    StageName.REPORT: ReportStage,
}


def build_pipeline(config: PipelineConfig) -> Pipeline:
    stages: list[Stage] = []
    for name in config.stage_names:
        builder = STAGE_BUILDERS.get(name)
        if builder is None:
            raise ConfigurationError(f"unknown stage {name!r}")
        stages.append(builder())
    return Pipeline(tuple(stages))
