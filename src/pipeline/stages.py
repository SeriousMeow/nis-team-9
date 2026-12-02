from .interfaces import Stage
from .models import (
    CaseStatus,
    PipelineContext,
    PipelineReport,
    ReportFormat,
    StageName,
)
from .reporting import JsonReportWriter, TextReportWriter
from .runner import CaseRunner


class RunCasesStage(Stage):
    @property
    def name(self) -> str:
        return StageName.RUN

    def run(self, context: PipelineContext) -> None:
        runner = CaseRunner()
        for case in context.cases:
            results = runner.run(case)
            context.results.extend(results)
            if context.settings.stop_on_failure and any(
                result.status in (CaseStatus.FAILED, CaseStatus.ERROR)
                for result in results
            ):
                break


class ReportStage(Stage):
    @property
    def name(self) -> str:
        return StageName.REPORT

    def run(self, context: PipelineContext) -> None:
        report = PipelineReport(tuple(context.results))
        writer = (
            JsonReportWriter()
            if context.settings.report.format is ReportFormat.JSON
            else TextReportWriter(context.settings.verbose)
        )
        text = writer.write(report, context.settings.report.path)
        if context.settings.report.path is None:
            print(text)


class Pipeline:
    def __init__(self, stages: tuple[Stage, ...]) -> None:
        self.stages = stages

    def run(self, context: PipelineContext) -> None:
        for stage in self.stages:
            stage.run(context)
