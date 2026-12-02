from pathlib import Path

from .errors import ConfigurationError
from .interfaces import ReportWriter
from .models import CaseResult, CaseStatus, PipelineReport


class TextReportWriter(ReportWriter):
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def write(self, report: PipelineReport, path: Path | None = None) -> str:
        text = format_report(report, self.verbose)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        return text


class JsonReportWriter(ReportWriter):
    def write(self, report: PipelineReport, path: Path | None = None) -> str:
        raise ConfigurationError("JSON report format is not implemented yet")


def format_report(report: PipelineReport, verbose: bool = False) -> str:
    lines = [format_result(result, verbose) for result in report.results]
    if lines:
        lines.append('')
    lines.append(format_summary(report))
    return "\n".join(lines)


def format_result(result: CaseResult, verbose: bool = False) -> str:
    line = f"{result.status.value}: {result.subtest_id}"
    if result.metrics is not None:
        line += f" ticks={result.metrics.time_ticks}"
    if verbose and result.stats is not None:
        line += (
            f" gpus={result.stats.gpu_count}"
            f" channels={result.stats.channel_count}"
            f" threadblocks={result.stats.threadblock_count}"
        )
    if result.error is not None:
        line += f"\n{type(result.error).__name__}: {result.error}"
    return line


def format_summary(report: PipelineReport) -> str:
    total = len(report.results)
    counts = report.summary
    parts = [
        f"{status.value}={counts[status]}"
        for status in CaseStatus
        if counts[status]
    ]
    if not parts:
        return f"summary: total={total}"
    return f"summary: total={total} " + " ".join(parts)
