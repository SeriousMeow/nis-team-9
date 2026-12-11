import json
from pathlib import Path

from .interfaces import ReportWriter
from .models import CaseResult, CaseStatus, PipelineReport


class TextReportWriter(ReportWriter):
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def write(self, report: PipelineReport, path: Path | None = None) -> str:
        text = self._format_report(report)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        return text

    def _format_report(self, report: PipelineReport) -> str:
        lines = [self._format_result(result) for result in report.results]
        if lines:
            lines.append("")
        lines.append(self._format_summary(report))
        return "\n".join(lines)

    def _format_result(self, result: CaseResult) -> str:
        line = f"{result.status.value}: {result.subtest_id}"
        if result.metrics is not None:
            line += f" ticks={result.metrics.time_ticks}"
        if self.verbose and result.stats is not None:
            line += (
                f" gpus={result.stats.gpu_count}"
                f" channels={result.stats.channel_count}"
                f" threadblocks={result.stats.threadblock_count}"
            )
        if result.error is not None:
            line += f"\n{type(result.error).__name__}: {result.error}"
        return line

    @staticmethod
    def _format_summary(report: PipelineReport) -> str:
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


class JsonReportWriter(ReportWriter):
    def write(self, report: PipelineReport, path: Path | None = None) -> str:
        text = json.dumps(
            self._json_report(report),
            ensure_ascii=False,
            indent=2,
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        return text

    @staticmethod
    def _json_report(report: PipelineReport) -> dict[str, object]:
        summary: dict[str, object] = {"total": len(report.results)}
        for status in CaseStatus:
            summary[status.value] = report.summary[status]
        return {
            "summary": summary,
            "results": [
                JsonReportWriter._json_result(result) for result in report.results
            ],
        }

    @staticmethod
    def _json_result(result: CaseResult) -> dict[str, object]:
        outputs = None
        if result.status is CaseStatus.FAILED and (
            result.expected is not None or result.actual is not None
        ):
            outputs = {"expected": result.expected, "actual": result.actual}

        return {
            "case_id": result.case_id,
            "group": result.group,
            "tags": sorted(result.tags),
            "input": result.input_name,
            "cost": result.cost_name,
            "status": result.status.value,
            "metrics": (
                None
                if result.metrics is None
                else {"time_ticks": result.metrics.time_ticks}
            ),
            "stats": (
                None
                if result.stats is None
                else {
                    "gpu_count": result.stats.gpu_count,
                    "channel_count": result.stats.channel_count,
                    "threadblock_count": result.stats.threadblock_count,
                }
            ),
            "outputs": outputs,
            "error": (
                None
                if result.error is None
                else {
                    "type": type(result.error).__name__,
                    "message": str(result.error),
                }
            ),
        }
