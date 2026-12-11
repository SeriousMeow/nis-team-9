from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro

from .builder import build_pipeline
from .config import CONFIG
from .errors import ConfigurationError
from .models import (
    CaseFilter,
    CaseStatus,
    PipelineContext,
    ReportConfig,
    ReportFormat,
    RunSettings,
)
from .resolver import CaseResolver
from .selection import select_cases


@dataclass(frozen=True)
class RunCommand:
    case_ids: tuple[str, ...] = ()
    groups: Annotated[
        tuple[str, ...],
        tyro.conf.arg(aliases=("--group",)),
    ] = ()
    tags: Annotated[
        tuple[str, ...],
        tyro.conf.arg(aliases=("--tag",)),
    ] = ()
    stop_on_failure: bool = False
    verbose: Annotated[bool, tyro.conf.arg(aliases=("-v",))] = False
    report_format: Annotated[
        ReportFormat,
        tyro.conf.arg(name="format"),
        tyro.conf.EnumChoicesFromValues,
    ] = ReportFormat.TEXT
    report_path: Annotated[
        Path | None,
        tyro.conf.arg(name="report"),
    ] = None


@dataclass(frozen=True)
class ListCommand:
    case_ids: tuple[str, ...] = ()
    groups: Annotated[
        tuple[str, ...],
        tyro.conf.arg(aliases=("--group",)),
    ] = ()
    tags: Annotated[
        tuple[str, ...],
        tyro.conf.arg(aliases=("--tag",)),
    ] = ()


type Command = (
    Annotated[RunCommand, tyro.conf.subcommand(name="run", is_default=True)]
    | Annotated[ListCommand, tyro.conf.subcommand(name="list")]
)


def main(argv: tuple[str, ...] | None = None) -> int:
    command = tyro.cli(Command, args=list(argv) if argv is not None else None)
    try:
        if isinstance(command, ListCommand):
            return _list(command)
        return _run(command)
    except ConfigurationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _run(command: RunCommand) -> int:
    cases = select_cases(CaseResolver(CONFIG.items).resolve(), _filter(command))
    if not cases:
        print("error: no cases selected", file=sys.stderr)
        return 2

    settings = RunSettings(
        stop_on_failure=command.stop_on_failure,
        verbose=command.verbose,
        report=ReportConfig(
            path=command.report_path,
            format=command.report_format,
        ),
    )
    context = PipelineContext(config=CONFIG, settings=settings, cases=cases)
    build_pipeline(CONFIG).run(context)
    return (
        1
        if any(
            result.status in (CaseStatus.FAILED, CaseStatus.ERROR)
            for result in context.results
        )
        else 0
    )


def _list(command: ListCommand) -> int:
    cases = select_cases(CaseResolver(CONFIG.items).resolve(), _filter(command))
    for case in cases:
        group = case.group or "no-group"
        tags = ", ".join(sorted(case.tags)) or "no-tags"
        for input_generator in case.inputs:
            for cost_model in case.costs:
                print(
                    f"-> {case.id}[{input_generator.name}, {cost_model.name}]"
                    f" <- {group} [{tags}]"
                )
    return 0


def _filter(command: RunCommand | ListCommand) -> CaseFilter:
    return CaseFilter(
        case_ids=command.case_ids,
        groups=command.groups,
        tags=command.tags,
    )
