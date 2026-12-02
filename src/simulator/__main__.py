import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro

from pipeline.errors import PipelineError
from pipeline.oracles import oracle_for

from . import DeadlockError, InputBuffers, Operation, SimulationError, simulate
from .schedule import parse_schedule


@dataclass(frozen=True)
class Command:
    schedule: Annotated[Path, tyro.conf.Positional]
    input: str


def _unit_cost(operation: Operation) -> float:
    return 1.0


def main(argv: tuple[str, ...] | None = None) -> int:
    command = tyro.cli(Command, args=list(argv) if argv is not None else None)
    try:
        xml = command.schedule.read_text(encoding="utf-8")
        inputs: InputBuffers = json.loads(command.input)
        outputs, metrics = simulate(xml, inputs, _unit_cost)
        schedule = parse_schedule(xml)
        expected = oracle_for(schedule).expected(schedule, inputs)
    except DeadlockError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, SimulationError, PipelineError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    match = outputs == expected
    print(
        json.dumps(
            {
                "outputs": outputs,
                "expected": expected,
                "match": match,
                "time_ticks": metrics.time_ticks,
            }
        )
    )
    return 0 if match else 1


if __name__ == "__main__":
    sys.exit(main())
