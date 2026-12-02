from simulator.models import OutputBuffers
from simulator.schedule import Schedule, parse_schedule

from .errors import UnexpectedSuccessError, UnsupportedFeatureError
from .interfaces import CostModel
from .models import (
    CaseResult,
    CaseStatus,
    ExpectError,
    ExpectUnsupported,
    Expectation,
    ResolvedCase,
    SimulationRequest,
)
from .oracles import oracle_for
from .simulation import ensure_supported, run_simulation


class CaseRunner:
    def run(self, case: ResolvedCase) -> tuple[CaseResult, ...]:
        try:
            xml = case.source.load()
            schedule = parse_schedule(xml)
            ensure_supported(schedule)
            oracle = case.oracle if case.oracle is not None else oracle_for(schedule)
            if not oracle.supports(schedule):
                raise UnsupportedFeatureError(
                    "oracle",
                    f"collective={schedule.collective!r}, inplace={schedule.inplace}",
                )
        except Exception as error:
            return CaseRunner._all_results(
                case, _classify_error(case.expect, error), error
            )

        results: list[CaseResult] = []
        for input_generator in case.inputs:
            try:
                inputs = input_generator.generate(schedule)
                expected = oracle.expected(schedule, inputs)
            except Exception as error:
                status = _classify_error(case.expect, error)
                results.extend(
                    CaseRunner._results_for_costs(
                        case, input_generator.name, status, error
                    )
                )
                continue

            for cost_model in case.costs:
                result = CaseRunner._run_subtest(
                    case,
                    xml,
                    schedule,
                    inputs,
                    expected,
                    input_generator.name,
                    cost_model,
                )
                results.append(result)

        return tuple(results)

    @staticmethod
    def _run_subtest(
        case: ResolvedCase,
        xml: str,
        schedule: Schedule,
        inputs: list[list[int]],
        expected: OutputBuffers,
        input_name: str,
        cost_model: CostModel,
    ) -> CaseResult:
        try:
            simulation = run_simulation(
                SimulationRequest(
                    xml=xml,
                    schedule=schedule,
                    inputs=inputs,
                    cost=cost_model,
                )
            )
        except Exception as error:
            return CaseResult(
                case_id=case.id,
                group=case.group,
                tags=tuple(sorted(case.tags)),
                input_name=input_name,
                cost_name=cost_model.name,
                status=_classify_error(case.expect, error),
                expected=None,
                actual=None,
                metrics=None,
                stats=None,
                error=error,
            )

        if isinstance(case.expect, (ExpectError, ExpectUnsupported)):
            status = CaseStatus.FAILED
            error: Exception | None = UnexpectedSuccessError(
                f"expected {_describe_expectation(case.expect)}, "
                "but execution succeeded"
            )
        elif _outputs_match(expected, simulation.outputs):
            status = CaseStatus.PASSED
            error = None
        else:
            status = CaseStatus.FAILED
            error = None
        return CaseResult(
            case_id=case.id,
            group=case.group,
            tags=tuple(sorted(case.tags)),
            input_name=input_name,
            cost_name=cost_model.name,
            status=status,
            expected=expected,
            actual=simulation.outputs,
            metrics=simulation.metrics,
            stats=simulation.stats,
            error=error,
        )

    @staticmethod
    def _all_results(
        case: ResolvedCase,
        status: CaseStatus,
        error: Exception,
    ) -> tuple[CaseResult, ...]:
        results: list[CaseResult] = []
        for input_generator in case.inputs:
            results.extend(
                CaseRunner._results_for_costs(case, input_generator.name, status, error)
            )
        return tuple(results)

    @staticmethod
    def _results_for_costs(
        case: ResolvedCase,
        input_name: str,
        status: CaseStatus,
        error: Exception,
    ) -> list[CaseResult]:
        return [
            CaseResult(
                case_id=case.id,
                group=case.group,
                tags=tuple(sorted(case.tags)),
                input_name=input_name,
                cost_name=cost_model.name,
                status=status,
                expected=None,
                actual=None,
                metrics=None,
                stats=None,
                error=error,
            )
            for cost_model in case.costs
        ]


def _outputs_match(expected: OutputBuffers, actual: OutputBuffers) -> bool:
    if len(expected) != len(actual):
        return False
    for expected_row, actual_row in zip(expected, actual, strict=True):
        if len(expected_row) != len(actual_row):
            return False
        for expected_value, actual_value in zip(expected_row, actual_row, strict=True):
            if expected_value != actual_value:
                return False
    return True


def _describe_expectation(expect: Expectation) -> str:
    if isinstance(expect, ExpectError):
        return f"error {expect.error_type.__name__}"
    if isinstance(expect, ExpectUnsupported):
        return f"unsupported feature {expect.feature!r}"
    return "success"


def _classify_error(expect: Expectation, error: Exception) -> CaseStatus:
    if isinstance(expect, ExpectUnsupported) and isinstance(
        error, UnsupportedFeatureError
    ):
        if expect.feature is None or expect.feature in error.feature:
            if expect.match is None or expect.match in str(error):
                return CaseStatus.SKIPPED
    if isinstance(expect, ExpectError) and isinstance(error, expect.error_type):
        if expect.match is None or expect.match in str(error):
            return CaseStatus.PASSED
    return CaseStatus.ERROR
