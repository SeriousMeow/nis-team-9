from .models import CaseFilter, ResolvedCase


def select_cases(
    cases: tuple[ResolvedCase, ...],
    case_filter: CaseFilter,
) -> tuple[ResolvedCase, ...]:
    return tuple(case for case in cases if case_filter.matches(case))
