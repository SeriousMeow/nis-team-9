from .errors import ConfigurationError
from .models import (
    CaseConfig,
    CaseId,
    ConfigItem,
    ExpectSuccess,
    GroupConfig,
    ResolvedCase,
)


class CaseResolver:
    def __init__(self, items: tuple[ConfigItem, ...]) -> None:
        self.items = items

    def resolve(self) -> tuple[ResolvedCase, ...]:
        resolved: list[ResolvedCase] = []
        groups: set[str] = set()

        for item in self.items:
            if isinstance(item, GroupConfig):
                if item.name in groups:
                    raise ConfigurationError(f"duplicate group {item.name!r}")
                groups.add(item.name)
                for case in item.cases:
                    resolved.append(self._resolve_group_case(item, case))
            elif isinstance(item, CaseConfig):
                resolved.append(self._resolve_standalone_case(item))
            else:
                raise ConfigurationError(f"unsupported config item {item!r}")

        self._validate_cases(resolved)
        return tuple(resolved)

    @staticmethod
    def _resolve_group_case(group: GroupConfig, case: CaseConfig) -> ResolvedCase:
        return ResolvedCase(
            id=case.id,
            group=group.name,
            source=case.source,
            inputs=case.inputs if case.inputs is not None else group.defaults.inputs,
            costs=case.costs if case.costs is not None else group.defaults.costs,
            oracle=case.oracle if case.oracle is not None else group.defaults.oracle,
            expect=case.expect
            if case.expect is not None
            else group.defaults.expect,
            tags=group.defaults.tags | case.tags,
        )

    @staticmethod
    def _resolve_standalone_case(case: CaseConfig) -> ResolvedCase:
        if case.inputs is None or case.costs is None:
            raise ConfigurationError(
                f"standalone case {case.id!r} must define inputs and costs"
            )
        return ResolvedCase(
            id=case.id,
            group=None,
            source=case.source,
            inputs=case.inputs,
            costs=case.costs,
            oracle=case.oracle,
            expect=case.expect if case.expect is not None else ExpectSuccess(),
            tags=case.tags,
        )

    @staticmethod
    def _validate_cases(cases: list[ResolvedCase]) -> None:
        ids: set[CaseId] = set()
        for case in cases:
            if case.id in ids:
                raise ConfigurationError(f"duplicate case id {case.id!r}")
            ids.add(case.id)
            if not case.inputs:
                raise ConfigurationError(f"case {case.id!r} has no inputs")
            if not case.costs:
                raise ConfigurationError(f"case {case.id!r} has no costs")
            CaseResolver._validate_unique(
                case.id,
                "input",
                [generator.name for generator in case.inputs],
            )
            CaseResolver._validate_unique(
                case.id,
                "cost",
                [cost.name for cost in case.costs],
            )

    @staticmethod
    def _validate_unique(case_id: str, kind: str, names: list[str]) -> None:
        seen: set[str] = set()
        for name in names:
            if name in seen:
                raise ConfigurationError(
                    f"case {case_id!r}: duplicate {kind} {name!r}"
                )
            seen.add(name)
