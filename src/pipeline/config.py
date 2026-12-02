from pathlib import Path

from simulator import DeadlockError

from .costs import TableCostModel, UniformCostModel
from .inputs import FixedInputGenerator, RandomInputGenerator
from .interfaces import CostModel, InputGenerator
from .models import (
    CaseConfig,
    CaseDefaults,
    ExpectError,
    ExpectUnsupported,
    GroupConfig,
    PipelineConfig,
    StageName,
)
from .paths import PROJECT_ROOT as ROOT
from .sources import FileScheduleSource

ARTIFACTS: Path = ROOT / "artifacts" / "experiments"

CHANNEL_INPUTS: tuple[InputGenerator, ...] = (
    RandomInputGenerator("seed-1", seed=1),
)
CHANNEL_COSTS: tuple[CostModel, ...] = (
    UniformCostModel(1.0),
    TableCostModel({"s": 2.5, "rrc": 0.5, "r": 0.0}),
)
SIZE_INPUTS: tuple[InputGenerator, ...] = (
    RandomInputGenerator("seed-1", seed=1),
)
SIZE_COSTS: tuple[CostModel, ...] = (UniformCostModel(1.0),)


EXAMPLES: GroupConfig = GroupConfig(
    name="examples",
    defaults=CaseDefaults(
        inputs=(FixedInputGenerator("fixed-2x2", [[1, 2], [4, 8]]),),
        costs=(UniformCostModel(1.0),),
        tags=frozenset({"smoke"}),
    ),
    cases=(
        CaseConfig(
            id="ring_n2_example",
            source=FileScheduleSource(ROOT / "artifacts/example/ring_allreduce_2.xml"),
        ),
    ),
)

CHANNELS: GroupConfig = GroupConfig(
    name="channels",
    defaults=CaseDefaults(
        inputs=CHANNEL_INPUTS,
        costs=CHANNEL_COSTS,
        tags=frozenset({"experiment"}),
    ),
    cases=tuple(
        CaseConfig(
            id=f"ring_n8_ch{channels}",
            source=FileScheduleSource(ARTIFACTS / f"channels/ring_n8_ch{channels}.xml"),
        )
        for channels in (1, 2, 4, 8)
    ),
)

ALGORITHMS: GroupConfig = GroupConfig(
    name="algorithms",
    defaults=CaseDefaults(
        inputs=SIZE_INPUTS,
        costs=SIZE_COSTS,
        tags=frozenset({"experiment"}),
    ),
    cases=(
        *(
            CaseConfig(
                id=f"ring_n{size}",
                source=FileScheduleSource(ARTIFACTS / f"algorithms/ring_n{size}.xml"),
            )
            for size in (4, 8, 16)
        ),
        *(
            CaseConfig(
                id=f"allpairs_cs1_n{size}",
                source=FileScheduleSource(
                    ARTIFACTS / f"algorithms/allpairs_cs1_n{size}.xml"
                ),
                expect=ExpectUnsupported("instruction 're'"),
                tags=frozenset({"unsupported"}),
            )
            for size in (4, 8, 16)
        ),
    ),
)

INSTR_FUSION: GroupConfig = GroupConfig(
    name="instr_fusion",
    defaults=CaseDefaults(
        inputs=SIZE_INPUTS,
        costs=SIZE_COSTS,
        tags=frozenset({"experiment"}),
    ),
    cases=(
        CaseConfig(
            id="ring_n8_fusion0",
            source=FileScheduleSource(ARTIFACTS / "instr_fusion/ring_n8_fusion0.xml"),
            expect=ExpectUnsupported("explicit dependencies"),
            tags=frozenset({"unsupported"}),
        ),
        CaseConfig(
            id="ring_n8_fusion1",
            source=FileScheduleSource(ARTIFACTS / "instr_fusion/ring_n8_fusion1.xml"),
            expect=ExpectUnsupported("instruction"),
            tags=frozenset({"unsupported"}),
        ),
    ),
)

NEGATIVE: CaseConfig = CaseConfig(
    id="deadlock",
    source=FileScheduleSource(ROOT / "tests/static/test_engine/deadlock.xml"),
    inputs=(FixedInputGenerator("fixed-2x2", [[1, 2], [4, 8]]),),
    costs=(UniformCostModel(1.0),),
    expect=ExpectError(DeadlockError, "deadlock"),
    tags=frozenset({"negative"}),
)

CONFIG: PipelineConfig = PipelineConfig(
    items=(EXAMPLES, CHANNELS, ALGORITHMS, INSTR_FUSION, NEGATIVE),
    stage_names=(StageName.RUN, StageName.REPORT),
)
