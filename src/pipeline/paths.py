import os
from pathlib import Path


def find_project_root() -> Path:
    override = os.environ.get("NIS_PROJECT_ROOT")
    if override is not None:
        return Path(override).expanduser().resolve()

    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "artifacts"
            ).is_dir():
                return candidate

    raise RuntimeError(
        "could not find the project root; run from the repository root "
        "or set NIS_PROJECT_ROOT"
    )


PROJECT_ROOT = find_project_root()
