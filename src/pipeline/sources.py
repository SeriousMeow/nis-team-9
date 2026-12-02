from pathlib import Path

from .interfaces import ScheduleSource


class FileScheduleSource(ScheduleSource):
    def __init__(self, path: Path) -> None:
        self.path = path

    @property
    def name(self) -> str:
        return str(self.path)

    def load(self) -> str:
        return self.path.read_text(encoding="utf-8")
