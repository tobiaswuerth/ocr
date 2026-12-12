from dataclasses import dataclass

AUTO = "auto"


@dataclass(frozen=True, slots=True)
class Settings:
    device: str = AUTO
    batch: int | None = None


@dataclass(frozen=True, slots=True)
class Devices:
    usable: tuple[str, ...]
    hint: str = ""
