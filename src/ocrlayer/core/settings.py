from dataclasses import dataclass

AUTO = "auto"


@dataclass(frozen=True, slots=True)
class Settings:
    device: str = AUTO
    batch: int | None = None
