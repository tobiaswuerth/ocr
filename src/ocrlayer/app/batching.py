from dataclasses import dataclass

from ocrlayer.pdf.pages import Picture


@dataclass(frozen=True, slots=True)
class Work:
    job: int
    index: int
    picture: Picture
    order: int


def chosen(waiting: list[Work], size: int) -> list[Work]:
    oldest = min(waiting, key=lambda work: work.order)
    return sorted(waiting, key=lambda work: (abs(work.picture.ink - oldest.picture.ink), work.order))[:size]
