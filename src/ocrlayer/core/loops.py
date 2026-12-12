from collections.abc import Hashable, Sequence

LOOP_LENGTH = 256
LONGEST_PERIOD = 64


def _period[T: Hashable](items: Sequence[T]) -> int | None:
    if len(items) < LOOP_LENGTH:
        return None
    tail = items[-LOOP_LENGTH:]
    return next((each for each in range(1, LONGEST_PERIOD + 1) if tail[each:] == tail[:-each]), None)


def looping[T: Hashable](items: Sequence[T]) -> bool:
    return _period(items) is not None


def without_loop[T: Hashable](items: Sequence[T]) -> Sequence[T]:
    period = _period(items)
    if period is None:
        return items
    start = len(items) - LOOP_LENGTH
    while start > 0 and items[start - 1] == items[start - 1 + period]:
        start -= 1
    return items[: start + period]
