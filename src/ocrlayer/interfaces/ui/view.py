import math
from html import escape
from types import MappingProxyType

from ocrlayer.core.phases import Phase
from ocrlayer.interfaces.ui.board import FileRow, RunRow, Snapshot, Status

MOST_ROWS = 200
MOST_TITLE_PATHS = 3
MINUTE = 60
ROUNDING_SECONDS = 10
FEWEST_PACED = 2
EMPTY = '<p class="empty">Nothing read yet. Drop a PDF or a folder above.</p>'
DEVICE_NAMES = MappingProxyType({"cuda": "GPU (CUDA)", "mps": "GPU (Apple)", "cpu": "CPU"})


def _share(done: int, total: int) -> float:
    return 100 * done / total if total else 100.0


def _bar(done: int, total: int, *, waiting: bool) -> str:
    kind = "bar waiting" if waiting else "bar"
    share = _share(done, total)
    return (
        f'<div class="{kind}" role="progressbar" aria-valuenow="{share:.0f}" aria-valuemin="0" aria-valuemax="100">'
        f'<span style="width:{share:.1f}%"></span></div>'
    )


def left(seconds: float) -> str:
    if seconds < MINUTE:
        return f"about {math.ceil(seconds / ROUNDING_SECONDS) * ROUNDING_SECONDS} s left"
    minutes = math.ceil(seconds / MINUTE)
    hours, rest = divmod(minutes, MINUTE)
    return f"about {hours} h {rest} min left" if hours else f"about {minutes} min left"


def _title(run: RunRow) -> str:
    names = [path.name or str(path) for path in run.paths[:MOST_TITLE_PATHS]]
    more = len(run.paths) - len(names)
    return ", ".join(names) + (f" and {more} more" if more > 0 else "")


def _detail(row: FileRow) -> str:
    match row.status:
        case Status.READING:
            return f"{row.read} of {row.reading} pages read" + (
                f" · {row.pages - row.reading} with text already" if row.pages > row.reading else ""
            )
        case Status.WRITING:
            return "writing"
        case Status.DONE:
            return f"→ {row.note}"
        case Status.SKIPPED | Status.FAILED:
            return row.note
        case Status.CANCELLED:
            return "left as it was"
        case _:
            return "waiting"


def _file(row: FileRow, phase: str) -> str:
    working = row.status in {Status.READING, Status.WRITING}
    waiting = row.status is Status.READING and phase != Phase.READING
    bar = _bar(row.read, row.reading, waiting=waiting) if working else ""
    pill = phase if row.status is Status.READING else row.status
    return (
        f'<li class="file {row.status}{" waiting" if waiting else ""}" title="{escape(str(row.path))}">'
        f'<span class="name">{escape(row.path.name)}</span>'
        f'<span class="pill">{pill}</span>'
        f'<span class="detail">{escape(_detail(row))}</span>{bar}</li>'
    )


def _pages_left(run: RunRow) -> float:
    rows = run.files.values()
    opened = [row.reading for row in rows if row.status is not Status.QUEUED]
    queued = sum(row.status is Status.QUEUED for row in rows)
    read, reading = run.pages
    return reading - read + queued * sum(opened) / max(len(opened), 1)


def _pace(run: RunRow) -> str:
    if run.finished or run.began is None or run.paced < FEWEST_PACED or run.latest <= run.began:
        return ""
    per_second = (run.paced - 1) / (run.latest - run.began)
    return f" · {round(per_second * MINUTE, 1):g} pages/min · {left(_pages_left(run) / per_second)}"


def _run_bar(run: RunRow, phase: str) -> str:
    read, reading = run.pages
    waiting = phase != Phase.READING
    if reading:
        return _bar(read, reading, waiting=waiting)
    return _bar(run.ended, len(run.files), waiting=waiting) if run.files else _bar(0, 1, waiting=waiting)


def _counts(run: RunRow) -> str:
    rows = list(run.files.values())
    read, reading = run.pages
    failed = sum(row.status is Status.FAILED for row in rows)
    cancelled = sum(row.status is Status.CANCELLED for row in rows)
    return (
        f"{run.ended} of {len(rows)} files"
        + (f" · {read} of {reading} pages" if reading else "")
        + _pace(run)
        + (f' · <span class="bad">{failed} failed</span>' if failed else "")
        + (f" · {cancelled} cancelled" if cancelled else "")
    )


def _run(run: RunRow, phase: str) -> str:
    rows = list(run.files.values())
    shown = "".join(_file(row, phase) for row in rows[:MOST_ROWS])
    hidden = f'<li class="more">and {len(rows) - MOST_ROWS} more files</li>' if len(rows) > MOST_ROWS else ""
    state = "finished" if run.finished else "active"
    cancel = "" if run.finished else f'<button class="cancel" type="button" data-cancel="{run.number}">Cancel</button>'
    return (
        f'<section class="run {state}"><header><h2>{escape(_title(run))}</h2>{cancel}'
        f'<span class="count">{_counts(run)}</span></header>'
        f"{_run_bar(run, phase) if not run.finished else ''}<ul>{shown}{hidden}</ul></section>"
    )


def runs_html(snapshot: Snapshot) -> str:
    return "".join(_run(run, snapshot.phase) for run in snapshot.runs) or EMPTY


def busy(snapshot: Snapshot) -> bool:
    return any(not run.finished for run in snapshot.runs)


def devices_html(usable: tuple[str, ...]) -> str:
    return "".join(
        f'<option value="{name}"{" selected" if index == 0 else ""}>{DEVICE_NAMES.get(name, name)}</option>'
        for index, name in enumerate(usable)
    )
