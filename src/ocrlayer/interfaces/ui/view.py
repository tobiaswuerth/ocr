import math
from html import escape
from types import MappingProxyType

from ocrlayer.core.naming import output_of
from ocrlayer.core.phases import Phase
from ocrlayer.interfaces.ui.board import FileRow, RunRow, Snapshot, Status

MOST_ROWS = 200
MOST_TITLE_PATHS = 3
MINUTE = 60
ROUNDING_SECONDS = 10
FEWEST_PACED = 2
EMPTY = '<p class="empty">Nothing read yet. Drop a PDF or a folder above.</p>'
LOOKING = "looking for PDFs…"
NO_PDFS = "no PDFs found"
WORKING = frozenset({Status.READING, Status.WRITING})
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
            return f"{row.read}/{row.reading} pages read" + (
                f" · {row.pages - row.reading} with text already" if row.pages > row.reading else ""
            )
        case Status.WRITING:
            return f"→ {output_of(row.path).name}"
        case Status.DONE:
            return f"→ {row.note}"
        case Status.SKIPPED | Status.FAILED:
            return row.note
        case Status.CANCELLED:
            return "left as it was"
        case _:
            return ""


def _waiting(row: FileRow, phase: str) -> str:
    return " waiting" if row.status is Status.READING and phase != Phase.READING else ""


def _pill(row: FileRow, phase: str) -> str:
    said = phase if row.status is Status.READING else row.status
    return f'<span class="pill {row.status}{_waiting(row, phase)}">{said}</span>'


def _file(row: FileRow, phase: str) -> str:
    waiting = _waiting(row, phase)
    bar = _bar(row.read, row.reading, waiting=bool(waiting)) if row.status in WORKING else ""
    return (
        f'<li class="file {row.status}{waiting}" title="{escape(str(row.path))}">'
        f'<span class="name">{escape(row.path.name)}</span>'
        f'<span class="detail">{escape(_detail(row))}</span>{_pill(row, phase)}{bar}</li>'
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
    if not rows:
        return NO_PDFS if run.finished else LOOKING
    read, reading = run.pages
    failed = sum(row.status is Status.FAILED for row in rows)
    cancelled = sum(row.status is Status.CANCELLED for row in rows)
    return (
        f"{run.ended}/{len(rows)} files"
        + (f" · {read}/{reading} pages" if reading else "")
        + _pace(run)
        + (f' · <span class="bad">{failed} failed</span>' if failed else "")
        + (f" · {cancelled} cancelled" if cancelled else "")
    )


def _cancel(run: RunRow) -> str:
    return "" if run.finished else f'<button class="cancel" type="button" data-cancel="{run.number}">Cancel</button>'


def _bar_of(run: RunRow, phase: str) -> str:
    started = any(row.status is not Status.QUEUED for row in run.files.values())
    return _run_bar(run, phase) if started and not run.finished else ""


def _single(run: RunRow, row: FileRow, phase: str) -> str:
    state = "finished" if run.finished else "active"
    return (
        f'<section class="run {state} single {row.status}{_waiting(row, phase)}"><header>'
        f'<h2 title="{escape(str(row.path))}">{escape(row.path.name)}</h2>'
        f'<span class="count">{escape(_detail(row))}{_pace(run)}</span>{_pill(row, phase)}{_cancel(run)}</header>'
        f"{_bar_of(run, phase)}</section>"
    )


def _many(run: RunRow, phase: str) -> str:
    rows = list(run.files.values())
    shown = "".join(_file(row, phase) for row in rows[:MOST_ROWS])
    hidden = f'<li class="more">and {len(rows) - MOST_ROWS} more files</li>' if len(rows) > MOST_ROWS else ""
    listed = f"<ul>{shown}{hidden}</ul>" if rows else ""
    state = "finished" if run.finished else "active"
    return (
        f'<section class="run {state}"><header><h2>{escape(_title(run))}</h2>'
        f'<span class="count">{_counts(run)}</span>{_cancel(run)}</header>{_bar_of(run, phase)}{listed}</section>'
    )


def _run(run: RunRow, phase: str) -> str:
    rows = list(run.files.values())
    if len(rows) == 1 and run.paths == (rows[0].path,):
        return _single(run, rows[0], phase)
    return _many(run, phase)


def runs_html(snapshot: Snapshot) -> str:
    return "".join(_run(run, snapshot.phase) for run in snapshot.runs) or EMPTY


def busy(snapshot: Snapshot) -> bool:
    return any(not run.finished for run in snapshot.runs)


def devices_html(usable: tuple[str, ...]) -> str:
    return "".join(
        f'<option value="{name}"{" selected" if index == 0 else ""}>{DEVICE_NAMES.get(name, name)}</option>'
        for index, name in enumerate(usable)
    )
