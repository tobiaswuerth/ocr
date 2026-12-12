from html import escape

from ocrlayer.interfaces.ui.board import FileRow, RunRow, Snapshot, Status

MOST_ROWS = 200
MOST_TITLE_PATHS = 3
EMPTY = '<p class="empty">Nothing read yet. Drop a PDF or a folder above.</p>'


def _share(done: int, total: int) -> float:
    return 100 * done / total if total else 100.0


def _bar(done: int, total: int) -> str:
    return f'<div class="bar"><span style="width:{_share(done, total):.1f}%"></span></div>'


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
        case _:
            return "waiting"


def _file(row: FileRow) -> str:
    bar = _bar(row.read, row.reading) if row.status in {Status.READING, Status.WRITING} else ""
    return (
        f'<li class="file {row.status}" title="{escape(str(row.path))}">'
        f'<span class="name">{escape(row.path.name)}</span>'
        f'<span class="pill">{row.status}</span>'
        f'<span class="detail">{escape(_detail(row))}</span>{bar}</li>'
    )


def _run_bar(run: RunRow) -> str:
    read, reading = run.pages
    if reading:
        return _bar(read, reading)
    return _bar(run.ended, len(run.files)) if run.files else _bar(0, 1)


def _run(run: RunRow) -> str:
    rows = list(run.files.values())
    read, reading = run.pages
    shown = "".join(map(_file, rows[:MOST_ROWS]))
    hidden = f'<li class="more">and {len(rows) - MOST_ROWS} more files</li>' if len(rows) > MOST_ROWS else ""
    state = "finished" if run.finished else "active"
    failed = sum(row.status == Status.FAILED for row in rows)
    pages = f" · {read} of {reading} pages" if reading else ""
    problems = f' · <span class="bad">{failed} failed</span>' if failed else ""
    return (
        f'<section class="run {state}"><header><h2>{escape(_title(run))}</h2>'
        f'<span class="count">{run.ended} of {len(rows)} files{pages}{problems}</span></header>'
        f"{_run_bar(run) if not run.finished else ''}<ul>{shown}{hidden}</ul></section>"
    )


def runs_html(snapshot: Snapshot) -> str:
    return "".join(map(_run, snapshot.runs)) or EMPTY
