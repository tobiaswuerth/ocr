import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import final, override

TABLE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
CELLS = frozenset({"td", "th"})
ENDING = CELLS | frozenset({"tr", "table"})
SPANS = ("colspan", "rowspan")
BREAK = "<br>"
SPACES = re.compile(r"[ \t\r\n]+")
# A tag as the model writes one: a name, then attributes that each have a value.
ATTRIBUTE = r"""\s+[A-Za-z_:][-A-Za-z0-9_:.]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+)"""
NO_TAG = re.compile(rf"<(?!/?[A-Za-z][A-Za-z0-9]*(?:{ATTRIBUTE})*\s*/?>)")
ONE = "1"


@dataclass(frozen=True, slots=True)
class Cell:
    text: str
    head: bool
    spans: tuple[tuple[str, str], ...]


@dataclass(slots=True)
class _Table:
    rows: list[list[Cell]] = field(default_factory=list[list[Cell]])
    text: list[str] | None = None
    head: bool = False
    spans: tuple[tuple[str, str], ...] = ()
    nested: bool = False
    depth: int = 0
    outside: list[str] = field(default_factory=list[str])


@final
class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.table = _Table()

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        table = self.table
        if tag == "table":
            table.depth += 1
            table.nested = table.nested or table.depth > 1
        elif tag == "tr":
            self._end_cell()
            table.rows.append([])
        elif tag in CELLS:
            self._end_cell()
            table.text, table.head = [], tag == "th"
            table.spans = tuple((name, value) for name, value in attrs if name in SPANS and value and value != ONE)
        elif tag == "br" and table.text is not None:
            table.text.append(BREAK)

    # The model leaves out end tags HTML allows to leave out: a cell or row ends where the next one starts.
    def _end_cell(self) -> None:
        table = self.table
        if table.text is not None:
            if not table.rows:
                table.rows.append([])
            words = SPACES.sub(" ", "".join(table.text)).strip()
            table.rows[-1].append(Cell(words.replace(f" {BREAK} ", BREAK), table.head, table.spans))
            table.text = None

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in ENDING:
            self._end_cell()

    # Text outside every cell, a caption say, is shown before the table, as browsers show it.
    @override
    def handle_data(self, data: str) -> None:
        if self.table.text is not None:
            self.table.text.append(data)
        else:
            self.table.outside.append(data)


def _markdown(rows: list[list[Cell]]) -> str:
    width = max(len(row) for row in rows)

    def line(row: list[Cell]) -> str:
        cells = [cell.text.replace("|", "\\|") for cell in row] + [""] * (width - len(row))
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(rows[0]), "| " + " | ".join(["---"] * width) + " |", *map(line, rows[1:])])


def _html(rows: list[list[Cell]]) -> str:
    def cell(each: Cell) -> str:
        tag = "th" if each.head else "td"
        spans = "".join(f' {name}="{html.escape(value)}"' for name, value in each.spans)
        return f"<{tag}{spans}>{html.escape(each.text, quote=False).replace('&lt;br&gt;', BREAK)}</{tag}>"

    return "<table>" + "".join("<tr>" + "".join(map(cell, row)) + "</tr>" for row in rows) + "</table>"


def _table(table: _Table) -> str:
    rows = [row for row in table.rows if row]
    if not rows:
        return ""
    before = SPACES.sub(" ", "".join(table.outside)).strip()
    shown = _html(rows) if any(cell.spans for row in rows for cell in row) else _markdown(rows)
    return f"{before}\n{shown}" if before else shown


# A sign that opens no tag is text: HTMLParser would take "<y" in "x<y" for a tag and drop the rest of the cell.
def _converted(found: re.Match[str]) -> str:
    reader = _Reader()
    reader.feed(NO_TAG.sub("&lt;", found.group()))
    reader.close()
    if reader.table.nested:
        return found.group()
    shown = _table(reader.table)
    whole, start, end = found.string, found.start(), found.end()
    before = "\n" if shown and start and whole[start - 1] != "\n" else ""
    after = "\n" if shown and end < len(whole) and whole[end] != "\n" else ""
    return f"{before}{shown}{after}"


def tables_as_markdown(text: str) -> str:
    return TABLE.sub(_converted, text)
