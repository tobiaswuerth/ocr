from collections.abc import Iterable, Iterator

import pikepdf
from pikepdf import ContentStreamInlineImage, ContentStreamInstruction, Name, Operator

INVISIBLE = 3
SHOWING = frozenset({"Tj", "TJ", "'", '"'})
NEXT_LINE = "T*"

type Instruction = ContentStreamInstruction | ContentStreamInlineImage


def _mode(operands: list[pikepdf.Object]) -> int:
    try:
        return int(operands[0])
    except (IndexError, TypeError, ValueError):
        return 0


def _moved(instruction: ContentStreamInstruction) -> list[Instruction]:
    match str(instruction.operator):
        case "'":
            return [ContentStreamInstruction([], Operator(NEXT_LINE))]
        case '"':
            word, char = list(instruction.operands)[:2]
            return [
                ContentStreamInstruction([word], Operator("Tw")),
                ContentStreamInstruction([char], Operator("Tc")),
                ContentStreamInstruction([], Operator(NEXT_LINE)),
            ]
        case _:
            return []


def visible(instructions: Iterable[Instruction]) -> tuple[list[Instruction], bool]:
    modes, kept, dropped = [0], list[Instruction](), False
    for each in instructions:
        if isinstance(each, ContentStreamInstruction):
            operator = str(each.operator)
            if operator == "q":
                modes.append(modes[-1])
            elif operator == "Q" and len(modes) > 1:
                _ = modes.pop()
            elif operator == "Tr":
                modes[-1] = _mode(list(each.operands))
            elif operator in SHOWING and modes[-1] == INVISIBLE:
                kept += _moved(each)
                dropped = True
                continue
        kept.append(each)
    return kept, dropped


def _forms(resources: pikepdf.Object | None) -> Iterator[pikepdf.Stream]:
    if not isinstance(resources, pikepdf.Dictionary):
        return
    objects = resources.get(Name.XObject)
    if not isinstance(objects, pikepdf.Dictionary):
        return
    for each in objects.values():
        if isinstance(each, pikepdf.Stream) and each.get(Name.Subtype) == Name.Form:
            yield each


# A walk with a list, not recursion: a PDF may nest forms thousands deep.
def _strip_forms(resources: pikepdf.Object | None, seen: set[tuple[int, int]]) -> bool:
    dropped, waiting = False, [resources]
    while waiting:
        for form in _forms(waiting.pop()):
            if form.objgen in seen:
                continue
            seen.add(form.objgen)
            kept, changed = visible(pikepdf.parse_content_stream(form))
            if changed:
                form.write(pikepdf.unparse_content_stream(kept))
                dropped = True
            waiting.append(form.get(Name.Resources))
    return dropped


def strip_invisible_text(pdf: pikepdf.Pdf) -> bool:
    seen: set[tuple[int, int]] = set()
    dropped = False
    for page in pdf.pages:
        kept, changed = visible(pikepdf.parse_content_stream(page))
        if changed:
            page.obj.Contents = pdf.make_stream(pikepdf.unparse_content_stream(kept))
            dropped = True
        dropped = _strip_forms(page.resources, seen) or dropped
    return dropped
