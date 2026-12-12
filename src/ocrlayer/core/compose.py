from ocrlayer.core.blocks import blocks_of
from ocrlayer.core.geometry import Frame
from ocrlayer.core.layout import Line, lines
from ocrlayer.core.pages import Page, added, layer_text


def page_lines(output: str, page: Page, frame: Frame) -> tuple[Line, ...]:
    kept = added(blocks_of(output), page)
    return tuple(
        line for block in kept for line in lines(layer_text(block), frame.points(block.box), wrap=not block.picture)
    )
