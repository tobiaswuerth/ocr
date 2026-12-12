from collections.abc import Sequence
from typing import Protocol

from PIL import Image


class Reader(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def longest(self) -> int: ...

    @property
    def batch(self) -> int: ...

    def read(self, images: Sequence[Image.Image], /) -> list[str]: ...
