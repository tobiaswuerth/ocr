from typing import Protocol

from PIL import Image

from ocrlayer.core.phases import Phase


class Pages(Protocol):
    @property
    def stopped(self) -> bool: ...

    @property
    def expected(self) -> int: ...

    def take(self) -> tuple[int, Image.Image] | None: ...

    def give(self, key: int, text: str, /) -> None: ...

    def wanted(self, key: int, /) -> bool: ...

    def tell(self, phase: Phase, /) -> None: ...


class Reader(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def longest(self) -> int: ...

    @property
    def batch(self) -> int: ...

    def read(self, pages: Pages, /) -> None: ...


class Closable(Reader, Protocol):
    def close(self) -> None: ...


class Switching(Reader, Protocol):
    def use(self, device: str, /) -> None: ...

    def release(self) -> None: ...
