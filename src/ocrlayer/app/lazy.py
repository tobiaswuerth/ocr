import time
from collections.abc import Callable, Sequence
from typing import final

from PIL import Image

from ocrlayer.app.events import Event, Loaded, Loading
from ocrlayer.app.ports import Reader


@final
class LazyReader:
    __slots__ = ("_load", "_loaded", "_notify", "model")

    def __init__(self, model: str, load: Callable[[], Reader], notify: Callable[[Event], None]) -> None:
        self.model, self._load, self._notify = model, load, notify
        self._loaded: Reader | None = None

    def _reader(self) -> Reader:
        if self._loaded is None:
            self._notify(Loading(self.model))
            began = time.perf_counter()
            reader = self._load()
            self._notify(Loaded(self.model, reader.device, reader.batch, time.perf_counter() - began))
            self._loaded = reader
        return self._loaded

    @property
    def device(self) -> str:
        return self._reader().device

    @property
    def longest(self) -> int:
        return self._reader().longest

    @property
    def batch(self) -> int:
        return self._reader().batch

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        return self._reader().read(images)
