import time
from collections.abc import Callable
from dataclasses import replace
from typing import final

from ocrlayer.app.events import Event, Loaded, Loading
from ocrlayer.app.ports import Pages, Reader
from ocrlayer.core.settings import Settings


@final
class LazyReader:
    __slots__ = ("_load", "_loaded", "_notify", "_settings", "model")

    def __init__(
        self, model: str, load: Callable[[Settings], Reader], notify: Callable[[Event], None], settings: Settings
    ) -> None:
        self.model, self._load, self._notify, self._settings = model, load, notify, settings
        self._loaded: Reader | None = None

    def _reader(self) -> Reader:
        if self._loaded is None:
            self._notify(Loading(self.model))
            began = time.perf_counter()
            reader = self._load(self._settings)
            self._notify(Loaded(self.model, reader.device, reader.batch, time.perf_counter() - began))
            self._loaded = reader
        return self._loaded

    def use(self, device: str) -> None:
        self._settings = replace(self._settings, device=device)
        if self._loaded is not None and self._loaded.device != device:
            self._loaded = None

    @property
    def device(self) -> str:
        return self._reader().device

    @property
    def longest(self) -> int:
        return self._reader().longest

    @property
    def batch(self) -> int:
        return self._reader().batch

    def read(self, pages: Pages, /) -> None:
        self._reader().read(pages)
