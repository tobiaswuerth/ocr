import gc
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import final

from ocrlayer.app.events import Event, Loaded, Loading
from ocrlayer.app.ports import Pages, Reader
from ocrlayer.core.settings import Settings

FIRST_BATCH = 1


@final
class LazyReader:
    """Loads its model on first use, in the thread that reads: the pipeline's own thread stays free meanwhile."""

    __slots__ = ("_load", "_loaded", "_lock", "_notify", "_settings", "longest", "model")

    def __init__(
        self,
        model: str,
        longest: int,
        load: Callable[[Settings], Reader],
        notify: Callable[[Event], None],
        settings: Settings,
    ) -> None:
        self.model, self.longest, self._load, self._notify, self._settings = model, longest, load, notify, settings
        self._loaded: Reader | None = None
        self._lock = threading.Lock()

    def _reader(self) -> Reader:
        with self._lock:
            loaded, settings = self._loaded, self._settings
        if loaded is not None:
            return loaded
        self._notify(Loading(self.model))
        began = time.perf_counter()
        reader = self._load(settings)
        self._notify(Loaded(self.model, reader.device, reader.batch, time.perf_counter() - began))
        with self._lock:
            if self._settings == settings:
                self._loaded = reader
        return reader

    def use(self, device: str) -> None:
        with self._lock:
            self._settings = replace(self._settings, device=device)
            stale = self._loaded is not None and self._loaded.device != device
            if stale:
                self._loaded = None
        if stale:
            # A model's engine refers to itself, so only the cyclic collector frees its memory, and soon is not enough:
            # the next model may load onto the same GPU.
            _ = gc.collect()

    @property
    def device(self) -> str:
        return self._reader().device

    @property
    def batch(self) -> int:
        with self._lock:
            loaded = self._loaded
        return FIRST_BATCH if loaded is None else loaded.batch

    def read(self, pages: Pages, /) -> None:
        self._reader().read(pages)
