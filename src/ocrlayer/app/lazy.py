import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import final

from ocrlayer.app.events import Event, Loaded, Loading, Released
from ocrlayer.app.ports import Closable, Pages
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
        load: Callable[[Settings], Closable],
        notify: Callable[[Event], None],
        settings: Settings,
    ) -> None:
        self.model, self.longest, self._load, self._notify, self._settings = model, longest, load, notify, settings
        self._loaded: Closable | None = None
        self._lock = threading.Lock()

    def _reader(self) -> Closable:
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
            stale = self._loaded if self._loaded is not None and self._loaded.device != device else None
            if stale is not None:
                self._loaded = None
        if stale is not None:
            stale.close()

    def release(self) -> None:
        """Lets the model go, to free its memory; the next read loads it again. Called only between reads."""
        with self._lock:
            held, self._loaded = self._loaded, None
        if held is not None:
            held.close()
            self._notify(Released(self.model))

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
