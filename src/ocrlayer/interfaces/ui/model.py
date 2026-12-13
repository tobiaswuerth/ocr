from ocrlayer.inference.devices import devices
from ocrlayer.inference.reader import LONGEST, MODEL, loaded
from ocrlayer.interfaces.ui.app import Model


def parts() -> Model:
    return Model(MODEL, LONGEST, loaded, devices())
