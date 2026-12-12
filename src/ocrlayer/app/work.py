from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True, slots=True)
class Work:
    job: int
    index: int
    image: Image.Image
    order: int
