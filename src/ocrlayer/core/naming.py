from pathlib import PurePath

SUFFIX = "_OCR"
PDF = ".pdf"


def is_pdf(path: PurePath) -> bool:
    return path.suffix.lower() == PDF


def is_output(path: PurePath) -> bool:
    return is_pdf(path) and path.stem.casefold().endswith(SUFFIX.casefold())


def output_of[P: PurePath](source: P) -> P:
    return source.with_name(f"{source.stem}{SUFFIX}{source.suffix}")
