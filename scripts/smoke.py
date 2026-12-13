"""Smoke test of ocr-layers with the real model: run it before a release, with the Python of the environment to try.

    .nox/gpu/Scripts/python scripts/smoke.py      (Windows; .nox/gpu/bin/python elsewhere)

The gpu session's environment has a CUDA build of PyTorch, which reads the five pages in a minute; `uv run` takes the
project's CPU build, which takes minutes a page. The command line runs here, through the function `ocr` calls; the
dashboard runs as a process of its own. Every file it makes is fictional and lives in a temporary folder it removes.
"""

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

from ocrlayer.interfaces.cli import main as ocr

TYPED = ("Smoke test of ocr-layers", "The river ran past the old stone garden.", "Seven lanterns lit the bridge.")
NATIVE = "This page was typeset and holds all of its own text"
READ = "river"
UI_SECONDS = 8
STOP_SECONDS = 10


def typed(path: Path) -> Path:
    page = Image.new("RGB", (1240, 1754), "white")
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(size=36)
    for at, line in enumerate(TYPED):
        draw.text((120, 160 + 80 * at), line, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path, "PDF", resolution=150)
    return path


def born_digital(path: Path) -> Path:
    with pikepdf.new() as pdf:
        font = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
        contents = pdf.make_stream(f"BT /F 12 Tf 72 700 Td ({NATIVE}) Tj ET".encode())
        resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F=font))
        box = pikepdf.Array([0, 0, 612, 792])
        page = pikepdf.Dictionary(Type=pikepdf.Name.Page, MediaBox=box, Resources=resources, Contents=contents)
        pdf.pages.append(pikepdf.Page(page))
        pdf.save(path)
    return path


def encrypted(path: Path) -> Path:
    plain = typed(path.with_name("plain.tmp.pdf"))
    with pikepdf.open(plain) as pdf:
        pdf.save(path, encryption=pikepdf.Encryption(owner="owner", user=""))
    plain.unlink()
    return path


def text_of(path: Path) -> str:
    document = pdfium.PdfDocument(path)
    try:
        return "\n".join(page.get_textpage().get_text_range() for page in document)
    finally:
        document.close()


def shelf(root: Path) -> None:
    _ = typed(root / "scan.pdf")
    _ = typed(root / "notes" / "deep" / "lecture.pdf")
    _ = born_digital(root / "paper.pdf")
    _ = encrypted(root / "locked.pdf")
    _ = shutil.copyfile(typed(root / "done.pdf"), root / "done_OCR.pdf")


def ran(*arguments: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = ocr(list(arguments), out=out)
    return code, out.getvalue()


def checks_of_ocr(root: Path) -> list[tuple[str, bool]]:
    (version, versioned), (helped, help_text) = ran("--version"), ran("--help")
    with contextlib.chdir(root):
        first, said = ran(".")
        _, again = ran(".")
    lines = said.splitlines()
    return [
        ("ocr --version names ocr-layers", version == 0 and "ocr-layers" in versioned),
        ("ocr --help explains the _OCR copies", helped == 0 and "_OCR.pdf" in help_text),
        ("a folder run counts what it wrote, skipped and failed", lines[-1:] == ["3 written, 1 skipped, 1 failed"]),
        ("a folder run with a failed file exits 1", first == 1),
        ("the scanned page is read", READ in text_of(root / "scan_OCR.pdf")),
        ("subfolders are searched", READ in text_of(root / "notes" / "deep" / "lecture_OCR.pdf")),
        ("born-digital text is kept as it is", NATIVE in text_of(root / "paper_OCR.pdf")),
        ("a file with an _OCR sibling is skipped", "skipped done.pdf: it has an OCR output already" in said),
        ("an encrypted file fails alone", any(line.startswith("failed locked.pdf: it is encrypted") for line in lines)),
        ("a second run reads nothing new", again.splitlines()[-1:] == ["0 written, 4 skipped, 1 failed"]),
    ]


def ui_starts() -> bool:
    process = subprocess.Popen([sys.executable, "-c", "from ocrlayer.interfaces.ui.app import main; main()"])
    try:
        time.sleep(UI_SECONDS)
        return process.poll() is None
    finally:
        process.kill()
        _ = process.wait(STOP_SECONDS)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ocr-smoke-") as made:
        root = Path(made)
        shelf(root)
        results = [*checks_of_ocr(root), ("ocr-ui opens its window and keeps it open", ui_starts())]
    for name, passed in results:
        _ = sys.stdout.write(f"{'ok  ' if passed else 'FAIL'} {name}\n")
    return 0 if all(passed for _, passed in results) else 1


if __name__ == "__main__":
    sys.exit(main())
