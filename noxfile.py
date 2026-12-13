import os
import tomllib
from pathlib import Path
from typing import cast

import nox

nox.options.default_venv_backend = "uv"
nox.options.error_on_missing_interpreters = True
nox.options.reuse_venv = "yes"
nox.options.stop_on_first_error = True
nox.options.sessions = ("lint", "types", "tests-3.12", "tests-3.15", "lowest", "package", "gpu")

OLDEST = "3.12"
PYTHONS = ("3.12", "3.13", "3.14", "3.15")
PLATFORMS = ("Linux", "Darwin", "Windows")
MOST_WORKERS = 8
WORKERS = str(min(MOST_WORKERS, os.cpu_count() or 1))
TWINE = "twine@7.0.0"
CUDA_BUILDS = ("torch", "torchvision")
GPU_TIMEOUT = "300"
BORN_DIGITAL = """
import pikepdf, sys
from pikepdf import Array, Dictionary, Name
with pikepdf.new() as pdf:
    font = Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)
    page = Dictionary(
        Type=Name.Page,
        MediaBox=Array([0, 0, 612, 792]),
        Resources=Dictionary(Font=Dictionary(F=font)),
        Contents=pdf.make_stream(b"BT /F 12 Tf 72 700 Td (This page was typeset and holds all of its own text) Tj ET"),
    )
    pdf.pages.append(pikepdf.Page(page))
    pdf.save(sys.argv[1])
"""


def synced(session: nox.Session, *also: str) -> None:
    _ = session.run_install(
        "uv",
        "sync",
        "--locked",
        *also,
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
        external=True,
    )


def said(session: nox.Session, *command: str) -> str:
    output = session.run(*command, external=True, silent=True)
    return output.strip() if isinstance(output, str) else ""


@nox.session(python=OLDEST)
def lint(session: nox.Session) -> None:
    synced(session)
    if unknown := said(session, "git", "ls-files", "--others", "--exclude-standard"):
        session.error(f"git neither tracks nor ignores these, and the hooks check tracked files alone:\n{unknown}")
    _ = session.run("pre-commit", "run", "--all-files", "--show-diff-on-failure")
    _ = session.run("lint-imports")


@nox.session(python=OLDEST)
def types(session: nox.Session) -> None:
    synced(session)
    python = str(Path(session.bin) / ("python.exe" if os.name == "nt" else "python"))
    for platform in PLATFORMS:
        for version in (OLDEST, PYTHONS[-1]):
            _ = session.run(
                "basedpyright", "--pythonpath", python, "--pythonplatform", platform, "--pythonversion", version
            )


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    synced(session)
    _ = session.run("pytest", "-q", "-n", WORKERS, "--cov", "--durations=10")


@nox.session(python=OLDEST, reuse_venv=False)
def lowest(session: nox.Session) -> None:
    session.install("--resolution=lowest-direct", "--group=dev", "--group=gate", "-e", ".")
    _ = session.run("pytest", "-q", "-n", WORKERS)


@nox.session(python=OLDEST)
def package(session: nox.Session) -> None:
    synced(session)
    work = Path(session.create_tmp())
    dist, clean, sample = work / "dist", work / "clean", work / "sample"
    _ = session.run("uv", "build", "--clear", f"--out-dir={dist}", external=True)
    _ = session.run("python", "-m", "tools", "release", "notes", silent=True)
    _ = session.run("python", "-m", "tools", "release", "files", str(dist))
    _ = session.run("python", "-m", "tools", "package", str(dist))
    _ = session.run(
        "uv", "tool", "run", TWINE, "check", "--strict", *map(str, dist.glob("ocr_layers-*")), external=True
    )
    _ = session.run("uv", "venv", "--clear", f"--python={OLDEST}", str(clean), external=True)
    scripts = clean / ("Scripts" if os.name == "nt" else "bin")
    (wheel,) = dist.glob("*.whl")
    install = ("uv", "pip", "install", f"--python={clean}", "--torch-backend=cpu", str(wheel))
    _ = session.run(*install, external=True)
    _ = session.run(str(scripts / "ocr"), "--version", external=True)
    _ = session.run(str(scripts / "ocr"), "--help", external=True, silent=True)
    sample.mkdir(exist_ok=True)
    source = sample / "paper.pdf"
    (sample / "paper_OCR.pdf").unlink(missing_ok=True)
    _ = session.run(str(scripts / "python"), "-c", BORN_DIGITAL, str(source), external=True)
    said = session.run(str(scripts / "ocr"), str(source), external=True, silent=True)
    if not isinstance(said, str) or "loading" in said:
        session.error(f"the installed ocr loaded the model for a page with text of its own:\n{said}")
    if not (sample / "paper_OCR.pdf").is_file():
        session.error("the installed ocr wrote no paper_OCR.pdf")


def locked(name: str) -> str:
    packages = cast("list[dict[str, str]]", tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))["package"])
    version = next(each["version"] for each in packages if each["name"] == name)
    return version.split("+")[0]


@nox.session(python=OLDEST)
def gpu(session: nox.Session) -> None:
    exported = Path(session.create_tmp()) / "locked.txt"
    skipped = [option for name in CUDA_BUILDS for option in ("--no-emit-package", name)]
    command = ("uv", "export", "--locked", "--no-hashes", "--no-emit-project", *skipped, f"--output-file={exported}")
    _ = session.run(*command, external=True, silent=True)
    session.install("-r", str(exported))
    session.install("--torch-backend=auto", *(f"{name}=={locked(name)}" for name in CUDA_BUILDS))
    session.install("--no-deps", "-e", ".")
    tests = ("pytest", "tests/gpu", "-q", "-m", "gpu", f"--timeout={GPU_TIMEOUT}")
    _ = session.run(*tests, "--cov=ocrlayer.inference.cuda", "--cov-config=tests/gpu/coverage.toml")
