# ocr-layers: notes for agents

PyPI `ocr-layers`, commands `ocr` and `ocr-ui`, import package `ocrlayer`, repository github.com/tobiaswuerth/ocr.

- Gate: `uv run --locked --only-group gate nox` (sessions lint, types, tests-3.12, tests-3.15, lowest, package, gpu;
  CI runs all but gpu, and tests on every supported Python and platform). Green means it exited 0.
- Supported: Python 3.12 to 3.15 on Linux (x86_64, arm64), macOS (arm64) and Windows (x86_64).
- Layers (import-linter, pyproject.toml): `interfaces` over `app` over `pdf` and `inference` over `core`. The core
  does no I/O: it imports only the standard-library modules and names listed in `tools/check_core.py`
  (`python -m tools core`), a list a new import must be added to. pypdfium2 lives in `pdf.pages`, pikepdf in `pdf.draft`
  and `pdf.stripping`, torch and transformers in `inference`, pywebview in `interfaces.ui.window` and
  `interfaces.ui.app`: import-linter's contracts forbid each to the whole package and name its owners in
  `ignore_imports`, so a new module may not import it until it is named there.
- The real model never runs in the gate: `tests/support/tiny.py` builds a tiny LightOnOCR from scratch, and
  `tests/support/fakes.py` reads pages by their background shade.
- Tests run in a home of their own; `tests/support/stores.py` fails a test that opens a PDF outside the temporary
  folders or lists a folder of the real home. Before a release, `scripts/smoke.py` runs every command with the real
  model (docs/CONTRIBUTING.md, Releasing).
- Generated: `src/ocrlayer/pdf/glyphless.ttf` is made by `python -m tools font --write`, and the icon
  (`interfaces/ui/static/icon.png`, `icon.ico`) and `docs/header.svg` by `python -m tools art --write`; never edit them.
- Ruff rule COM812 is off: it conflicts with the formatter.
- Decisions of the owner:
  - Ruff D (docstrings restate the code) and CPY001 (the license is in LICENSE) off.
  - Ruff N802 off in `typings/` alone: stubs spell the libraries' names; `tests/tools/test_stubs.py` checks them.
  - Python 3.15 is supported; pytest ignores the DeprecationWarning `kernels` raises there for three of its classes,
    each by its text.
  - pytest ignores PyTorch's warning that a virtual Mac's GPU lacks Metal 2.0, by its text: GitHub's macOS runners
    raise it when transformers is imported.
  - `src/ocrlayer/inference/cuda.py` runs only on an NVIDIA GPU: the other sessions leave it out of coverage, and the
    local `gpu` session tests it on the real GPU and covers it in full. Keep every CUDA-only line in that module.
