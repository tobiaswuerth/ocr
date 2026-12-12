# Contributing

## The gate

`uv run --locked --only-group gate nox` runs every check; CI runs the same sessions (`.github/workflows/ci.yml`)
and its one required check, `gate`, passes only when all of them did.

- `lint`: pre-commit on every file: ruff (every rule) and ruff format, prettier, Biome (every rule group) for the dashboard's page, gitleaks, codespell, actionlint, zizmor, validate-pyproject, the workflows' schemas; module and class size, immutable module values, dead code and duplicated functions (`tools/`); the generated font; import-linter's architecture contracts.
- `types`: basedpyright in its strictest mode over code, tests and tools, for Linux, macOS and Windows at the oldest and newest Python.
- `tests-3.12` to `tests-3.15`: every test in parallel, each with a time limit, warnings as errors, 100% line and branch coverage.
- `lowest`: the tests with the lowest versions of the dependencies `pyproject.toml` allows.
- `package`: builds the sources and the wheel, checks what they hold and `twine check`s them, installs the wheel into a clean environment and runs `ocr` there on a PDF, which must not load the model.

Every scenario in `tests/scenarios` runs through the real entry points (`ocrlayer.interfaces.cli.main` and
`ocrlayer.interfaces.ui.app.main`) with a fake model; `tests/unit/inference/test_tiny_model.py` runs the real
transformers classes on a tiny model built from scratch, so no test downloads anything.

## Design

- `core`: what a page is (blocks, boxes, glyphs), which pages need reading, which OCR blocks the page's own text
  already holds, how text is laid out invisibly. Pure functions, no I/O.
- `pdf`: pikepdf removes earlier OCR layers and writes the new one with a glyphless font whose ToUnicode map is made
  for each document; pypdfium2 renders pages and reads their own text and pictures.
- `inference`: LightOnOCR-3-1B through transformers. Each image is encoded on its own and the decoding is batched,
  which keeps the memory of a batch linear in its size; a page that starts to loop is stopped and cut back.
- `app`: the pipeline. The PDF thread renders pages ahead while a single worker thread runs the model on batches of
  pages of similar ink, so the pages of a batch end at about the same time.
- `interfaces`: the CLI and the dashboard (pywebview: the system's web view, HTML and CSS, no JavaScript of ours).

## Speed

LightOnOCR-3 comes in three sizes. The 0.8B and 4B models use Qwen3.5's hybrid linear attention, whose fast
kernels need Triton: without them a page takes minutes, and with them transformers still recomputed every step
when decoding a batch (measured on an RTX 4090 with transformers 5.27). The 1B model uses plain attention and runs
everywhere: 42 tokens a second for one page and about 600 for 16 pages at once on an RTX 4090, at 84.5 on
olmOCR-Bench against 85.5 for the 0.8B and 86.3 for the 4B.

## Releasing

1. Once, on PyPI: add a trusted publisher for this repository, workflow `release.yml`, environment `pypi`.
2. Raise `version` in `pyproject.toml` and move the changelog's entries under `## [X.Y.Z] - YYYY-MM-DD`.
3. Merge to `main`. When CI passes on that commit, `.github/workflows/release.yml` builds the sources and the wheel,
   publishes them to PyPI and makes a tagged GitHub release with the changelog's section as its notes.
