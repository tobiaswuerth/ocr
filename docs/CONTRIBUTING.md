# Contributing

## The gate

`uv run --locked --only-group gate nox` runs every check; CI runs the same sessions (`.github/workflows/ci.yml`)
and its one required check, `gate`, passes only when all of them did.

`main` takes changes only through pull requests, and only once `gate` has passed on a branch that is up to date
with `main` (a ruleset in the repository's settings): what merges is what was tested.

- `lint`: pre-commit on every file: ruff (every rule) and ruff format, prettier, Biome (every rule group) for the dashboard's page, gitleaks over every commit, codespell, actionlint, zizmor, validate-pyproject, the workflows' schemas; no inline suppression of a check; module and class size, immutable module values, dead code (modules, methods and class attributes) and duplicated functions, the standard-library allowlist of the core (`tools/`); the generated font, icon and README header; import-linter's architecture contracts.
- `types`: basedpyright in its strictest mode over code, tests and tools, for Linux, macOS and Windows at the oldest and newest Python.
- `tests-3.12` to `tests-3.15`: every test in parallel, each with a time limit, warnings as errors, 100% line and branch coverage.
- `lowest`: the tests with the lowest versions of the dependencies `pyproject.toml` allows.
- `gpu` (local only: CI's runners have no GPU): the CUDA-graph and flash-attention path on the GPU with a tiny model,
  the memory calibration, and the real model reading a typed page; it covers `inference/cuda.py`, which the other
  sessions leave out, in full.
- `package`: builds the sources and the wheel, checks what they hold and `twine check`s them, installs the wheel into a clean environment and runs `ocr` there on a PDF, which must not load the model.

Every scenario in `tests/scenarios` runs through the real entry points (`ocrlayer.interfaces.cli.main` and
`ocrlayer.interfaces.ui.app.main`) with a fake model; `tests/support/tiny.py` builds a tiny LightOnOCR from scratch, which
`tests/unit/inference` runs through the real transformers classes, so no test downloads anything.

The tests' helpers live in `tests/support`. Tests run in a home of their own, and a guard (`tests/support/stores.py`)
fails a test that opens a PDF outside the temporary folders or lists a folder of the real home: what ocr-layers reads
there is someone's documents.

Generated files are never edited by hand: `python -m tools font --write` makes the glyphless font, and
`python -m tools art --write` draws the app icon (`icon.png`, `icon.ico`) and `docs/header.svg` from one set of
shapes in `tools/art.py`.

On Windows, PyPI's PyTorch is a CPU build, so `uv run ocr-ui` in the repository runs the model on the CPU. To try
your changes on an NVIDIA GPU, install the checkout as an editable tool with a CUDA build:
`uv tool install --editable . --torch-backend auto`, then run `ocr-ui` or `ocr`.

## Design

- `core`: what a page is (blocks, boxes, glyphs), which pages need reading, which OCR blocks the page's own text
  already holds, how text is laid out invisibly. Pure functions, no I/O.
- `pdf`: pikepdf removes earlier OCR layers and writes the new one with a glyphless font whose ToUnicode map is made
  for each document; pypdfium2 renders pages and reads their own text and pictures.
- `inference`: LightOnOCR-3-1B through transformers' model classes, decoded by an engine of its own
  (`engine.py`): every page being read has a slot in a static key-value cache (`slots.py`), a page is prefilled
  into a free slot as soon as one is free, and all slots decode together, sixteen steps at a time, checked on the
  host for their end, a loop or their length. On CUDA the sixteen steps replay as one CUDA graph and attention runs
  through PyTorch's flash kernel, reading only each slot's filled part (`cuda.py`); elsewhere the same steps run
  eagerly with masked attention. `plan.py` sizes the slots to the device and decides when compiling the step pays:
  the reader measures its seconds per page over the first round of pages and compiles once the pages the app still
  expects (`app/outlook.py`) would save more than compiling costs.
- `app`: the pipeline. The PDF thread renders pages ahead into a queue that the reader's worker thread takes pages
  from whenever a slot frees up, and it writes each file as soon as all its pages are read.
- `interfaces`: the CLI and the dashboard (pywebview: the system's web view showing a page of HTML and CSS, which
  Python fills in through one-line scripts).

## Speed

LightOnOCR-3 comes in three sizes. The 0.8B and 4B models use Qwen3.5's hybrid linear attention, whose fast
kernels need Triton: without them a page takes minutes, and with them transformers still recomputed every step
when decoding a batch (measured on an RTX 4090 with transformers 5.27). The 1B model uses plain attention and runs
everywhere, at 84.5 on olmOCR-Bench against 85.5 for the 0.8B and 86.3 for the 4B.

Decoding a 1B model is bound by launching kernels and by reading the key-value cache, not by arithmetic. Measured on
an RTX 4090 (shared with another job), one decoding step for 16 pages took 31 to 59 ms with transformers' `generate`
and 10 ms replayed as a CUDA graph; with the cache at realistic lengths, flash attention runs at about 800 GB/s,
close to the card's bandwidth. On 48 pages (four kinds of dense scan, twelve times), the engine read 30.8 pages a
minute against 3.5 for batches of 16 through `generate`, with the same word recall against the pages' known text
(0.9827 both).

`torch.compile` (with Triton) makes one decoding step about 17% faster (8.4 against 10.15 ms for 16 pages), but
compiling it took 27 to 34 s the first time for a given number of slots, and 5 s once inductor had cached it;
compiling sixteen steps as one graph took 10 minutes. So the engine compiles one step, and only when the pages still
expected, at the measured pace, would save more than 35 s at 15% (`plan.worth_compiling`). For the 48-page book it
would have cost 5 s more than it saved; for a book of a few hundred pages it saves minutes.

## Releasing

1. Once, on PyPI: add a trusted publisher for this repository, workflow `release.yml`, environment `pypi`.
2. Run the property tests once more on fresh examples: `uv run pytest --hypothesis-profile=fresh`. The gate draws the
   same examples on every run; a failure here prints the blob that reproduces it, for a test of its own.
3. Run the smoke test, which tries every command with the real model: after a `gpu` session,
   `.nox/gpu/Scripts/python scripts/smoke.py` on Windows (`.nox/gpu/bin/python` elsewhere) prints a line a check and
   exits 1 if any failed.
4. Raise `version` in `pyproject.toml` and move the changelog's entries under a heading of exactly
   `## [X.Y.Z] - YYYY-MM-DD`: the release takes its notes from that section and refuses a version without one.
5. Merge the pull request to `main`. When CI passes on that commit, `.github/workflows/release.yml` builds the sources and the wheel,
   publishes them to PyPI and makes a tagged GitHub release with the changelog's section as its notes.
   With a required reviewer on the `pypi` environment (Settings → Environments), the upload waits for their approval.
