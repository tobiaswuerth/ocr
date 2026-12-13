![ocr-layers: a scanned page passes a scan line and comes out with a text layer that AI agents can read](https://raw.githubusercontent.com/tobiaswuerth/ocr/main/docs/header.svg)

# ocr-layers: local OCR for AI agents

[![CI](https://github.com/tobiaswuerth/ocr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tobiaswuerth/ocr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ocr-layers)](https://pypi.org/project/ocr-layers/)
[![Python](https://img.shields.io/pypi/pyversions/ocr-layers?logo=python&logoColor=white)](https://pypi.org/project/ocr-layers/)
[![Downloads](https://img.shields.io/pypi/dm/ocr-layers)](https://pypistats.org/packages/ocr-layers)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/tobiaswuerth/ocr/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/tobiaswuerth/ocr)](https://github.com/tobiaswuerth/ocr/blob/main/LICENSE)

**Scanned PDFs, readable by AI agents.** ocr-layers reads scanned PDFs, whole books included, with a
state-of-the-art vision-language OCR model running on your own GPU or CPU, and writes a copy with a clean,
searchable text layer: tables as Markdown, formulas as LaTeX, figures described in words, everything in reading
order. The page images stay exactly as they were, so the PDF still bundles every figure while ChatGPT, Claude,
RAG pipelines and Ctrl+F read its text.

![The ocr-layers dashboard: a folder of lecture notes being read with its pace and the time left, one file waiting, one done, one skipped and one failed, a folded folder and a finished file](https://raw.githubusercontent.com/tobiaswuerth/ocr/main/docs/dashboard.png)

- **Local and private**: no cloud, no API key. The model ([LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B),
  Apache 2.0) downloads once and runs offline after that.
- **Fast on books**: a decoding engine of its own keeps the GPU busy with as many pages as its memory holds; on an
  RTX 4090 a book reads at about 35 pages a minute, nine times faster than plain transformers.
- **Keeps what is already good**: real text in born-digital PDFs is kept as it is; OCR only adds what is missing.
- **Simple**: a command line tool and a small drag-and-drop dashboard. Each `X.pdf` gets an `X_OCR.pdf` next to it.

ocr-layers adds a text layer and nothing else: the source file and its page images stay as they were, and it reads
PDFs only, not loose images or Word files.

## Install

ocr-layers needs Python 3.12 to 3.15 and PyTorch. With [uv](https://docs.astral.sh/uv/), which picks the PyTorch
build that fits your GPU:

```sh
uv tool install ocr-layers --torch-backend auto
```

With pip, install PyTorch for your GPU first ([pytorch.org](https://pytorch.org/get-started/locally/)), then
`pip install ocr-layers`. Without a GPU, ocr-layers runs on the CPU, slowly: minutes per page.

The dashboard uses your system's web view: WebView2 on Windows (built in), WebKit on macOS, and GTK or Qt on Linux
(`pip install 'pywebview[qt]'`, or `uv tool install ocr-layers --with 'pywebview[qt]'`, if neither is installed).

## Use

```sh
ocr scan.pdf                    # writes scan_OCR.pdf next to it
ocr "Lecture notes/" book.pdf   # folders are searched for PDFs, subfolders included
ocr-ui                          # the dashboard: drop files and folders onto it
```

A file that already has an `_OCR` sibling is skipped, and `_OCR` files are never read again, so running ocr
over the same folder twice only reads what is new. Options: `--device cpu|cuda|mps` (default: the fastest there
is) and `--batch N` (default: as many pages as fit while a sixth of the GPU's memory stays free for other
programs, at most 64; ocr measures this each start).

The dashboard frees the GPU after 30 seconds without work, and loads the model again, in a few seconds, for the next
file.

## What the text layer holds

| On the page                | In the text layer                                                  |
| -------------------------- | ------------------------------------------------------------------ |
| Text, headings, lists      | Markdown, in reading order (two columns are read column by column) |
| Tables                     | Markdown tables; HTML for tables with merged cells                 |
| Formulas                   | LaTeX (`$$ … $$`)                                                  |
| Pictures                   | `[Image: a short description]`                                     |
| Charts                     | `[Chart]` and the chart's data as a table                          |
| Text the PDF already holds | kept as it is                                                      |

The text is invisible and laid over each block where it stands on the page, so selecting and searching work, and
pdfium, pypdf, pdfminer and MuPDF all extract it in reading order.

### Text that is already there

- **Born-digital text** (a PDF made by a word processor or LaTeX) is exact, so it is kept. A page with such text and
  no large picture is not read at all.
- **Pictures on such a page** (a scanned figure, a chart, a photo of a whiteboard) are read, and their text is added
  where the page's own text does not already say it.
- **An earlier OCR layer** (invisible text, as other OCR tools leave it) is removed and replaced: keeping both
  would give every sentence twice.
- **Scanned pages** get their text from the model.

## Speed

ocr-layers reads pages with an engine of its own on top of transformers:

- **Calibrated to the machine**: at start it measures the GPU's free memory and the memory a page needs, and reads as
  many pages at once as fit while a sixth of the GPU's memory stays free for the display and other programs: on a
  fuller GPU, Windows moves memory out to the RAM and reading slows many times over. On an Apple GPU it sizes itself
  by the memory macOS allows it; on the CPU it reads two.
- **No waiting for the slowest page**: a page that is done frees its slot for the next one at once, while the PDF
  thread renders pages ahead, so the GPU never idles between pages.
- **CUDA graphs and flash attention** on NVIDIA GPUs: sixteen decoding steps replay as one graph, and attention reads
  only the part of each page's cache that is filled.
- **Compiled when it pays**: once the first pages are read, ocr-layers knows its pace on this machine and how many
  pages are still to come. When compiling the decoding step with `torch.compile` (about 15% faster, but half a
  minute to compile) would save more time than it costs, it compiles and carries on without losing a page. Triton,
  which compiling needs, comes with PyTorch's CUDA builds on Linux and with `triton-windows` on Windows. Should
  compiling fail, ocr-layers says so and reads on at the usual speed.

On an RTX 4090 that another job was using at the same time, a 48-page book of dense scans took 1 min 23 s (about 35
pages a minute) against 13 min 50 s with transformers' own batched `generate`, with the same text. See
[docs/CONTRIBUTING.md](https://github.com/tobiaswuerth/ocr/blob/main/docs/CONTRIBUTING.md#speed) for how this was measured.

## Limits

- Encrypted PDFs are refused: remove the encryption first if the owner allows (`qpdf --decrypt in.pdf out.pdf`).
- Born-digital text that is garbled (fonts without a Unicode map) is not removed; the page is read and its text is
  added next to it.
- Handwriting is read, but less reliably than print.

## Files

| File                                                                                                                                     | Written by                              | Removed                                                                                                                                 |
| ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `X_OCR.pdf` next to `X.pdf`                                                                                                              | ocr-layers, once all of `X.pdf` is read | never by ocr-layers                                                                                                                     |
| `.X_OCR.*.partial` next to `X.pdf`                                                                                                       | ocr-layers, while it writes `X_OCR.pdf` | by ocr-layers as soon as the write ends or fails; a power loss, or closing the dashboard mid-write, can leave one, which can be deleted |
| The model, in the Hugging Face cache (`HF_HOME`)                                                                                         | the first run                           | never by ocr-layers (`hf cache delete` removes it)                                                                                      |
| Compiled kernels, in PyTorch's inductor cache (`TORCHINDUCTOR_CACHE_DIR`; by default a `torchinductor_*` folder in the temporary folder) | a run that compiles                     | never by ocr-layers; deleting it only makes the next compile slower                                                                     |

## Development

The gate runs every check: formatting, linting with every rule, strict types on every platform, architecture
contracts, dead code, duplicates, a secret scan, 100% line and branch coverage, the lowest dependency versions,
the built package and, on a machine with an NVIDIA GPU, the CUDA path:

```sh
uv run --locked --only-group gate nox
```

See [docs/CONTRIBUTING.md](https://github.com/tobiaswuerth/ocr/blob/main/docs/CONTRIBUTING.md) for the sessions, the design and releasing.

Report vulnerabilities privately, as [docs/SECURITY.md](https://github.com/tobiaswuerth/ocr/blob/main/docs/SECURITY.md) describes.

## License

[MIT](https://github.com/tobiaswuerth/ocr/blob/main/LICENSE). The model LightOnOCR-3-1B is Apache 2.0.
