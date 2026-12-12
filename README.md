# ocr-layers

**Local OCR that makes PDFs readable for AI agents.** ocr-layers reads scanned PDFs, whole books included, with a
state-of-the-art vision-language OCR model running on your own GPU or CPU, and writes a copy with a clean,
searchable text layer: tables as Markdown, formulas as LaTeX, figures described in words, everything in reading
order. The page images stay exactly as they were, so the PDF still bundles every figure while ChatGPT, Claude,
RAG pipelines and Ctrl+F read its text.

- **Local and private**: no cloud, no API key. The model ([LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B),
  Apache 2.0) downloads once and runs offline after that.
- **Fast on books**: pages are read in batches on the GPU; a book of hundreds of pages takes minutes, not hours.
- **Keeps what is already good**: real text in born-digital PDFs is kept as it is; OCR only adds what is missing.
- **Simple**: a command line tool and a small drag-and-drop dashboard. Each `X.pdf` gets an `X_OCR.pdf` next to it.

![The ocr-layers dashboard](docs/dashboard.png)

## Install

ocr-layers needs Python 3.12 to 3.15 and PyTorch. With [uv](https://docs.astral.sh/uv/), which picks the PyTorch
build that fits your GPU:

```sh
uv tool install ocr-layers --torch-backend auto
```

With pip, install PyTorch for your GPU first ([pytorch.org](https://pytorch.org/get-started/locally/)), then
`pip install ocr-layers`. Without a GPU, ocr-layers runs on the CPU, slowly: minutes per page.

The dashboard uses your system's web view: WebView2 on Windows (built in), WebKit on macOS, and GTK or Qt on Linux
(`pip install pywebview[qt]` if neither is installed).

## Use

```sh
ocr scan.pdf                    # writes scan_OCR.pdf next to it
ocr "Lecture notes/" book.pdf   # folders are searched for PDFs, subfolders included
ocr-ui                          # the dashboard: drop files and folders onto it
```

A file that already has an `_OCR` sibling is skipped, and `_OCR` files are never read again, so running ocr
over the same folder twice only reads what is new. Options: `--device cpu|cuda|mps` (default: the fastest there
is) and `--batch N` (default: as many pages as the GPU's free memory holds, at most 16).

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

On an RTX 4090, ocr-layers reads about 16 pages at a time; a page of dense text takes the model about 1,000 to 3,000
tokens. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md#speed) for how the model was chosen and measured.

## Limits

- Encrypted PDFs are refused: remove the encryption first if the owner allows (`qpdf --decrypt in.pdf out.pdf`).
- Born-digital text that is garbled (fonts without a Unicode map) is not removed; the page is read and its text is
  added next to it.
- Handwriting is read, but less reliably than print.

## Files

| File                                             | Written by                              | Removed                                                                                                 |
| ------------------------------------------------ | --------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `X_OCR.pdf` next to `X.pdf`                      | ocr-layers, once all of `X.pdf` is read | never by ocr-layers                                                                                     |
| `.X_OCR.*.partial` next to `X.pdf`               | ocr-layers, while it writes `X_OCR.pdf` | by ocr-layers as soon as the write ends or fails; only a power loss can leave one, which can be deleted |
| The model, in the Hugging Face cache (`HF_HOME`) | the first run                           | never by ocr-layers (`hf cache delete` removes it)                                                      |

## Development

The gate runs every check: formatting, linting with every rule, strict types on every platform, architecture
contracts, dead code, duplicates, a secret scan, 100% line and branch coverage, the lowest dependency versions and
the built package:

```sh
uv run --locked --only-group gate nox
```

See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for the sessions, the design and releasing.

## License

[MIT](LICENSE). The model LightOnOCR-3-1B is Apache 2.0.
