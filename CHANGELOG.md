# Changelog

All notable changes to ocr-layers. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-13

### Added

- The dashboard opens at once and says it is starting while the model's libraries load, which took half a minute
  before its window showed ([#8](https://github.com/tobiaswuerth/ocr/issues/8)).
- A file shows how many of its pages are being read, its bar moves until the first is done, and a file whose pages
  wait for the reader says "waiting" ([#9](https://github.com/tobiaswuerth/ocr/issues/9)).
- A run of several files folds to one line ([#11](https://github.com/tobiaswuerth/ocr/issues/11)).
- A finished run is removed with its ×, and Remove done and Remove all clean the list up; Remove all cancels the runs
  still going ([#12](https://github.com/tobiaswuerth/ocr/issues/12)).
- The dashboard frees the GPU after 30 seconds without work, and loads the model again for the next file
  ([#13](https://github.com/tobiaswuerth/ocr/issues/13)).

### Changed

- The model leaves a sixth of the GPU's memory to the display and other programs, so `--batch` defaults to fewer
  pages ([#9](https://github.com/tobiaswuerth/ocr/issues/9)).
- Cancel is red: outlined, and filled while the pointer is on it ([#10](https://github.com/tobiaswuerth/ocr/issues/10)).

### Fixed

- Reading no longer fills the GPU's memory so far that Windows moves it out to the RAM, which slowed reading as much
  as 25-fold and showed "reading" for a minute before the first page was done
  ([#9](https://github.com/tobiaswuerth/ocr/issues/9)).
- The pace of a run counts from when it began reading, where pages read side by side, which end together, showed
  thousands of pages a minute.
- Switching the dashboard to another device hands the old model's GPU memory back at once.
- The reason a damaged PDF cannot be opened no longer repeats the file's path.

## [0.2.0] - 2026-12-13

### Changed

- The dashboard is compact: a run of one file is one line with one progress bar; in a run of several files each file
  is one line, the one being read filling its line as it goes; queued runs show no bar, and a folder still searched,
  or holding no PDF, says so.
- If compiling the model fails, ocr-layers says so and reads on at the usual speed, where it stopped the run.

### Fixed

- The text layer of a page whose crop box reaches beyond its media box, or names its corners in another order, lies
  where the page shows its text.
- A page whose content leaves its graphics state changed (unbalanced `q` and `Q`) no longer shifts or scales the text
  layer.
- Invisible text in forms nested thousands deep is removed, where it ended the run.
- A `<` in a table cell is kept, text outside the cells (a caption) comes before the table, and a table starts on a
  line of its own.
- Pages thinner than about 28 pixels as rendered are read, where they ended the run.
- A file given again under another spelling while it is still queued is read once.
- A PDF that is a link to itself fails alone, where it ended the run.
- Closing the dashboard no longer closes documents its pipeline may still be using.

## [0.1.1] - 2026-12-13

### Changed

- The README opens with the header, a title and badges for CI, PyPI, the Python versions, downloads, coverage and
  the license.
- The package is built with hatchling 1.33.0 and carries core metadata 2.5.

## [0.1.0] - 2026-12-12

### Added

- `ocr PATH...`: reads PDFs, and folders of them, with LightOnOCR-3-1B and writes `X_OCR.pdf` next to each
  `X.pdf` with an invisible, searchable text layer: Markdown text and tables, LaTeX formulas, described pictures.
- Born-digital text is kept, an earlier invisible OCR layer is replaced, and files with an `_OCR` sibling are
  skipped.
- `ocr-ui`: a dashboard to drop files and folders on, with the progress of every run, its pace and the time left,
  a button to cancel a run, a choice of device (the fastest PyTorch can use, a CUDA GPU first) and a note when an
  NVIDIA GPU sits idle because PyTorch is a CPU build. It says when the model loads or compiles, and Ctrl+C or
  closing its window ends it at once.
- A decoding engine that sizes itself to the device's free memory, refills a page's slot as soon as it is done and,
  on NVIDIA GPUs, replays decoding as CUDA graphs with flash attention: about nine times as fast as transformers'
  batched `generate` on an RTX 4090. It compiles the decoding step with `torch.compile` when the pages still to read
  would save more time than compiling costs (Triton comes with `triton-windows` on Windows).
- Type information for the `ocrlayer` package (`py.typed`).

[Unreleased]: https://github.com/tobiaswuerth/ocr/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/tobiaswuerth/ocr/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/tobiaswuerth/ocr/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/tobiaswuerth/ocr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/tobiaswuerth/ocr/releases/tag/v0.1.0
