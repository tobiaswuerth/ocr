# Changelog

All notable changes to ocr-layers. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `ocr PATH...`: reads PDFs, and folders of them, with LightOnOCR-3-1B and writes `X_OCR.pdf` next to each
  `X.pdf` with an invisible, searchable text layer: Markdown text and tables, LaTeX formulas, described pictures.
- Born-digital text is kept, an earlier invisible OCR layer is replaced, and files with an `_OCR` sibling are
  skipped.
- `ocr-ui`: a dashboard to drop files and folders on, with the progress of every run.
- A decoding engine that sizes itself to the device's free memory, refills a page's slot as soon as it is done and,
  on NVIDIA GPUs, replays decoding as CUDA graphs with flash attention: about nine times as fast as transformers'
  batched `generate` on an RTX 4090. It compiles the decoding step with `torch.compile` when the pages still to read
  would save more time than compiling costs (Triton comes with `triton-windows` on Windows).
