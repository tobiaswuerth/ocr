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
