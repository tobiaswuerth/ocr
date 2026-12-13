# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through GitHub:
[Report a vulnerability](https://github.com/tobiaswuerth/ocr/security/advisories/new). Don't open a public issue.
Expect a first reply within a week. Security fixes go into the latest release.

## Scope

- **PDFs are untrusted input.** pikepdf (qpdf) and pdfium parse them; a file that cannot be read fails alone, and its
  source is never written to. The output is written to a temporary file next to the source and renamed into place
  once complete, so a failed write leaves no half-written `_OCR.pdf`. Encrypted PDFs are refused.
- **The model.** The first run downloads LightOnOCR-3-1B from Hugging Face at a pinned revision, loaded by
  transformers' own classes, without code from the model's repository. After that, ocr-layers works offline.
- **The dashboard.** It shows a page of the installed package in the system's web view, which pywebview's built-in
  web server serves on a random port of `127.0.0.1`, that page's folder alone; `ocr` opens no port. File names and
  messages the page shows are escaped.
- **Where files go.** ocr-layers writes `X_OCR.pdf`, and briefly a `.X_OCR.*.partial` file, next to each `X.pdf` it
  reads, with the rights of the folder; it writes nothing else outside the caches named in the README.
