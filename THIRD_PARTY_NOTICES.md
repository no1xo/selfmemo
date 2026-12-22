# Third-party software and model notices

This project keeps optional model runtimes separate from the dependency-free core.

## FastEmbed integration

- FastEmbed (Qdrant): Apache-2.0. https://github.com/qdrant/fastembed
- Default model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  listed as Apache-2.0 in the FastEmbed model catalog.
  https://qdrant.github.io/fastembed/examples/Supported_Models/
- SQLite is provided by Python's standard library in supported Python builds;
  no third-party vector database is required.

Model weights are distinct artifacts from the inference library. Their license
must be rechecked against the upstream model card and the FastEmbed model
registry whenever the model or runtime version changes. Preserve upstream
notices when redistributing model files. Do not assume that a library license
automatically covers model weights, datasets, or downstream fine-tunes.

## Local document and OCR dependencies

- pypdf: BSD-3-Clause. https://github.com/py-pdf/pypdf
- pypdfium2: Apache-2.0 / BSD-3-Clause. https://github.com/pypdfium2-team/pypdfium2
- PDFium: BSD-style license; its binary distributions include additional third-party license notices. Preserve the license bundle shipped with the installed pypdfium2 wheel when redistributing those binaries.
- python-docx: MIT. https://github.com/python-openxml/python-docx
- python-pptx: MIT. https://github.com/scanny/python-pptx
- openpyxl: MIT. https://foss.heptapod.net/openpyxl/openpyxl
- Pillow: HPND. https://github.com/python-pillow/Pillow
- pytesseract: Apache-2.0. https://github.com/madmaze/pytesseract
- Tesseract OCR: Apache-2.0. https://github.com/tesseract-ocr/tesseract

PyMuPDF is intentionally not a dependency because its upstream licensing is AGPLv3 or commercial. Re-evaluate all third-party and model notices before changing the document runtime or redistributing model/binary artifacts.
