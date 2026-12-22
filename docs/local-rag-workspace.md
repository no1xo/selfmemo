# Local RAG document workspace

The Web Console includes a local document workspace for adding pasted text and uploading common office, text, and image files. Extraction and indexing run locally; no hosted OCR or embedding API is used.

## Install the complete local RAG runtime

```bash
python -m pip install -e ".[local-rag]"
sudo bash scripts/install-local-rag-deps.sh
```

The Python extra uses permissively licensed `pypdf` for PDF text extraction and `pypdfium2` (PDFium) for page rendering, alongside the office/image parsers. This avoids adding PyMuPDF's AGPL/commercial licensing requirement to the proprietary Selfmemo distribution. The installer targets Debian/Kali/Ubuntu and installs the Tesseract executable plus Turkish and English language data. Tesseract is an OS package, not a Python wheel; other operating systems must install the binary and equivalent language packs with their package manager.

Start the console:

```bash
selfmemo-web --host 127.0.0.1 --port 8766 --data-dir ~/.local/share/selfmemo --test-root ./tests
```

Open `http://127.0.0.1:8766` and use **RAG Knowledge Workspace**.

## Supported input

| Format | Extraction |
|---|---|
| PDF | Native page text; pages with little/no text can be rasterized and OCR'd |
| DOCX | Paragraphs and tables |
| PPTX | Slide text and tables |
| XLSX | Worksheet values, bounded to 100,000 non-empty cells |
| CSV | UTF-8/UTF-8-BOM rows |
| TXT, Markdown, JSON, YAML | UTF-8/UTF-8-BOM text |
| HTML | Visible text; script/style/noscript/SVG omitted |
| PNG, JPEG, TIFF, BMP, WebP | Local Tesseract OCR |

Upload limit is 25 MiB per file; PDFs are limited to 500 pages; extracted text is limited to 2,000,000 characters. Encrypted PDFs, unsupported formats, empty extraction results, and unavailable OCR language packs fail explicitly. OCR defaults to Turkish + English (`tur+eng`).

Each indexed document retains source filename, SHA-256 digest, extraction method, page count, OCR page numbers, and OCR language metadata. The original uploaded binary is also preserved under `<data-dir>/uploads/` and is removed when the document is deleted. Chunk metadata carries this provenance. OCR output is machine-extracted text, not a verified transcript; inspect the original document when precision matters.

## Example vector database

Click **Install sample vector database**. This explicit action downloads and activates the default multilingual MiniLM embedding model if no real model is active, inserts a five-document Turkish demo corpus into the persistent local SQLite document store, and stores actual model-generated vectors in `vectors.sqlite3`. The corpus is synthetic demonstration content, not ground truth. Stable IDs make reseeding idempotent. The initial model download requires network access; later starts can load the cached model. Documents and vectors remain under the configured `--data-dir`.

## Embedding modality analysis

The integrated multilingual MiniLM L12 and MPNet Base are **text embedding models**. They map text chunks and text queries into a shared vector space; they do not accept raw images or understand page layout, charts, diagrams, or photographs.

OCR is a separate extraction stage: it converts visible glyphs into text, which can then pass through the existing text embedding/RAG pipeline. OCR does not understand chart semantics, spatial layout, or non-text visual content, and can misrecognize characters.

FastEmbed's Python package documents separate image embedding and late-interaction multimodal APIs (such as CLIP image embeddings and ColPali-style page-image retrieval). Those are not the currently configured MiniLM/MPNet provider and cannot share its embedding space. True cross-modal retrieval requires a model that supports both text queries and image/document inputs, modality-aware storage, and distinct embedding-space identity. Add it as a separate optional capability after this text+OCR path is validated; do not represent current text embeddings as multimodal.

## Retrieval and evidence boundaries

Lexical retrieval uses SQLite FTS; semantic retrieval uses the active local text embedding model and SQLite vector store; hybrid retrieval combines both. Uploading or retrieving a document does not verify its factual claims. Provenance is retained, but factual verification and independent review remain separate workflows. Keep the console bound to loopback and do not expose it to an untrusted network.
