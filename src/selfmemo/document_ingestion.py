"""Safe, local extraction of text from common RAG document formats.

OCR is opt-in at the call site and uses the system Tesseract executable.
No network access or remote document processing is performed here.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
import io
from pathlib import PurePath
import re
import zipfile
from typing import Any

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000
MAX_SPREADSHEET_CELLS = 100_000

SUPPORTED_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md",
    ".markdown", ".html", ".htm", ".json", ".yaml", ".yml",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
})


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    text: str
    metadata: dict[str, Any]


class _VisibleHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"}:
            self._hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"} and self._hidden:
            self._hidden -= 1
        elif not self._hidden and tag.casefold() in {
            "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4",
            "section", "article", "table",
        }:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden and data.strip():
            self.parts.append(data.strip())


def _validate_office_archive(payload: bytes) -> None:
    """Reject suspiciously large or highly compressed OOXML archives."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            if len(entries) > 10_000:
                raise ValueError("office document contains too many archive entries")
            expanded = sum(item.file_size for item in entries)
            if expanded > 200 * 1024 * 1024:
                raise ValueError("office document expands beyond the 200 MiB safety limit")
            if any(item.file_size > 1_000_000 and item.compress_size == 0 for item in entries):
                raise ValueError("office document contains an invalid compressed entry")
            if any(item.compress_size and item.file_size / item.compress_size > 1_000 for item in entries):
                raise ValueError("office document contains a suspicious compression ratio")
    except zipfile.BadZipFile as exc:
        raise ValueError("office document is not a valid OOXML archive") from exc


def _bounded(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_EXTRACTED_CHARS:
        raise ValueError(f"extracted text exceeds {MAX_EXTRACTED_CHARS} characters")
    if not text:
        raise ValueError("no extractable text found in document")
    return text


def _ocr_image(image: Any, languages: str) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "OCR dependencies are missing; install selfmemo[local-rag] and the Tesseract system package"
        ) from exc
    if not isinstance(image, Image.Image):
        raise TypeError("OCR input must be a Pillow image")
    if image.width * image.height > 40_000_000:
        raise ValueError("image exceeds the 40-megapixel OCR safety limit")
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        raise RuntimeError(
            "Tesseract OCR is unavailable; install tesseract-ocr and the requested language packs"
        ) from exc
    requested = [item.strip() for item in languages.split("+") if item.strip()]
    if not requested or len(requested) > 5 or any(not re.fullmatch(r"[A-Za-z0-9_]{2,16}", item) for item in requested):
        raise ValueError("OCR languages must be valid Tesseract language codes")
    missing = sorted(set(requested) - available)
    if missing:
        raise RuntimeError("Tesseract language packs are missing: " + ", ".join(missing))
    return pytesseract.image_to_string(image, lang="+".join(requested))


def extract_document(
    filename: str,
    payload: bytes,
    *,
    ocr_enabled: bool = True,
    ocr_languages: str = "tur+eng",
) -> ExtractedDocument:
    """Extract text from an allowlisted file type, retaining source/page provenance."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must not be empty")
    # Ignore client path components; only the suffix and display basename are used.
    basename = PurePath(filename.replace("\\", "/")).name
    if len(basename) > 255:
        raise ValueError("filename must not exceed 255 characters")
    suffix = PurePath(basename).suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("unsupported file type: " + (suffix or "(no extension)"))
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("uploaded file is empty")
    if len(payload) > MAX_FILE_BYTES:
        raise ValueError(f"file exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB upload limit")

    method = "native_text"
    page_count = 0
    ocr_pages: list[int] = []
    native_pages = False
    chunks: list[str] = []
    slide_count = 0
    sheet_count = 0

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF text extraction requires pypdf; install selfmemo[local-rag]") from exc
        reader = PdfReader(io.BytesIO(payload), strict=False)
        if reader.is_encrypted:
            raise ValueError("encrypted PDFs are not supported")
        page_count = len(reader.pages)
        if page_count > 500:
            raise ValueError("PDF exceeds the 500-page ingestion limit")
        render_document = None
        try:
            for index, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if len(text) >= 30:
                    native_pages = True
                if len(text) < 30 and ocr_enabled:
                    width = float(page.mediabox.width)
                    height = float(page.mediabox.height)
                    estimated_pixels = (width * 200 / 72) * (height * 200 / 72)
                    if estimated_pixels > 40_000_000:
                        raise ValueError(f"PDF page {index + 1} exceeds the 40-megapixel OCR safety limit")
                    try:
                        import pypdfium2 as pdfium
                        from PIL import Image
                    except ImportError as exc:
                        raise RuntimeError(
                            "scanned PDF OCR requires pypdfium2 and Pillow; install selfmemo[local-rag]"
                        ) from exc
                    if render_document is None:
                        render_document = pdfium.PdfDocument(payload)
                    render_page = render_document[index]
                    bitmap = render_page.render(scale=200 / 72)
                    image = bitmap.to_pil()
                    text = _ocr_image(image if isinstance(image, Image.Image) else image.convert("RGB"), ocr_languages).strip()
                    bitmap.close()
                    render_page.close()
                    if text:
                        ocr_pages.append(index + 1)
                if text:
                    chunks.append(f"[Page {index + 1}]\\n{text}")
        finally:
            if render_document is not None:
                render_document.close()
        if ocr_pages:
            method = "native_text+ocr" if native_pages else "ocr"
        if not chunks:
            raise ValueError("PDF contains no extractable text; enable OCR or inspect the file")
    elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        if not ocr_enabled:
            raise ValueError("image ingestion requires OCR to be enabled")
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("image OCR requires Pillow; install selfmemo[local-rag]") from exc
        with Image.open(io.BytesIO(payload)) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("image exceeds the 40-megapixel OCR safety limit")
            image.load()
            chunks.append(_ocr_image(image.convert("RGB"), ocr_languages))
        method = "ocr"
        page_count = 1
        ocr_pages = [1]
    elif suffix == ".docx":
        _validate_office_archive(payload)
        from docx import Document as DocxDocument
        doc = DocxDocument(io.BytesIO(payload))
        chunks.extend(p.text for p in doc.paragraphs if p.text.strip())
        for table_index, table in enumerate(doc.tables, 1):
            for row in table.rows:
                chunks.append(" | ".join(cell.text.strip() for cell in row.cells))
        method = "docx_text"
    elif suffix == ".pptx":
        _validate_office_archive(payload)
        from pptx import Presentation
        presentation = Presentation(io.BytesIO(payload))
        page_count = 0
        slide_count = len(presentation.slides)
        for slide_index, slide in enumerate(presentation.slides, 1):
            values = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    values.append(shape.text.strip())
                if getattr(shape, "has_table", False):
                    values.extend(
                        " | ".join(cell.text.strip() for cell in row.cells)
                        for row in shape.table.rows
                    )
            if values:
                chunks.append(f"[Slide {slide_index}]\n" + "\n".join(values))
        method = "pptx_text"
    elif suffix == ".xlsx":
        _validate_office_archive(payload)
        from openpyxl import load_workbook
        workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
        try:
            count = 0
            for sheet in workbook.worksheets:
                values = []
                for row in sheet.iter_rows(values_only=True):
                    nonempty = [str(value) for value in row if value is not None]
                    if nonempty:
                        values.append(" | ".join(nonempty))
                        count += len(nonempty)
                        if count > MAX_SPREADSHEET_CELLS:
                            raise ValueError("spreadsheet exceeds the 100,000-cell ingestion limit")
                if values:
                    chunks.append(f"[Sheet {sheet.title}]\n" + "\n".join(values))
            page_count = 0
            sheet_count = len(workbook.worksheets)
        finally:
            workbook.close()
        method = "xlsx_text"
    elif suffix == ".csv":
        text = payload.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text))
        chunks.extend(" | ".join(row) for row in rows if any(cell.strip() for cell in row))
        method = "csv_text"
    elif suffix in {".html", ".htm"}:
        parser = _VisibleHTML()
        parser.feed(payload.decode("utf-8-sig"))
        chunks.append("\n".join(parser.parts))
        method = "html_text"
    else:
        chunks.append(payload.decode("utf-8-sig"))
        method = "plain_text"

    text = _bounded("\n\n".join(chunks))
    return ExtractedDocument(
        text=text,
        metadata={
            "source_name": basename,
            "source_extension": suffix,
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "extraction_method": method,
            "page_count": page_count,
            "slide_count": slide_count,
            "sheet_count": sheet_count,
            "ocr_pages": ocr_pages,
            "ocr_languages": ocr_languages if ocr_pages else None,
            "source_type": "uploaded_file",
        },
    )
